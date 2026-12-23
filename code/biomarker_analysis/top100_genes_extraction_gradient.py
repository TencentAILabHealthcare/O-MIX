import copy
import json
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from captum.attr import LayerIntegratedGradients
from lifelines.utils import concordance_index
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if not hasattr(transformers.utils, "LossKwargs"):
    class LossKwargs: pass
    transformers.utils.LossKwargs = LossKwargs

# Add module path (adjust according to your environment)
sys.path.append("../")
from omix.model.omni_fusion import \
    OmniFusionBlock
from omix.model.model_multi import PerformerModel
from omix.tokenizer import GeneVocab

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ====================================================================================
# 1. Configuration Parameters (must match training settings)
# ====================================================================================

# Pretrained model path (used to load config file args.json and vocab)
# Ensure this path exists; model hyperparameters are loaded from it
PRETRAIN_DIR = "../pretrain/save/omix_o_pretrain"

# Finetuned results directory (parent directory containing fold_1 to fold_5)
FINETUNE_DIR = "survival_file_dir/survival_multimodal_finetune-performer-BRCA-gateFalse-hvgFalse-DROPOUT0.1"

# Modality configuration
MODALITIES_ORDER = ['RNA', 'Protein', 'METHYL']
MODALITY_CHARS = {'RNA': 'R', 'Protein': 'P', 'METHYL': 'M'}
PAD_TOKEN = "<pad>"
PAD_VALUE = 51

# GPU configuration
gpu_index = 2
DEVICE = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(gpu_index)

BATCH_SIZE = 1  # Can use the same batch size as training during evaluation
DROPOUT = 0.1 # Dropout mainly affects model construction and is disabled in eval mode

print(f"Evaluation Script")
print(f"Loading Config from: {PRETRAIN_DIR}")
print(f"Loading Finetuned Weights from: {FINETUNE_DIR}")
print(f"Device: {DEVICE}")

# ====================================================================================
# 2. Class Definitions (reused from training code)
# ====================================================================================

class OmniFusionBlockDataset(Dataset):
    """
    Dataset reused from the training code.
    """
    def __init__(self, omics_data, metadata, vocab_dict):
        self.omics_data = omics_data
        self.observed_idx = metadata['observed_idx']
        self.modality_comb = metadata['modality_comb']
        self.events = metadata['events']
        self.times = metadata['times']
        self.length = len(self.events)
        self.vocab_dict = vocab_dict

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        item = {}
        # RNA
        if 'RNA_genes' in self.omics_data:
            item['RNA'] = (
                torch.tensor(self.omics_data['RNA_genes'][idx]),
                torch.tensor(self.omics_data['RNA_values'][idx]),
                torch.tensor(self.omics_data['RNA_genes'][idx]).eq(self.vocab_dict['RNA'][PAD_TOKEN])
            )
        # Protein
        if 'Protein_genes' in self.omics_data:
            item['Protein'] = (
                torch.tensor(self.omics_data['Protein_genes'][idx]),
                torch.tensor(self.omics_data['Protein_values'][idx]),
                torch.tensor(self.omics_data['Protein_genes'][idx]).eq(self.vocab_dict['Protein'][PAD_TOKEN])
            )
        # Methyl
        if 'METHYL_genes' in self.omics_data:
            item['METHYL'] = (
                torch.tensor(self.omics_data['METHYL_genes'][idx]),
                torch.tensor(self.omics_data['METHYL_values'][idx]),
                torch.tensor(self.omics_data['METHYL_genes'][idx]).eq(self.vocab_dict['METHYL'][PAD_TOKEN])
            )
            
        item['observed'] = torch.tensor(self.observed_idx[idx], dtype=torch.bool)
        item['comb_idx'] = torch.tensor(self.modality_comb[idx], dtype=torch.long)
        
        # Survival Targets
        item['time'] = torch.tensor(self.times[idx], dtype=torch.float32)
        item['event'] = torch.tensor(self.events[idx], dtype=torch.float32)
        
        return item

# ====================================================================================
# New Class: Gene Importance Analyzer
# ====================================================================================

class GeneImportanceEvaluator:
    def __init__(self, model, device, vocab_dict):
        self.model = model
        self.device = device
        self.vocab = vocab_dict['RNA']
        
        # Vocabulary mapping fix
        if hasattr(self.vocab, 'get_stoi'):
            vocab_items = self.vocab.get_stoi().items()
        elif hasattr(self.vocab, 'stoi'):
            vocab_items = self.vocab.stoi.items()
        else:
            vocab_items = {} 
        self.inv_vocab = {v: k for k, v in vocab_items}

        # -------------------------------------------------------
        # Wrapper: handles input dimension alignment (resolves shape mismatch)
        # -------------------------------------------------------
        def model_forward_wrapper(rna_genes, rna_values, other_batch_data):
            # A. Dimension alignment logic (handles Captum n_steps expansion)
            current_bs = rna_genes.shape[0]
            original_bs = other_batch_data['observed'].shape[0]
            
            batch_dict = {}
            if current_bs != original_bs:
                repeat_factor = current_bs // original_bs
                for k, v in other_batch_data.items():
                    if isinstance(v, torch.Tensor):
                        dims = [1] * v.dim(); dims[0] = repeat_factor
                        batch_dict[k] = v.repeat(*dims)
                    elif isinstance(v, (list, tuple)) and len(v) > 0 and isinstance(v[0], torch.Tensor):
                        batch_dict[k] = tuple([t.repeat(*([1]*t.dim().__setitem__(0, repeat_factor) or [repeat_factor] + [1]*(t.dim()-1))) for t in v]) # Shorthand, same logic as above
                        # If the line above raises an error, fall back to the full for-loop below
                        # Explicit version:
                        new_tuple = []
                        for t in v:
                            d = [1]*t.dim(); d[0] = repeat_factor
                            new_tuple.append(t.repeat(*d))
                        batch_dict[k] = tuple(new_tuple)
                    else:
                        batch_dict[k] = v
            else:
                batch_dict = copy.copy(other_batch_data)

            # B. Construct RNA input
            pad_token_id = self.vocab[PAD_TOKEN]
            rna_mask = rna_genes.eq(pad_token_id)
            batch_dict['RNA'] = (rna_genes, rna_values, rna_mask)
            
            # C. Output risk score
            risk_score, _ = self.model(batch_dict)
            return risk_score

        self.forward_func = model_forward_wrapper
        
        # -------------------------------------------------------
        # Target: directly target the RNA Encoder module
        # -------------------------------------------------------
        self.target_layer = model.encoder_dict['RNA'].transformer_encoder.net
        self.lig = LayerIntegratedGradients(self.forward_func, self.target_layer)

    def compute_topk_genes(self, dataloader, top_k=20, num_steps=10):
        print(f"Computing Gene Importance...")
        self.model.eval() # Eval mode does not prevent autograd as long as requires_grad=True
        
        gene_attributions = {}
        gene_counts = {}
        pad_id = self.vocab[PAD_TOKEN]

        for batch in tqdm(dataloader, desc="Interpreting"):
            # Clear GPU memory cache
            torch.cuda.empty_cache()
            
            try:
                # Prepare data
                batch_dict = {k: v if isinstance(v, list) else v.to(self.device) 
                              for k, v in batch.items() if k != 'RNA'}
                rna_genes = batch['RNA'][0].to(self.device)
                rna_values = batch['RNA'][1].to(self.device)
                
                # Baseline
                baseline_genes = torch.full_like(rna_genes, pad_id)
                baseline_values = torch.zeros_like(rna_values)
                
                # Compute attributions
                # attribute_to_layer_input=False targets the layer output
                attributions = self.lig.attribute(
                    inputs=(rna_genes, rna_values),
                    baselines=(baseline_genes, baseline_values),
                    additional_forward_args=(batch_dict,),
                    n_steps=num_steps,
                    internal_batch_size=BATCH_SIZE, # Key: prevents GPU OOM
                    attribute_to_layer_input=True
                )
                
                # -------------------------------------------------------
                # Key fix: handle tuple output
                # -------------------------------------------------------
                # O-MIX Encoder returns (output_tensor, attn_weights)
                # For layers returning a tuple, Captum returns a tuple of attributions
                if isinstance(attributions, tuple):
                    attributions = attributions[0] # Take attributions for hidden states
                
                # Attributions shape should now be [batch, seq_len, hidden_dim]
                # Verify that attributions are non-zero
                if attributions.abs().sum() == 0:
                    print('zeeeeeeeero....')
                    # If still 0, downstream gradients did not flow; skip this iteration to avoid noise (ensure parameters are unfrozen in main)
                    continue

                # Aggregate across hidden_dim -> [batch, seq_len]
                # attributions: (batch, seq_len, hidden_dim)
                # token_importance: (batch, seq_len)

                token_importance = torch.norm(attributions, p=2, dim=-1)


                rna_genes_cpu = rna_genes.cpu().numpy()
                
                for b in range(token_importance.shape[0]):
                    for s in range(token_importance.shape[1]):
                        gene_id = int(rna_genes_cpu[b, s])
                        score = token_importance[b, s]
                        
                        if gene_id in self.inv_vocab:
                            gene_name = self.inv_vocab[gene_id]
                            # Filter special tokens
                            if gene_name not in [PAD_TOKEN, "<pad>", "<cls>", "<unk>", "UNK"]:
                                if gene_name not in gene_attributions:
                                    gene_attributions[gene_name] = 0.0
                                    gene_counts[gene_name] = 0
                                
                                # Already an L2 norm (non-negative), accumulate directly
                                gene_attributions[gene_name] += score
                                gene_counts[gene_name] += 1

            except Exception as e:
                print(f"Error: {e}")
                continue

        # Aggregate and sort
        avg_importance = []
        for gene, total in gene_attributions.items():
            if gene_counts[gene] > 0:
                avg_importance.append((gene, total / gene_counts[gene]))
        
        avg_importance.sort(key=lambda x: x[1], reverse=True)
        
            
        # [Key change] Return all genes without slicing
        return avg_importance

class SurvivalPredictor(nn.Module):
    """
    Model definition reused from the training code.
    """
    def __init__(self, encoder_dict, fusion_model, embed_dim, vocab_mod_map, dropout, num_combinations):
        super().__init__()
        self.encoder_dict = nn.ModuleDict(encoder_dict)
        self.fusion_model = fusion_model
        self.vocab_mod_map = vocab_mod_map
        self.embed_dim = embed_dim
        
        self.missing_embeds_dict = nn.ParameterDict()
        for mod in MODALITIES_ORDER:
            self.missing_embeds_dict[mod] = nn.Parameter(torch.randn(num_combinations, 1, embed_dim))

        # Survival Head
        head_in_dim = embed_dim * len(MODALITIES_ORDER)
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1) 
        )

    def run_encoder(self, mod_name, batch_data, device):
        genes, vals, mask = batch_data
        genes, vals, mask = genes.to(device), vals.to(device), mask.to(device)
        enc_out = self.encoder_dict[mod_name](
            src=genes, values=vals, src_key_padding_mask=mask, return_transformer_output=True
        )
        return enc_out[:, 0:1, :] # CLS token

    def run_adapter_safe(self, mod_name, feat):
        if hasattr(self.fusion_model, "module"):
            return self.fusion_model.module.run_adapter(mod_name, feat)
        return self.fusion_model.run_adapter(mod_name, feat)

    def forward(self, batch_dict):
        device = next(self.parameters()).device
        observed_mask = batch_dict['observed'].to(device)
        comb_idx = batch_dict['comb_idx'].to(device)
        batch_size = observed_mask.shape[0]

        embeddings_list = []
        mod_types_list = []
        
        for i, mod in enumerate(MODALITIES_ORDER):
            feat_tensor = torch.zeros(batch_size, 1, self.embed_dim, device=device)
            present_indices = torch.where(observed_mask[:, i])[0]
            missing_indices = torch.where(~observed_mask[:, i])[0]
            
            # Present
            if len(present_indices) > 0:
                sub_data_cpu = batch_dict[mod]
                sub_data_gpu = [t.to(device) for t in sub_data_cpu]
                sub_inputs = (sub_data_gpu[0][present_indices], sub_data_gpu[1][present_indices], sub_data_gpu[2][present_indices])
                raw_feat = self.run_encoder(mod, sub_inputs, device)
                feat_tensor[present_indices] = raw_feat

            # Missing
            if len(missing_indices) > 0:
                missing_combs = comb_idx[missing_indices]
                miss_feat = self.missing_embeds_dict[mod][missing_combs]
                feat_tensor[missing_indices] = miss_feat
            
            feat_tensor = self.run_adapter_safe(mod, feat_tensor)
            embeddings_list.append(feat_tensor)
            mod_id = self.vocab_mod_map[mod]
            mod_types_list.append(torch.full((batch_size, 1), mod_id, dtype=torch.long, device=device))

        mod_types = torch.cat(mod_types_list, dim=1)
        final_repr = self.fusion_model(
            *embeddings_list, expert_indices=comb_idx, mod_types=mod_types, return_cell_embedding=True
        )
        final_repr = final_repr.reshape(batch_size, -1)
        
        risk_score = self.head(final_repr).squeeze(-1)
        gate_loss = self.fusion_model.gate_loss()
        return risk_score, gate_loss

# ====================================================================================
# 3. Helper Functions
# ====================================================================================

def evaluate(model, dataloader, device):
    """
    Inference function.
    """
    model.eval()
    all_risks = []
    all_times = []
    all_events = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            times = batch['time']
            events = batch['event']
            preds, _ = model(batch)
            
            all_risks.append(preds.cpu().numpy())
            all_times.append(times.cpu().numpy())
            all_events.append(events.cpu().numpy())
    
    all_risks = np.concatenate(all_risks)
    all_times = np.concatenate(all_times)
    all_events = np.concatenate(all_events)
    
    try:
        # C-Index (Lifelines expects: time, -risk, event for hazard models)
        c_idx = concordance_index(all_times, -all_risks, all_events)
    except Exception as e:
        print(f"C-Index Error: {e}")
        c_idx = 0.5
        
    return c_idx, all_times, all_events, all_risks

def get_modality_combinations_count():
    # Compute the number of modality combinations to initialize missing embeddings
    # Reuses the original logic
    from itertools import combinations
    ALL_CHARS = "".join(sorted([MODALITY_CHARS[m] for m in MODALITIES_ORDER]))
    chars = list(ALL_CHARS)
    all_combs = []
    for r in range(1, len(chars) + 1):
        all_combs.extend(combinations(chars, r))
    sorted_combs = [''.join(sorted(comb)) for comb in all_combs]
    full_modality_str = ''.join(sorted(chars))
    if full_modality_str in sorted_combs:
        sorted_combs.remove(full_modality_str)
        sorted_combs.insert(0, full_modality_str)
    return len(sorted_combs)

# ====================================================================================
# 4. Main Evaluation Loop
# ====================================================================================

def main():
    pretrain_path = Path(PRETRAIN_DIR)
    finetune_path = Path(FINETUNE_DIR)
    
    if not pretrain_path.exists():
        raise FileNotFoundError(f"Pretrain path not found: {pretrain_path}")
    if not finetune_path.exists():
        raise FileNotFoundError(f"Finetune path not found: {finetune_path}")

    # 1. Load config and vocabulary (for building the model architecture)
    print("Loading arguments and vocab...")
    with open(pretrain_path / "args.json", "r") as f:
        model_configs = json.load(f)

    # Ensure PAD_TOKEN is in vocab_mod
    vocab_mod = model_configs.get("modality_dict", {'RNA': 0, 'Protein': 1, 'METHYL': 2, PAD_TOKEN: 4})
    if PAD_TOKEN not in vocab_mod:
        vocab_mod[PAD_TOKEN] = len(vocab_mod)

    NUM_COMBINATIONS = get_modality_combinations_count()
    print(f"Number of modality combinations: {NUM_COMBINATIONS}")

    results_summary = []
    all_folds_preds = []
    all_folds_importance_df = []

    # Iterate over all 5 folds
    for fold in range(1, 6):
        fold_dir = finetune_path / f"fold_{fold}"
        print(f"\n{'='*20} Processing Fold {fold} {'='*20}")
        
        # Check required files
        files_needed = ["processed_data.pt", "best_model.pt", "test_idx.npy"]
        missing_files = [f for f in files_needed if not (fold_dir / f).exists()]
        if missing_files:
            print(f"Skipping Fold {fold}: Missing files {missing_files}")
            continue

        # ------------------------------------------------------------------
        # A. Load Data
        # ------------------------------------------------------------------
        print(f"Loading data for Fold {fold}...")
        # processed_data.pt contains the full dataset (train+val); split using test_idx
        data_package = torch.load(fold_dir / "processed_data.pt", map_location='cpu')
        test_indices = np.load(fold_dir / "test_idx.npy")
        
        # Load vocab_dict from processed_data for consistency
        vocab_dict = data_package['vocab_dict'] 

        # Rebuild metadata dictionary to match Dataset.__init__
        metadata_wrapper = {
            'observed_idx': data_package['observed_idx'],
            'modality_comb': data_package['modality_comb'],
            'events': data_package['events'],
            'times': data_package['times']
        }
        
        # Create full dataset
        full_dataset = OmniFusionBlockDataset(data_package['omics_data'], metadata_wrapper, vocab_dict)
        
        # Create test subset and DataLoader
        test_sub = torch.utils.data.Subset(full_dataset, test_indices)
        test_loader = DataLoader(test_sub, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        
        print(f"Test Set Size: {len(test_indices)}")

        # ------------------------------------------------------------------
        # B. Build Model
        # ------------------------------------------------------------------
        print("Building model architecture...")
        encoder_dict = {}
        for mod in MODALITIES_ORDER:
            encoder_dict[mod] = PerformerModel(
                ntoken=len(vocab_dict[mod]),
                d_model=model_configs["layer_size"], nhead=model_configs["nhead"],
                d_hid=model_configs["layer_size"], nlayers=model_configs["nlayers"],
                vocab=vocab_dict[mod], pad_token=model_configs["pad_token"], pad_value=model_configs["pad_value"],
                n_input_bins=model_configs["n_bins"] + 2, cell_emb_style="cls", input_emb_style="category",
                dropout=DROPOUT
            ).to(DEVICE)

        fusion_model = OmniFusionBlock(
            model_configs["num_modalities"], 0, 3,
            model_configs["layer_size"], model_configs["num_layers_fus"],
            model_configs["num_experts"], model_configs["num_routers"], 
            model_configs["top_k"], model_configs["nhead"],
            DROPOUT, vocab_mod=vocab_mod, device=DEVICE
        ).to(DEVICE)

        model = SurvivalPredictor(
            encoder_dict, fusion_model, model_configs["layer_size"], vocab_mod, DROPOUT, NUM_COMBINATIONS
        ).to(DEVICE)

        # ------------------------------------------------------------------
        # C. Load Trained Weights
        # ------------------------------------------------------------------
        model_path = fold_dir / "best_model.pt"
        print(f"Loading weights from {model_path}...")
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        # Saved checkpoint format: {'model_state_dict': model.state_dict(), ...}
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint # Fallback for directly saved state_dict
            
        try:
            model.load_state_dict(state_dict, strict=True)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Attempting with strict=False...")
            model.load_state_dict(state_dict, strict=False)

        print("Loading pretrained encoder weights...")
        pretrained_ckpt = torch.load(Path(PRETRAIN_DIR) / "model_e8.pt", map_location=DEVICE)
        # Assumes pretrained_ckpt['encoder_dict'] has structure {'RNA': state_dict, ...}
        # Iterate over each modality and load its encoder weights:
        for mod in MODALITIES_ORDER:
            # Replace randomly initialized encoder weights with pretrained weights
            model.encoder_dict[mod].load_state_dict(pretrained_ckpt['encoder_dict'][mod], strict=True)

        print("\n=== Running Gradient Sanity Check ===")
        for param in model.fusion_model.parameters():
            param.requires_grad = True
            
        # 2. Unfreeze head (gradient origin)
        for param in model.head.parameters():
            param.requires_grad = True
            
        # 3. Unfreeze encoder (gradient destination)
        # Although we target the encoder output/input, some PyTorch versions
        # may fail to attach hooks if the module is frozen; unfreeze to be safe.
        for param in model.encoder_dict['RNA'].parameters():
            param.requires_grad = True
        
        # Keep eval mode (disable Dropout randomness)
        model.eval()
        # 1. Check whether parameters are frozen
        rna_encoder = model.encoder_dict['RNA']
        frozen_params = [p.requires_grad for p in rna_encoder.parameters()]
        if not any(frozen_params):
            print("CRITICAL WARNING: All parameters in RNA encoder are frozen (requires_grad=False)!")
            print("Fixing it now by enabling gradients...")
            for p in rna_encoder.parameters():
                p.requires_grad = True
        else:
            print(f"Parameters check: {sum(frozen_params)}/{len(frozen_params)} parameters have requires_grad=True. (Good)")

        # 2. Run a dummy backward pass to verify gradients are non-zero
        interpret_loader = DataLoader(test_sub, batch_size=1, shuffle=False)
        test_batch = next(iter(interpret_loader))
        test_batch_gpu = {k: v if isinstance(v, list) else v.to(DEVICE) for k, v in test_batch.items() if k != 'RNA'}
        # Construct input
        rna_genes = test_batch['RNA'][0].to(DEVICE)
        rna_values = test_batch['RNA'][1].to(DEVICE)
        # Follow wrapper logic
        pad_id = PAD_VALUE
        rna_mask = rna_genes.eq(pad_id)
        test_batch_gpu['RNA'] = (rna_genes, rna_values, rna_mask)
        
        # Forward pass
        model.zero_grad()
        risk, _ = model(test_batch_gpu)
        
        # Backward pass
        risk.mean().backward()
        
        # Check gradients on RNA encoder weights
        # Depending on internal structure, adjust based on print(rna_encoder) if needed
        # Check for non-zero gradients on any parameter
        has_grad = False
        for name, param in rna_encoder.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                print(f"Gradient detected in: {name} (Sum: {param.grad.abs().sum().item():.6f})")
                has_grad = True
                break
        
        if not has_grad:
            print("CRITICAL: No gradients detected in RNA Encoder after backward pass!")
        else:
            print("Gradient flow confirmed. The model is fine.")

        print("=========================================\n")
        print(f"\nRunning Interpretation on Fold {fold} Test Set...")
        interpreter = GeneImportanceEvaluator(model, DEVICE, vocab_dict)
        # Run on all of test_loader (or use a subset for a faster demo)
        fold_all_genes = interpreter.compute_topk_genes(test_loader, top_k=100)
        # Convert to DataFrame
        fold_df = pd.DataFrame(fold_all_genes, columns=['Gene', 'Importance'])
        fold_df['Fold'] = fold
        
        # Save full results for this fold (may have tens of thousands of rows, small CSV)
        fold_df.to_csv(fold_dir / f"fold_{fold}_full_gene_importance.csv", index=False)
        
        # Append to summary list
        all_folds_importance_df.append(fold_df)

        # ------------------------------------------------------------------
        # D. Inference and Evaluation
        # ------------------------------------------------------------------
        c_idx, val_times, val_events, val_risks = evaluate(model, test_loader, DEVICE)
        print(f"Fold {fold} C-Index: {c_idx:.4f}")
        
        results_summary.append(c_idx)

        
        # Collect detailed prediction results
        fold_df = pd.DataFrame({
            'Sample_Index': test_indices, # Indices in the original dataset
            'Time': val_times,
            'Event': val_events,
            'Risk_Score': val_risks
        })
        all_folds_preds.append(fold_df)
        
        # Clear GPU memory
        del model, encoder_dict, fusion_model, data_package, full_dataset
        torch.cuda.empty_cache()

    # ====================================================================================
    # 5. Summary of Results
    # ====================================================================================
    print(f"\n{'='*25} FINAL EVALUATION SUMMARY {'='*25}")
    if results_summary:
        mean_c = np.mean(results_summary)
        std_c = np.std(results_summary)
        print(f"Per Fold C-Index: {results_summary}")
        print(f"Mean C-Index: {mean_c:.4f} ± {std_c:.4f}")
    
    total_df = pd.concat(all_folds_importance_df, ignore_index=True)
        
    # 2. Group by gene and compute mean, std, and count
    # Key step: utilizes results across all 5 folds
    agg_df = total_df.groupby('Gene')['Importance'].agg(['mean', 'std', 'count']).reset_index()
    
    # 3. Sort by mean importance across the 5 folds
    agg_df = agg_df.sort_values(by='mean', ascending=False)
    
    # 4. [Final step] Select Top 100
    # Selected by global mean score across folds for robustness
    final_top100 = agg_df.head(100)
    
    print("\nFinal Top 10 Robust Biomarkers (Avg over 5 folds):")
    print(final_top100.head(10))
    
    # 5. Save results
    save_path = finetune_path / "FINAL_robust_top100_genes.csv"
    final_top100.to_csv(save_path, index=False)
    
    # Save full aggregated table (useful for downstream plots such as volcano plots or heatmaps)
    agg_df.to_csv(finetune_path / "FINAL_all_genes_aggregated.csv", index=False)
    print(f"\nResults saved to {finetune_path}")


if __name__ == '__main__':
    main()
