import json
import os
import sys
import warnings
from argparse import Namespace
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import torch
import transformers.utils
from scipy.sparse import issparse
# --- Import required scikit-learn modules ---
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

# --- Path setup ---
sys.path.insert(0, "./") 
sys.path.append("../")

# Import PEFT
from peft import LoraConfig, get_peft_model
# Import omix modules
from omix.model.omni_fusion import (
    OmniFusionBlock, TrainableTextEncoder)
from omix.model.model_multi import PerformerModel
from omix.preprocess_bulk import Preprocessor
from omix.tokenizer import tokenize_and_pad_batch
from omix.tokenizer.gene_tokenizer import GeneVocab

if not hasattr(transformers.utils, "LossKwargs"):
    class LossKwargs: pass
    transformers.utils.LossKwargs = LossKwargs
warnings.filterwarnings("ignore")

# RNA, TEXT
SOURCE_MODALITY = 'RNA'
TARGET_MODALITY = 'TEXT'

# ==============================================================================
# Model Class (unchanged)
# ==============================================================================
class RetrievalInference:
    def __init__(self, model_dir, device, youtu_path):
        self.device = device
        self.model_dir = Path(model_dir)
        self.youtu_path = youtu_path
        
        print(f"[Config] Loading from {self.model_dir}...")
        with open(self.model_dir / "args.json", "r") as f:
            self.args = Namespace(**json.load(f))
            
        vocab_file = self.model_dir / "vocab_rna.json"
        self.vocab = GeneVocab.from_file(vocab_file)
        for s in [self.args.pad_token, "<cls>", "<eoc>"]:
            if s not in self.vocab: self.vocab.append_token(s)
        
        print(f"[Tokenizer] Loading from {youtu_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(youtu_path, trust_remote_code=True, padding_side="right")
        
        self._build_architecture()
        self._load_weights()
        
    def _build_architecture(self):
        # 1. RNA Encoder
        self.rna_encoder = PerformerModel(
            ntoken=len(self.vocab), d_model=self.args.layer_size, nhead=self.args.nhead,
            d_hid=self.args.layer_size, nlayers=self.args.nlayers, vocab=self.vocab,
            pad_token=self.args.pad_token, pad_value=self.args.pad_value,
            n_input_bins=self.args.n_bins + 2, cell_emb_style="cls", input_emb_style="category",
            feature_redraw_interval=None, auto_check_redraw=False,
        ).to(self.device).eval()

        # RNA LoRA Check
        use_lora = getattr(self.args, 'use_LoRA', False)
        text_only = getattr(self.args, 'text_only_lora', False)

        if use_lora and not text_only:
            print("[RNA] Applying LoRA...")
            omics_lora_config = LoraConfig(r=self.args.lora_rank, lora_alpha=self.args.lora_alpha, target_modules=["to_q", "to_v"], lora_dropout=self.args.dropout, bias="none")
            self.rna_encoder = get_peft_model(self.rna_encoder, omics_lora_config)
        
        # 2. Text Encoder (Trainable)
        print("[Text] Building TrainableTextEncoder...")
        print(self.device)
        print('opkoko')
        self.text_encoder = TrainableTextEncoder(
            model_name_or_path=self.youtu_path,
            output_dim=self.args.layer_size,
            dropout=self.args.dropout,
            trust_remote_code=True
        ).to(self.device).eval()

        # Text LoRA
        if use_lora:
            print("[Text] Applying LoRA...")
            text_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            lora_config = LoraConfig(r=self.args.lora_rank, lora_alpha=self.args.lora_alpha, target_modules=text_target_modules, lora_dropout=self.args.dropout, bias="none", modules_to_save=["projection"])
            self.text_encoder = get_peft_model(self.text_encoder, lora_config)
        
        # 3. Fusion Model (Adapter + Projector)
        vocab_mod = self.args.modality_dict.copy()
        if '<pad>' not in vocab_mod: vocab_mod['<pad>'] = len(vocab_mod)
        
        self.fusion_model = OmniFusionBlock(
            self.args.num_modalities, 0, 4, self.args.layer_size, 
            self.args.num_layers_fus, self.args.num_experts, self.args.num_routers, 
            self.args.top_k, self.args.nhead, self.args.dropout, vocab_mod=vocab_mod,
            device=self.device
        ).to(self.device).eval()

    def _load_weights(self):
        ckpt_path = self.model_dir / "model_e5.pt"
                 
        print(f"[Weights] Loading from {ckpt_path}...")
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        def clean_state_dict(state_dict):
            new_dict = {}
            for k, v in state_dict.items():
                k = k.replace("module.", "")
                if "projection.original_" in k and "original_module" not in k:
                    k = k.replace("projection.original_", "projection.original_module.")
                new_dict[k] = v
            return new_dict

        if 'RNA' in checkpoint['encoder_dict']:
            self.rna_encoder.load_state_dict(clean_state_dict(checkpoint['encoder_dict']['RNA']), strict=True)
        
        # =========================================================
        # 🕵️‍♂️ [Step 1] Snapshot Projection weights before loading
        # =========================================================
        proj_param_before = None
        proj_name_tracker = None
        
        # Locate Projection layer parameters of Text Encoder
        for name, param in self.text_encoder.named_parameters():
            if "projection" in name and "weight" in name and param.requires_grad:
                proj_param_before = param.data.clone() # Must clone!
                proj_name_tracker = name
                break # One sample parameter is sufficient

        # =========================================================
        # [Step 2] Load weights
        # =========================================================
        if 'TEXT' in checkpoint['encoder_dict']:
            print("[Text] Loading weights...")
            self.text_encoder.load_state_dict(clean_state_dict(checkpoint['encoder_dict']['TEXT']), strict=True)
            
            # =========================================================
            # 🕵️‍♂️ [Step 3] Verification Report
            # =========================================================
            print("\n" + "="*50)
            print("🕵️‍♂️ [Verification Report] Text Encoder Training Status")
            print("="*50)

            # --- A. Verify LoRA (check for non-zero weights) ---
            lora_trained = False
            lora_found = False
            
            for name, param in self.text_encoder.named_parameters():
                if "lora_B" in name:
                    lora_found = True
                    # Check if all values are 0
                    if torch.all(param == 0).item():
                        pass # Still zero, not trained
                    else:
                        lora_trained = True
                        print(f"✅ [LoRA] Status: ACTIVE (Trained)")
                        print(f"   -> Found non-zero weights in: {name}")
                        print(f"   -> Sample values: {param.flatten()[:5].tolist()}")
                        break # Treat LoRA as active if any layer is non-zero
            
            if not lora_found:
                print("❓ [LoRA] Status: NOT FOUND (Is LoRA config correct?)")
            elif not lora_trained:
                print("💀 [LoRA] Status: DEAD (All lora_B weights are ZERO)")
                print("   -> Cause: Gradient didn't reach LoRA layers during pre-training.")

            print("-" * 50)

            # --- B. Verify Projection (check if weights changed) ---
            proj_trained = False
            
            if proj_param_before is not None:
                # Get parameters after loading
                current_params = dict(self.text_encoder.named_parameters())
                proj_param_after = current_params[proj_name_tracker].data
                
                # Compute difference
                diff = (proj_param_before - proj_param_after.to(proj_param_before.device)).abs().sum().item()
                
                if diff > 1e-6:
                    proj_trained = True
                    print(f"✅ [Projection] Status: ACTIVE (Trained)")
                    print(f"   -> Weights changed from random init. Diff: {diff:.6f}")
                    print(f"   -> Layer: {proj_name_tracker}")
                else:
                    print(f"💀 [Projection] Status: INACTIVE (Same as Random Init)")
                    print(f"   -> Diff is 0.0. The weights are identical to initialization.")
            else:
                print("❓ [Projection] Status: UNKNOWN (Could not find projection layer to compare)")

            # --- C. Final verdict ---
            print("-" * 50)
            if lora_trained:
                print("🎉 FINAL RESULT: Text Encoder is fully adapted (LoRA + Projection).")
            elif proj_trained:
                print("⚠️ FINAL RESULT: Partial Adaptation.")
                print("   - LoRA is frozen (failed).")
                print("   - Projection IS trained.")
                print("   -> Model is working as a 'Frozen BERT + Trainable MLP'.")
            else:
                print("❌ FINAL RESULT: Text Encoder is completely untrainted (Random Projection).")
            print("="*50 + "\n")

        self.fusion_model.load_state_dict(clean_state_dict(checkpoint['fusion_model']), strict=True)

    def encode_rna(self, adata, batch_size=16):
        
        print("\n[Inference] Encoding RNA (Z-space)...")
        preprocessor = Preprocessor(
            use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
            normalize_total=False, log1p=False, 
            binning=self.args.n_bins, result_binned_key="X_binned", repair=False,
        )
        preprocessor(adata)
        
        input_layer_key = "X_binned"
        data_matrix = adata.layers[input_layer_key]
        if issparse(data_matrix): data_matrix = data_matrix.toarray()
        
        var_in_vocab_mask = np.array([g in self.vocab for g in adata.var_names])
        data_matrix = data_matrix[:, var_in_vocab_mask]
        filtered_var_names = adata.var_names[var_in_vocab_mask].tolist()
        gene_ids = np.array(self.vocab(filtered_var_names), dtype=int)
        
        tokenized = tokenize_and_pad_batch(
            data_matrix, gene_ids, max_len=self.args.max_seq_len_rna, 
            vocab=self.vocab, pad_token=self.args.pad_token, 
            pad_value=self.args.pad_value, append_cls=True, include_zero_gene=False
        )
        
        src_tensor = tokenized['genes']
        val_tensor = tokenized['values']
        
        embeddings = []
        with torch.no_grad():
            for i in tqdm(range(0, len(adata), batch_size)):
                end = min(i + batch_size, len(adata))
                src = src_tensor[i:end].to(self.device)
                val = val_tensor[i:end].to(self.device)
                
                output, _ = self.rna_encoder(
                    src=src, values=val,
                    src_key_padding_mask=src.eq(self.vocab[self.args.pad_token]),
                    return_seq_embedding=True
                )
                
                feat_h_seq = self.fusion_model.run_adapter('RNA', output)
                feat_h_cls = feat_h_seq[:, 0, :]
                
                feat_z = self.fusion_model.simclr.project_q(feat_h_cls, 'RNA') 
                embeddings.append(F.normalize(feat_z, dim=1).cpu())
                
        return torch.cat(embeddings, dim=0)

    def encode_text(self, text_list, batch_size=16):
        print(f"\n[Inference] Encoding {len(text_list)} texts (Z-space)...")
        processed_texts = text_list
        
        embeddings_woproject = []
        embeddings = []
        with torch.no_grad():
            for i in tqdm(range(0, len(processed_texts), batch_size)):
                batch_raw = processed_texts[i : i+batch_size]
                
                encoded = self.tokenizer(
                    batch_raw, padding=True, truncation=True, 
                    max_length=1024, return_tensors='pt', add_special_tokens=True
                ).to(self.device)
                
                feat_raw, _ = self.text_encoder(
                    input_ids=encoded['input_ids'], 
                    attention_mask=encoded['attention_mask']
                )
                
                feat_raw = feat_raw.squeeze(1) if feat_raw.dim() == 3 else feat_raw

                feat_adapted = self.fusion_model.run_adapter('TEXT', feat_raw)
                
                feat_z = self.fusion_model.simclr.project_q(feat_adapted, 'TEXT')
                embeddings.append(F.normalize(feat_z, dim=1).cpu())
                embeddings_woproject.append(F.normalize(feat_adapted, dim=1).cpu())
                
        return torch.cat(embeddings, dim=0), torch.cat(embeddings_woproject, dim=0)

# ==============================================================================
# Main Logic
# ==============================================================================
CW_MODEL_DIR = "../pretrain/save/omix_t_pretrain"
YOUTU_PATH = "./omix/Youtu_embedding"
RNA_FILE = '../../data/cellwhisper/human_disease/human_disease_tpm_log1p_filtered.h5ad'
TEXT_FILE = '../../data/cellwhisper/human_disease/response_llama_bft_all.json'
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
SAMPLE_SIZE = 100
SELECT_STRATEGY = "Random"  # Options: Random, Kmeans
RANDOM_SEED = 42

def compute_csls_sim(q_vecs, db_vecs, k=10):
    # q_vecs: (N_samples, Dim)
    # db_vecs: (N_labels, Dim)
    sim_matrix = torch.matmul(q_vecs, db_vecs.T) # (N_samples, N_labels)
    
    # For each sample, find its Top-K nearest neighbors in the label gallery
    topk_sim_q, _ = torch.topk(sim_matrix, k=min(k, sim_matrix.size(1)), dim=1)
    r_q = torch.mean(topk_sim_q, dim=1).unsqueeze(1)
    
    # For each label, find its Top-K nearest neighbors in the sample gallery
    topk_sim_db, _ = torch.topk(sim_matrix, k=min(k, sim_matrix.size(0)), dim=0)
    r_db = torch.mean(topk_sim_db, dim=0).unsqueeze(0)
    
    return 2 * sim_matrix - r_q - r_db

def extract_final_response(json_str):
    """
    Robust extraction function that handles both complete and truncated JSON.
    """
    import re
    if not json_str:
        return ""
        
    cleaned_str = json_str.strip()
    
    # --- Method 1: Try standard JSON parsing ---
    try:
        data = json.loads(cleaned_str)
        return data.get("2. Final Response", "")
    except json.JSONDecodeError:
        pass # Parsing failed, proceed to next step

    # --- Method 2: Try fixing truncated JSON (append '}') ---
    # e.g., SRX085334 in the dataset falls into this case
    try:
        data = json.loads(cleaned_str + "}")
        return data.get("2. Final Response", "")
    except json.JSONDecodeError:
        pass

    # --- Method 3: Regex fallback extraction ---
    # Match the double-quoted value after "2. Final Response":
    # Find the key, skip colon/whitespace, and non-greedily capture everything inside quotes until the closing quote or end of string
    pattern = r'"2\. Final Response":\s*"(.*?)(?:"\s*\}|$)'
    match = re.search(pattern, cleaned_str, re.DOTALL)
    
    if match:
        # Handle escaped characters, e.g., convert \" back to "
        # Use codecs.decode or simple replace
        raw_text = match.group(1)
        return raw_text.replace('\\"', '"').replace('\\n', '\n')
    
    return "ERROR: Unable to extract"


def main():
    # 1. Initialize model
    model = RetrievalInference(CW_MODEL_DIR, DEVICE, YOUTU_PATH)
    
    # 2. Load RNA data (H5AD)
    print("\n[Data] Loading RNA Data...")
    adata = anndata.read_h5ad(RNA_FILE)
    if adata.obs_names.is_unique is False: 
        adata.obs_names_make_unique()
    
    # --- RNA caching logic ---
    rna_file_path = Path(RNA_FILE)
    rna_cache_path = rna_file_path.with_name(rna_file_path.stem + "_z_embeddings_cache_0108.pt")
    
    z_rna_full = None
            
    if z_rna_full is None:
        print("❌ Generating new RNA embeddings...")
        z_rna_full = model.encode_rna(adata)
        torch.save(z_rna_full, rna_cache_path)
        print(f"💾 RNA Embeddings saved to {rna_cache_path}")

    # 3. Load text data (JSON)
    print("\n[Data] Loading Text Data...")
    with open(TEXT_FILE, 'r') as f:
        text_data_dict = json.load(f)
    keep_response_only = False

    # 4. Data alignment
    rna_ids = adata.obs_names.tolist()
    text_ids = list(text_data_dict.keys())
    
    # Identify common sample IDs and sort to ensure alignment
    common_ids = sorted(list(set(rna_ids) & set(text_ids)))
    print(f"\n[Alignment] Found {len(common_ids)} common samples between RNA and Text.")
    
    if len(common_ids) < K_MEANS_CLUSTERS:
        print(f"Error: Common samples ({len(common_ids)}) is less than K-Means clusters ({K_MEANS_CLUSTERS}). Cannot proceed with clustering.")
        return

    # Extract aligned text list
    text_list_aligned = [text_data_dict[pid] for pid in common_ids]

    if keep_response_only:
        # --- TEXT caching logic (added) ---
        text_cache_path = Path(TEXT_FILE).with_name(Path(TEXT_FILE).stem + "_z_embeddings_cache_responseonly_0108.pt")
    else:
        text_cache_path = Path(TEXT_FILE).with_name(Path(TEXT_FILE).stem + "_z_embeddings_cache_0108.pt")
    z_text_aligned = None
    z_text_aligned_woproject = None


    # Check if z_text_aligned is None
    if z_text_aligned is None:
        # Re-encode if cache is missing or mismatched
        z_text_aligned, z_text_aligned_woproject = model.encode_text(text_list_aligned)
        
        # Prepare complete data to save (IDs + embeddings)
        save_data = {
            'ids': common_ids, 
            'embeddings': z_text_aligned.cpu(), 
            'embeddings_woproject': z_text_aligned_woproject.cpu()
        }
        torch.save(save_data, text_cache_path)
        print(f"💾 Text Embeddings saved to {text_cache_path}")

    # 5. Extract aligned RNA embeddings (reindex if cache was loaded)
    rna_id_to_idx = {pid: i for i, pid in enumerate(rna_ids)}
    rna_indices = [rna_id_to_idx[pid] for pid in common_ids]
    z_rna_aligned = z_rna_full[rna_indices]
    
    # =================================================================
    # 6. Sample evaluation pairs (random without replacement by default)
    # =================================================================
    cand_text_embs = z_text_aligned.numpy()
    cand_text_embs_woproject = z_text_aligned_woproject.numpy()
    cand_rna_embs = z_rna_aligned.numpy()

    total_samples = len(common_ids)
    n_select = min(SAMPLE_SIZE, total_samples)
    if SELECT_STRATEGY == "Random":
        print(f"\n[Sampling] Randomly drawing {n_select} matched pairs without replacement (seed={RANDOM_SEED})...")
        np.random.seed(RANDOM_SEED)
        closest_idx_in_pool = np.random.choice(total_samples, size=n_select, replace=False)
    else:
        print(f"\n[Sampling] Running K-Means clustering ({n_select} clusters) for prototype selection...")
        kmeans = KMeans(n_clusters=n_select, random_state=RANDOM_SEED, n_init=10)
        kmeans.fit(cand_text_embs)
        closest_idx_in_pool, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, cand_text_embs)

    prototype_data = []
    for sample_rank, pool_idx in enumerate(closest_idx_in_pool):
        s_id = common_ids[pool_idx]
        s_text = text_list_aligned[pool_idx]
        prototype_data.append({
            "Sample_Rank": sample_rank,
            "Sample_Index": int(pool_idx),
            "Sample_ID": s_id,
            "Text_Content": s_text,
        })

    df_prototypes = pd.DataFrame(prototype_data)
    preview_df = df_prototypes.copy()
    preview_df['Text_Content'] = preview_df['Text_Content'].apply(lambda x: x[:50] + "..." if len(x) > 50 else x)
    print("\n--- Sampled Pairs Preview (Top 5) ---")
    print(preview_df[['Sample_Rank', 'Sample_ID', 'Text_Content']].head(5))

    save_path = f"../../data/cellwhisper/human_disease/sampled_pairs_{SELECT_STRATEGY.lower()}_{n_select}.csv"
    df_prototypes.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"\nSampled pair list saved to: {save_path}")

    z_rna_sampled = z_rna_aligned[closest_idx_in_pool]
    z_text_sampled = z_text_aligned[closest_idx_in_pool]
    print(f"Selected {len(z_rna_sampled)} pairs for retrieval evaluation.")

    # 7. Compute Recall@k
    print("\n[Evaluation] Calculating Recall@k on sampled pairs...")
    if SOURCE_MODALITY == 'RNA':
        z_query = z_rna_sampled.to(DEVICE) # RNA (Query)
        z_db = z_text_sampled.to(DEVICE)   # Text (Database)
    else:
        z_query = z_text_sampled.to(DEVICE) # Text (Query)
        z_db = z_rna_sampled.to(DEVICE)   # RNA (Database)
    
    # Compute similarity matrix
    

    sim_matrix = compute_csls_sim(z_query, z_db)
    
    # Compute metrics
    n = sim_matrix.shape[0]
    
    # Recall Calculation
    ranks = []
    sim_np = sim_matrix.cpu().numpy()
    
    for i in range(n):
        true_score = sim_np[i, i]
        rank = (sim_np[i] > true_score).sum() + 1
        ranks.append(rank)
        
    ranks = np.array(ranks)
    metrics = {}
    for k in [1, 5, 10, 30]:
        metrics[f"R@{k}"] = (ranks <= k).mean()
        
    metrics["MeanR"] = ranks.mean()
    metrics["MedR"] = np.median(ranks)
    
    print(f"\n>>> Retrieval Result ({SELECT_STRATEGY} Sampling):")
    print(f"Total Samples (N): {n}")
    print(metrics)

if __name__ == "__main__":
    main()
