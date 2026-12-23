import copy
import json
import os
import time
import traceback
import warnings
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import scanpy as sc
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from anndata import AnnData
from omix import SubsetsBatchSampler
from omix.loss import criterion_neg_log_bernoulli, masked_relative_error
from omix.tokenizer import tokenize_and_pad_batch  # Ensure import
from omix.tokenizer import random_mask_value
from omix.utils import eval_scib_metrics
from scipy.sparse import issparse
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

torch.autograd.set_detect_anomaly(True)

def create_flexmoe_input(all_ptid, modalities_data, config, rank, save_path=None):
    """
    Flexibly process an arbitrary number of modalities by aligning, padding, and splitting into train/validation sets.

    Args:
        all_ptid (list): List of unique IDs for all patients (global reference).
        modalities_data (dict): Dictionary containing data for all modalities.
            Format: {
                'MODALITY_NAME_1': {
                    'tokenized': {'genes': np.array, 'values': np.array},
                    'vocab': dict,
                    'adata': AnnData object or DataFrame,
                    'char': 'R' # Single-character abbreviation used to form combinations
                },
                'MODALITY_NAME_2': { ... },
                ...
            }
        config: Configuration object containing hyperparameters.

    Returns:
        Tuple (train_data_dict, valid_data_dict, observed_idx_train, observed_idx_valid)
    """
    # 1. Build global ptid -> index mapping (foundation)
    id_to_idx = {id: idx for idx, id in enumerate(all_ptid)}
    n_patients = len(all_ptid)

    # 2. Initialize all required data structures
    data_dict = {}
    observed_idx_arr = np.zeros((n_patients, config.num_modalities), dtype=bool)
    modality_combinations = [''] * n_patients

    def update_modality_combinations(idx, modality_char):
        nonlocal modality_combinations
        # Ensure characters are added without duplicates and sorted alphabetically
        if modality_char not in modality_combinations[idx]:
            modality_combinations[idx] = ''.join(sorted(modality_combinations[idx] + modality_char))

    # --- Core change: emulate tmp matrix mechanism ---
    text_info_dict = {}
    modality_chars_list = []
    for mod_name, mod_data in modalities_data.items():
        print(f"Processing and aligning {mod_name} modality...")
        mod_char = mod_data['char']
        modality_chars_list.append(mod_char)
        if mod_name == 'TEXT':
            # --- 1. Initialize Tokenizer ---
            model_path = mod_data.get('model_path', './omix/Youtu_embedding')
            json_path = mod_data['file_path']
            max_length = config.max_seq_len_text
            
            print(f"Initializing Tokenizer from {model_path} ...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path, 
                trust_remote_code=True,
                padding_side="right"
            )
            
            # --- 3. Load and align ---
            with open(json_path, 'r') as f:
                raw_text_data = json.load(f)
            
            aligned_raw_texts = []
            valid_indices = [] 
            
            for global_idx, ptid in enumerate(all_ptid):
                if ptid in raw_text_data:
                    # Concatenate: Instruction + Content
                    text_content = raw_text_data[ptid]
                    full_text = text_content
                    aligned_raw_texts.append(full_text)
                    valid_indices.append(global_idx)
                    
                    observed_idx_arr[global_idx, config.modality_dict[mod_name]] = True
                    update_modality_combinations(global_idx, mod_char)
                else:
                    aligned_raw_texts.append("") 

            # --- 4. Batch tokenize (modified: supports local caching) ---
            print(f"Processing Text Data (Total: {len(aligned_raw_texts)})...")
            
            # Build cache file path: place in the same directory as json_path
            # Filename includes: original filename + max_len + number of patients, preventing stale cache reuse when config changes
            cache_dir = os.path.dirname(json_path)
            json_name = os.path.basename(json_path).replace('.json', '')
            cache_filename = f"cached_{json_name}_len{max_length}_pts{n_patients}.pt"
            cache_path = os.path.join(cache_dir, cache_filename)
            
            # Initialize all-zero tensors
            all_input_ids = torch.zeros((n_patients, max_length), dtype=torch.long)
            all_attention_mask = torch.zeros((n_patients, max_length), dtype=torch.long)
            
            loaded_from_cache = False
            
            # === Attempt to load cache ===
            if os.path.exists(cache_path) and rank == 0: # Only main process logs, but all processes load
                print(f"[Cache] Found cached text tokens at: {cache_path}")
            
            if os.path.exists(cache_path):
                try:
                    # map_location='cpu' avoids occupying GPU memory
                    cached_data = torch.load(cache_path, map_location='cpu')
                    
                    # Verify shape matches
                    if (cached_data['input_ids'].shape == (n_patients, max_length) and 
                        cached_data['attention_mask'].shape == (n_patients, max_length)):
                        
                        all_input_ids = cached_data['input_ids']
                        all_attention_mask = cached_data['attention_mask']
                        loaded_from_cache = True
                        if rank == 0: print("[Cache] Successfully loaded text tokens from disk.")
                    else:
                        if rank == 0: print("[Cache] Shape mismatch. Re-tokenizing...")
                except Exception as e:
                    if rank == 0: print(f"[Cache] Error loading cache: {e}. Re-tokenizing...")
            
            # === Tokenize if no cache exists or loading failed ===
            if not loaded_from_cache:
                if rank == 0: print(f"Tokenizing {len(valid_indices)} valid texts (Batch Processing)...")
                
                if len(valid_indices) > 0:
                    texts_to_process = [aligned_raw_texts[i] for i in valid_indices]
                    
                    batch_size = 2000 
                    num_samples = len(texts_to_process)
                    
                    from tqdm import tqdm

                    # Only rank 0 displays progress bar to avoid garbled multi-process output
                    iterator = range(0, num_samples, batch_size)
                    if rank == 0:
                        iterator = tqdm(iterator, desc="Tokenizing batches")
                    
                    for i in iterator:
                        batch_texts = texts_to_process[i : i + batch_size]
                        batch_global_indices = valid_indices[i : i + batch_size]
                        
                        encoded_batch = tokenizer(
                            batch_texts,
                            padding='max_length',
                            truncation=True,
                            max_length=max_length,
                            return_tensors='pt',
                            add_special_tokens=True
                        )
                        
                        all_input_ids[batch_global_indices] = encoded_batch['input_ids']
                        all_attention_mask[batch_global_indices] = encoded_batch['attention_mask']
                
                # === Save cache (only Rank 0 saves to avoid write conflicts) ===
                if rank == 0:
                    print(f"[Cache] Saving tokenized data to {cache_path}...")
                    try:
                        torch.save({
                            'input_ids': all_input_ids,
                            'attention_mask': all_attention_mask
                        }, cache_path)
                        print("[Cache] Saved.")
                    except Exception as e:
                        print(f"[Cache] Warning: Failed to save cache: {e}")
                
                # Wait for main process to finish saving (optional; usually no barrier needed before DDP init)

            # --- 5. Store in data_dict ---
            data_dict['TEXT_input_ids'] = all_input_ids.numpy()
            data_dict['TEXT_attention_mask'] = all_attention_mask.numpy()
            
            text_info_dict['processed'] = True
        else:
            # === [Start of modification] ===
            vocab = mod_data['vocab']
            adata_obj = mod_data['adata']
            
            # 1. Get file path (prefer provided file_path; fall back to adata.filename)
            file_path = mod_data.get('file_path')
            if file_path is None and hasattr(adata_obj, 'filename'):
                file_path = adata_obj.filename

            # 2. Create index array filled with -1; -1 indicates the patient lacks this modality
            indices_full = np.full((n_patients,), -1, dtype=np.int64)

            # 3. Build mapping: Patient ID -> row index in the h5ad file
            ptids_in_modality = adata_obj.obs.index.tolist()
            local_id_to_row_idx = {ptid: i for i, ptid in enumerate(ptids_in_modality)}

            # 4. Populate index array
            valid_global_indices = []
            for global_idx, ptid in enumerate(all_ptid):
                if ptid in local_id_to_row_idx:
                    indices_full[global_idx] = local_id_to_row_idx[ptid]
                    valid_global_indices.append(global_idx)

            if len(valid_global_indices) > 0:
                valid_global_indices = np.array(valid_global_indices)
                observed_idx_arr[valid_global_indices, config.modality_dict[mod_name]] = True
                for idx in valid_global_indices:
                    update_modality_combinations(idx, mod_char)

            # 5. Store only indices and file paths, not raw data
            data_dict[f'{mod_name}_origin_indices'] = indices_full
            data_dict[f'{mod_name}_file_path'] = file_path

    # 5. Generate modality combination indices (all arrays in data_dict now share the same length)
    print("Generating modality combination indices...")

    def get_modality_combinations(modality_str):
        from itertools import combinations
        chars = [char for char in modality_str]
        all_combs = []
        for r in range(1, len(chars) + 1):
            all_combs.extend(combinations(chars, r))
        sorted_combs = [''.join(sorted(comb)) for comb in all_combs]
        full_modality_str = ''.join(sorted(chars))
        if full_modality_str in sorted_combs:
            sorted_combs.remove(full_modality_str)
            sorted_combs.insert(0, full_modality_str)
        return {comb: i for i, comb in enumerate(sorted_combs)}

    # Dynamically build the combination string from input modalities
    full_modality_chars = ''.join(sorted(modality_chars_list)) # e.g., 'MRP'
    combination_to_index = get_modality_combinations(full_modality_chars)
    print('!!!!zzzzzz!!!!\n\n\n')
    print(combination_to_index)
    
    # modality_combinations is already sorted during the loop
    data_dict['modality_comb'] = np.array([combination_to_index.get(comb, -1) for comb in modality_combinations],
                                          dtype=np.int64)
    print(data_dict['modality_comb'])

    # 6. Split dataset (this logic remains unchanged as it is already generic)
    print("Splitting dataset into 90% train and 10% validation...")
    # Only split samples that have at least one modality
    any_modality_present_indices = np.where(np.any(observed_idx_arr, axis=1))[0]
    
    if len(any_modality_present_indices) == 0:
        print("Warning: No samples with any modality data found. Returning empty dictionaries.")
        return {}, {}, np.array([]), np.array([])
        
    stratify_labels = data_dict['modality_comb'][any_modality_present_indices]
    
    unique_labels, counts = np.unique(stratify_labels, return_counts=True)

    # 2. Identify classes with only a single sample
    single_sample_labels = unique_labels[counts == 1]

    if len(single_sample_labels) > 0:
        print(f"Found {len(single_sample_labels)} classes with only one sample. These will be forced into the training set.")
        
        # 3. Create a boolean mask marking samples in single-sample classes
        # This mask has the same length as any_modality_present_indices and stratify_labels
        is_single_sample_mask = np.isin(stratify_labels, single_sample_labels)
        
        # 4. Separate indices forced into the training set from indices safe to split
        # These are global indices
        force_train_idxs = any_modality_present_indices[is_single_sample_mask]
        
        # Global indices that can be safely stratified-split
        safe_to_split_indices = any_modality_present_indices[~is_single_sample_mask]
        # And their corresponding labels
        safe_stratify_labels = stratify_labels[~is_single_sample_mask]
        
        # 5. Perform stratified split only on safe data
        train_safe_idxs, valid_idxs = np.array([], dtype=int), np.array([], dtype=int)
        if len(safe_to_split_indices) > 0:
            # Check if remaining safe labels still have >1 class; otherwise stratification is impossible
            if len(np.unique(safe_stratify_labels)) > 1:
                train_safe_idxs, valid_idxs = train_test_split(
                    safe_to_split_indices,
                    test_size=0.1,
                    random_state=config.seed,
                    stratify=safe_stratify_labels
                )
            else:
                # If remaining samples all belong to one class, split without stratification
                print("Warning: Remaining samples for splitting all belong to one class. Splitting without stratification.")
                train_safe_idxs, valid_idxs = train_test_split(
                    safe_to_split_indices,
                    test_size=0.1,
                    random_state=config.seed,
                    stratify=None
                )

        # 6. Merge indices to form the final training and validation sets
        train_idxs = np.concatenate((force_train_idxs, train_safe_idxs))
        # valid_idxs is obtained from the split above and contains only safe samples

    else:
        # If there are no single-sample classes, proceed as usual
        print("No single-sample classes found. Proceeding with standard stratified split.")
        train_idxs, valid_idxs = train_test_split(
            any_modality_present_indices,
            test_size=0.1,
            random_state=config.seed,
            stratify=stratify_labels
        )

    # 7. Create final train and valid data dictionaries using the split indices
    print("Creating final train and valid data dictionaries...")
    train_data_dict = {}
    valid_data_dict = {}
    for key, value in data_dict.items():
        # Only slice arrays/lists/tensors whose length equals the total number of patients
        if isinstance(value, (np.ndarray, list, torch.Tensor)) and len(value) == n_patients:
            train_data_dict[key] = value[train_idxs]
            valid_data_dict[key] = value[valid_idxs]
        else:
            # Copy strings (e.g., file paths) or metadata directly
            train_data_dict[key] = value
            valid_data_dict[key] = value

    observed_idx_train = observed_idx_arr[train_idxs]
    observed_idx_valid = observed_idx_arr[valid_idxs]

    if save_path is not None:
        # Convert list to numpy array to support array indexing
        all_ptid_arr = np.array(all_ptid)
        
        # Get corresponding IDs
        train_ids = all_ptid_arr[train_idxs.astype(int)].tolist()
        valid_ids = all_ptid_arr[valid_idxs.astype(int)].tolist()
        
        split_info = {
            "train_ids": train_ids,
            "valid_ids": valid_ids
        }
        
        # Save as json
        json_file = os.path.join(save_path, "pretraining_dataset_split.json")
        with open(json_file, "w") as f:
            json.dump(split_info, f, indent=4)
        print(f"Dataset split indices saved to {json_file}")

    return train_data_dict, valid_data_dict, observed_idx_train, observed_idx_valid


@torch.no_grad()
def momentum_update(model_q, model_k, m=0.999):
    """
    Momentum update of the key encoder
    model_k = m * model_k + (1 - m) * model_q
    """
    for param_q, param_k in zip(model_q.parameters(), model_k.parameters()):
        param_k.data = param_k.data * m + param_q.data * (1. - m)

def collate_fn(batch):
    data, target_data, mcs, observeds = zip(*batch)
    modalities = data[0].keys()
    modalities2 = target_data[0].keys()
    collated_data = {modality: torch.tensor(np.stack([d[modality] for d in data])) for modality in modalities}
    collated_target_data = {modality: torch.tensor(np.stack([d[modality] for d in target_data])) for modality in modalities2}
    mcs = torch.tensor(mcs, dtype=torch.long)
    observeds = torch.tensor(np.vstack(observeds))
    return collated_data, collated_target_data, mcs, observeds


class MultiModalDataset(Dataset):
    def __init__(self, data_dict, observed_idx, config, vocab_dict):
        self.vocab_dict = vocab_dict
        self.config = config
        self.data_dict = data_dict
        
        # 1. Sorting logic
        mc = np.array(data_dict['modality_comb'])
        num_modalities_per_sample = np.sum(observed_idx, axis=1)
        sorted_internal_indices = np.argsort(num_modalities_per_sample)
        
        # 2. Core indices
        self.observed_idx = observed_idx[sorted_internal_indices]
        self.mc = mc[sorted_internal_indices]

        # 3. TEXT
        if 'TEXT_input_ids' in data_dict:
            self.text_input_ids = data_dict['TEXT_input_ids'][sorted_internal_indices]
            self.text_attention_mask = data_dict['TEXT_attention_mask'][sorted_internal_indices]

        # 4. Omics
        self.omics_indices = {}
        self.omics_paths = {}
        self.omics_gene_ids = {} # Still needed by collate_fn

        for mod in config.modality_dict.keys():
            if mod == 'TEXT': continue
            self.omics_paths[mod] = data_dict[f'{mod}_file_path']
            self.omics_indices[mod] = data_dict[f'{mod}_origin_indices'][sorted_internal_indices]
            if f'{mod}_gene_ids' in data_dict:
                self.omics_gene_ids[mod] = data_dict[f'{mod}_gene_ids']
        
        self.file_handles = {}

    def _get_file_handle(self, mod, path):
        import h5py
        pid = os.getpid()
        if mod not in self.file_handles or self.file_handles[mod]['pid'] != pid:
            self.file_handles[mod] = {'f': h5py.File(path, 'r'), 'pid': pid}
        return self.file_handles[mod]['f']
    
    def __len__(self):
        return len(self.observed_idx)

    def __getitem__(self, idx):
        # This method now returns raw data only, without tokenization/padding
        sample_raw = {}
        
        # 1. TEXT (already padded, fetch directly)
        if 'TEXT' in self.config.modality_dict and hasattr(self, 'text_input_ids'):
             sample_raw['TEXT_input_ids'] = self.text_input_ids[idx] # numpy
             sample_raw['TEXT_attention_mask'] = self.text_attention_mask[idx] # numpy

        # 2. Omics (read only)
        for mod in self.config.modality_dict.keys():
            if mod == 'TEXT': continue
            
            row_idx = self.omics_indices[mod][idx]
            
            if row_idx == -1: 
                # Missing marker: return None, to be handled by collate_fn
                sample_raw[mod] = None
            else:
                # Read file
                f = self._get_file_handle(mod, self.omics_paths[mod])
                # Compatible with layer reading
                layer_key = getattr(self.config, 'input_layer_key', None)
                if layer_key and 'layers' in f and layer_key in f['layers']:
                    raw_data = f['layers'][layer_key][row_idx]
                elif layer_key and layer_key in f:
                    raw_data = f[layer_key][row_idx]
                else:
                    raw_data = f['X'][row_idx]
                
                # Return raw 1D numpy array
                sample_raw[mod] = raw_data 

        mc = self.mc[idx]
        observed = self.observed_idx[idx]
        
        return sample_raw, mc, observed
    
class DataCollator:
    def __init__(self, config, vocab_dict, omics_gene_ids):
        """
        Requires vocab and gene_ids to be passed in for use during collation.
        """
        self.config = config
        self.vocab_dict = vocab_dict
        self.omics_gene_ids = omics_gene_ids

    def __call__(self, batch):
        from omix.tokenizer import random_mask_value, tokenize_and_pad_batch

        # Unzip batch
        # batch structure: [(sample_raw_dict, mc, observed), ...]
        raw_dicts, mcs, observeds = zip(*batch)
        
        batch_size = len(raw_dicts)
        collated_data = {}
        collated_target = {}
        
        # 1. TEXT processing
        if 'TEXT' in self.config.modality_dict:
            # Stack numpy arrays -> Tensor
            if 'TEXT_input_ids' in raw_dicts[0]:
                collated_data['TEXT_input_ids'] = torch.tensor(np.stack([d['TEXT_input_ids'] for d in raw_dicts]), dtype=torch.long)
                collated_data['TEXT_attention_mask'] = torch.tensor(np.stack([d['TEXT_attention_mask'] for d in raw_dicts]), dtype=torch.long)

        # 2. Omics processing
        for mod in self.config.modality_dict.keys():
            if mod == 'TEXT': continue
            
            # Collect all data for this modality in the current batch
            # If a sample is None (missing), construct an all-zero placeholder (for stacking)
            # Alternative: track None entries and pad after stacking
            
            # Get feature dimension (assuming the first non-None sample)
            n_features = len(self.omics_gene_ids[mod])
            raw_batch_list = []
            
            # Check whether any data is present; if not, all samples are missing
            valid_sample = next((d[mod] for d in raw_dicts if d[mod] is not None), None)
            
            if valid_sample is None:
                # Entire batch lacks this modality (rare, but possible)
                # Construct all-zero matrix
                raw_batch_matrix = np.zeros((batch_size, n_features), dtype=np.float32)
            else:
                # Populate data
                for d in raw_dicts:
                    if d[mod] is not None:
                        raw_batch_list.append(d[mod])
                    else:
                        # Fill missing values with 0 (ignored/padded during tokenization)
                        raw_batch_list.append(np.zeros(n_features, dtype=np.float32))
                raw_batch_matrix = np.vstack(raw_batch_list)

            # === Core: Batch Tokenization ===
            # Called once here to process the entire batch
            # tokenize_and_pad_batch automatically handles padding to align within the batch
            
            if mod == 'RNA': max_len = self.config.max_seq_len_rna
            elif mod == 'Protein': max_len = self.config.max_seq_len_protein
            elif mod == 'METHYL': max_len = self.config.max_seq_len_methyl
            else: print('error')

            tokenized = tokenize_and_pad_batch(
                raw_batch_matrix,
                self.omics_gene_ids[mod],
                max_len=max_len,
                vocab=self.vocab_dict[mod],
                pad_token=self.config.pad_token,
                pad_value=self.config.pad_value,
                append_cls=True,
                include_zero_gene=False
            )
            
            genes = tokenized['genes'] # Tensor (B, max_len)
            values = tokenized['values'].float() # Tensor (B, max_len)
            
            # === Batch Masking ===
            masked_values = random_mask_value(
                values,
                mask_ratio=self.config.mask_ratio,
                mask_value=self.config.mask_value,
                pad_value=self.config.pad_value
            )
            
            collated_data[f"{mod}_genes"] = genes
            collated_data[f"{mod}_values"] = masked_values
            collated_target[f"{mod}_targets"] = values # Raw values as targets

        mcs = torch.tensor(mcs, dtype=torch.long)
        observeds = torch.tensor(np.vstack(observeds))
        
        return collated_data, collated_target, mcs, observeds


def uniformity_loss(x, t=2):
    """
    Compute Uniformity Loss: measures how uniformly features are distributed on the hypersphere.
    x: (N, D) normalized feature vectors
    t: temperature parameter, default 2
    """
    # Compute pairwise Euclidean distances with pdist
    sq_dist = torch.pdist(x, p=2).pow(2)
    # Compute loss according to formula
    return sq_dist.mul(-t).exp().mean().log()

def train(
    loader,
    encoder_dict,
    fusion_model,
    momentum_encoder_dict,
    momentum_fusion_model,
    missing_embeds_dict,
    modality_patch_counts,
    vocab_dict,
    criterion_gep_gepc,
    scaler,
    optimizer,
    scheduler,
    device,
    config,
    logger,
    epoch,
    rank,
    vocab_mod,
) -> None:
    """
    Train the model for one epoch.
    Strategy: ALBEF-style Decoupling
    1. Teacher (Momentum): Sees Clean Data -> Generates Keys for MoCo.
    2. Student (Branch A): Sees Clean Data -> Generates Queries for CLIP/Uniformity.
    3. Student (Branch B): Sees Masked Data -> Generates Input for MLM/Reconstruction.
    """
    import wandb
    modality_dict = config.modality_dict

    fusion_model.train()
    for encoder in encoder_dict.values():
        encoder.train()

    total_loss, total_gep, total_gepc, total_gate_loss, total_simsiam_loss = 0.0, 0.0, 0.0, 0.0, 0.0
    
    sorted_keys = sorted(modality_dict.keys())
    all_pairs_stats = {
        f"{m1}-{m2}": {'sum': 0.0, 'count': 0} 
        for m1, m2 in combinations(sorted_keys, 2)
    }

    log_interval = config.log_interval
    start_time = time.time()

    modality_indices = list(range(config.num_modalities))
    modality_pairs = list(combinations(modality_indices, 2))
    pad_mod_id = vocab_mod[config.pad_token] 
    num_batches = len(loader)
    sim_metrics_accumulator = {'pos': [], 'neg': []}

    for batch, (batch_data, batch_targets, batch_mcs, batch_observed) in enumerate(loader):
        if isinstance(fusion_model, DDP):
            simclr_module = fusion_model.module.simclr
        else:
            simclr_module = fusion_model.simclr
            
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        steps_to_fill_queue = simclr_module.K // (config.batch_size * world_size)
    
        if epoch == 1 and batch < steps_to_fill_queue:
            current_simsiam_weight = 0.0
            uniformity_weight = 0.0
            protein_weight = 0.0
            simclr_module.T = 0.07
        else:
            current_simsiam_weight = config.simsiam_loss_weight
            uniformity_weight = config.uniformity_weight
            protein_weight = config.protein_loss_weight
            simclr_module.T = 0.07

        batch_samples = {k: v.to(device) for k, v in batch_data.items()}
        batch_targets = {k: v.to(device) for k, v in batch_targets.items()}
        batch_mcs = batch_mcs.to(device)
        batch_observed = batch_observed.to(device)
        list_of_all_losses = []
        final_simsiam_loss_item = 0.0

        # === 0. Momentum Update ===
        with torch.no_grad():
            for key, enc_q in encoder_dict.items():
                enc_q_base = enc_q.module if isinstance(enc_q, DDP) else enc_q
                enc_k = momentum_encoder_dict[key]
                momentum_update(enc_q_base, enc_k, m=0.999)
            fusion_base = fusion_model.module if isinstance(fusion_model, DDP) else fusion_model
            momentum_update(fusion_base, momentum_fusion_model, m=0.999)

        with torch.cuda.amp.autocast(enabled=config.amp):
            
            # Initialize containers
            batch_size = batch_observed.shape[0]
            
            # --- Containers: for MLM (Masked Input) ---
            fusion_input_cls_masked = []
            fusion_input_masked = []
            mod_types_list = []
            gene_token_embs_dict = {} # For decoder
            
            # --- Containers: for CLIP/MoCo (Clean Input) ---
            pre_fusion_map_clean = {} # Student Clean Output (Query)
            pre_fusion_map_k = {}     # Teacher Clean Output (Key)

            # ============================================================
            # Phase 1: Teacher Forward (Clean Data) -> Generate MoCo Keys
            # ============================================================
            with torch.no_grad():
                for modality in modality_dict.keys():
                    if modality == 'TEXT': real_seq_len = 1
                    else: real_seq_len = batch_samples[f"{modality}_genes"].shape[1]

                    full_out = torch.zeros((batch_size, real_seq_len, config.layer_size), device=device)
                    mask = batch_observed[:, modality_dict[modality]]
                    
                    if mask.sum() > 0: 
                        if modality == 'TEXT':
                            # Text is already clean
                            input_ids = batch_samples["TEXT_input_ids"][mask]
                            attention_mask = batch_samples["TEXT_attention_mask"][mask]
                            encoded_out_k, _ = momentum_encoder_dict[modality](
                                input_ids=input_ids, attention_mask=attention_mask
                            )
                        else:
                            # Omics: use batch_targets (Clean Values)
                            input_genes = batch_samples[f"{modality}_genes"][mask]
                            input_values_clean = batch_targets[f"{modality}_targets"][mask] # <--- Key: use Clean
                            src_key_padding_mask = input_genes.eq(vocab_dict[modality][config.pad_token])
                            
                            encoded_out_k, _ = momentum_encoder_dict[modality](
                                src=input_genes, values=input_values_clean, 
                                src_key_padding_mask=src_key_padding_mask,
                                return_seq_embedding=True
                            )
                            
                        encoded_out_k = momentum_fusion_model.run_adapter(modality, encoded_out_k)
                        full_out[mask] = encoded_out_k
                    
                    pre_fusion_map_k[modality_dict[modality]] = full_out

            # ============================================================
            # Phase 2: Student Forward (Clean Data) -> Generate CLIP Queries
            # ============================================================
            # Helps Student learn Clean data alignment without being biased by mask noise
            for modality in modality_dict.keys():
                if modality == 'TEXT': real_seq_len = 1
                else: real_seq_len = batch_samples[f"{modality}_genes"].shape[1]
                
                # Initialize Clean buffer
                encoded_samples_clean = torch.zeros((batch_size, real_seq_len, config.layer_size), device=device)
                mask = batch_observed[:, modality_dict[modality]]

                if mask.sum() > 0:
                    if modality == 'TEXT':
                        input_ids = batch_samples["TEXT_input_ids"][mask]
                        attention_mask = batch_samples["TEXT_attention_mask"][mask]
                        encoded_output, _ = encoder_dict[modality](input_ids=input_ids, attention_mask=attention_mask)
                        encoded_samples_clean[mask] = encoded_output
                    else:
                        input_genes = batch_samples[f"{modality}_genes"][mask]
                        input_values_clean = batch_targets[f"{modality}_targets"][mask] # <--- Key: use Clean
                        src_key_padding_mask = input_genes.eq(vocab_dict[modality][config.pad_token])
                        
                        encoded_output, _ = encoder_dict[modality].module(
                            src=input_genes, values=input_values_clean,
                            src_key_padding_mask=src_key_padding_mask,
                            return_seq_embedding=True
                        )
                        encoded_samples_clean[mask] = encoded_output
                
                # Impute missing modalities (also needed in Clean Pass to avoid DDP desync, even though SimCLR ignores imputed entries)
                if (~mask).sum() > 0:
                    correct_missing_embeds_bank = missing_embeds_dict[modality]
                    encoded_samples_clean[~mask] = correct_missing_embeds_bank[batch_mcs[~mask], modality_dict[modality]]

                # Adapter
                if isinstance(fusion_model, DDP):
                    encoded_samples_clean = fusion_model.module.run_adapter(modality, encoded_samples_clean)
                else:
                    encoded_samples_clean = fusion_model.run_adapter(modality, encoded_samples_clean)
                
                pre_fusion_map_clean[modality_dict[modality]] = encoded_samples_clean

            # ============================================================
            # Phase 3: Student Forward (Masked Data) -> Generate MLM Input
            # ============================================================
            modality_dict_keys = []
            
            for modality in modality_dict.keys():
                if modality == 'TEXT': real_seq_len = 1
                else: real_seq_len = batch_samples[f"{modality}_genes"].shape[1]

                num_patches = modality_patch_counts[modality]
                mod_id = vocab_mod[modality]
                current_mod_types = torch.full((batch_size, num_patches), mod_id, dtype=torch.long, device=device)  
                modality_padding_mask = torch.zeros((batch_size, num_patches), dtype=torch.bool, device=device)
                
                encoded_samples_masked = torch.zeros((batch_size, real_seq_len, config.layer_size), device=device)
                mask = batch_observed[:, modality_dict[modality]]

                if mask.sum() > 0:
                    if modality == 'TEXT':
                        # Text is not masked; reuse Clean output directly to save computation
                        # Recomputing is too slow; Text is already clean, so directly use Phase 2 output
                        # Note: pre_fusion_map_clean has already passed through the adapter, so use it directly here
                        encoded_samples_masked[mask] = pre_fusion_map_clean[modality_dict[modality]][mask]
                    else:
                        # Omics: use batch_samples (Masked Values)
                        input_genes = batch_samples[f"{modality}_genes"][mask]
                        input_values_masked = batch_samples[f"{modality}_values"][mask] # <--- Key: use Masked
                        src_key_padding_mask = input_genes.eq(vocab_dict[modality][config.pad_token])
                        
                        if modality not in gene_token_embs_dict:
                            gene_embs_shape = (batch_size, real_seq_len, config.layer_size)
                            gene_token_embs_dict[modality] = torch.zeros(gene_embs_shape, device=device)

                        encoded_output, gene_token_embs = encoder_dict[modality].module(
                            src=input_genes, values=input_values_masked,
                            src_key_padding_mask=src_key_padding_mask,
                            return_seq_embedding=True
                        )
                        encoded_samples_masked[mask] = encoded_output
                        gene_token_embs_dict[modality][mask] = gene_token_embs
                
                if (~mask).sum() > 0:
                    correct_missing_embeds_bank = missing_embeds_dict[modality]
                    # encoded_samples_masked[~mask] = correct_missing_embeds_bank[batch_mcs[~mask], modality_dict[modality]]

                    missing_part = correct_missing_embeds_bank[batch_mcs[~mask], modality_dict[modality]]
    
                    # [Fix]: if TEXT, manually pass missing_part through the Adapter once
                    if modality == 'TEXT':
                        # Note: may need unsqueeze/reshape to match Adapter input shape if it expects (B, L, D) or (N, D)
                        # Assumes run_adapter accepts (N, D), or unsqueeze to (N, 1, D) then squeeze back
                        # Also account for DDP wrapping
                        fusion_base = fusion_model.module if isinstance(fusion_model, DDP) else fusion_model
                        missing_part = fusion_base.run_adapter(modality, missing_part)

                    # Assign back into Tensor
                    encoded_samples_masked[~mask] = missing_part
                
                # Adapter
                if modality != 'TEXT': # Text already passed through Adapter (reused from Clean); Omics still needs it
                     if isinstance(fusion_model, DDP):
                        encoded_samples_masked = fusion_model.module.run_adapter(modality, encoded_samples_masked)
                     else:
                        encoded_samples_masked = fusion_model.run_adapter(modality, encoded_samples_masked)
                
                current_mod_types[modality_padding_mask] = pad_mod_id
                
                # Prepare Fusion Model inputs (Masked)
                fusion_input_cls_masked.append(encoded_samples_masked[:,0,:].unsqueeze(1).clone())
                fusion_input_masked.append(encoded_samples_masked.clone())
                mod_types_list.append(current_mod_types)
                modality_dict_keys.append(modality)


            # ============================================================
            # Phase 4: Loss Calculation
            # ============================================================

            # --- 4.1 Uniformity Loss (using Clean Features) ---
            uni_loss_sum = torch.tensor(0.0, device=device)
            uni_count = 0
            for mod_name, mod_idx in config.modality_dict.items():
                mask = batch_observed[:, mod_idx]
                if mask.sum() > 1:
                    raw_h = pre_fusion_map_clean[mod_idx] # Use Clean Feature
                    valid_h = raw_h[mask]
                    valid_h_cls = valid_h[:, 0, :]
                    
                    simclr_module = fusion_model.module.simclr if isinstance(fusion_model, DDP) else fusion_model.simclr
                    z = simclr_module.project_q(valid_h_cls, mod_name)
                    z = F.normalize(z, dim=1)
                    current_uni_loss = uniformity_loss(z)
                    if mod_name == 'Protein':
                        current_uni_loss = current_uni_loss * protein_weight 
                    uni_loss_sum += current_uni_loss
                    uni_count += 1
                    
            final_uni_loss = torch.tensor(0.0, device=device)
            if uni_count > 0: final_uni_loss = uni_loss_sum / uni_count
            list_of_all_losses.append(uniformity_weight * final_uni_loss)
            if rank == 0 and batch % log_interval == 0:
                wandb.log({"train/uniformity_loss": final_uni_loss.item()}, commit=False)

            # --- 4.2 Fusion Forward & SimCLR (Clean Maps for SimCLR, Masked Input for MLM) ---
            
            # To prevent DDP errors (unused parameters), ensure dummy loss covers all parameters
            # especially when some modalities are missing in a batch
            
            mod_types = torch.cat(mod_types_list, dim=1)
            
            # [Core call]
            # inputs: fusion_input_cls_masked (Masked, for internal MLM interaction)
            # pre_fusion_map: pre_fusion_map_clean (Clean, for computing SimCLR Loss)
            # pre_fusion_map_k: pre_fusion_map_k (Clean, for SimCLR Target)
            hidden_x, simclr_loss_val, batch_sim_stats = fusion_model(
                    *fusion_input_cls_masked, 
                    expert_indices=batch_mcs, 
                    mod_types=mod_types,
                    calculate_simclr=True,
                    batch_observed=batch_observed,
                    pre_fusion_map=pre_fusion_map_clean,  # <--- Clean Query
                    pre_fusion_map_k=pre_fusion_map_k,    # <--- Clean Key
                    modality_pairs=modality_pairs,
                    text_loss_weight=config.text_loss_weight,
                    bio_loss_weight=config.bio_loss_weight,
                    protein_loss_weight=protein_weight,
                    training=True
                )
            
            if batch_sim_stats:
                sim_metrics_accumulator['pos'].append(batch_sim_stats['avg_pos_sim'])
                sim_metrics_accumulator['neg'].append(batch_sim_stats['avg_neg_sim'])
            
            list_of_all_losses.append(current_simsiam_weight * simclr_loss_val)
            total_simsiam_loss += simclr_loss_val.item()

            # --- 4.3 MLM Loss (GEP/GEPC) using Masked Input outputs ---
            tmp_gepc_loss = 0.0
            tmp_gep_loss = 0.0

            for index, modality in enumerate(modality_dict_keys):
                if modality == 'TEXT': continue # No reconstruction for TEXT

                present_mask = batch_observed[:, config.modality_dict[modality]]
                if not present_mask.any():
                    # Dummy Loss to prevent DDP errors
                    current_enc = encoder_dict[modality].module if isinstance(encoder_dict[modality], DDP) else encoder_dict[modality]
                    dummy_loss_all = sum(p.sum() for p in current_enc.parameters()) * 0.0
                    list_of_all_losses.append(dummy_loss_all)
                else:
                    # Retrieve Fusion Output corresponding to Masked Input
                    original_sequence_subset = fusion_input_masked[index][present_mask]
                    condition_hidden_x_subset = torch.squeeze(torch.cat(hidden_x, dim=-1)[present_mask], dim=1)
                    
                    # AdaLN modulation
                    modality_hidden_x_subset = fusion_model.module.get_adaln(original_sequence_subset, condition_hidden_x_subset)
                    
                    # Decoder input
                    modality_gene_embs_subset = gene_token_embs_dict[modality][present_mask]
                    
                    # Use Clean Values as targets
                    targets_subset = batch_targets[f"{modality}_targets"][present_mask]
                    # Determine mask positions from Masked Values
                    values_subset = batch_samples[f"{modality}_values"][present_mask]
                    masked_positions = values_subset.eq(config.mask_value)

                    # Decoder Forward
                    output_dict = encoder_dict[modality].module.decode_only(modality_hidden_x_subset, modality_gene_embs_subset)

                    loss_gep = criterion_gep_gepc(
                        output_dict["mlm_output"], targets_subset, masked_positions
                    )
                    loss_gepc = criterion_gep_gepc(
                        output_dict["mvc_output"], targets_subset, masked_positions
                    )

                    list_of_all_losses.append(loss_gep)
                    list_of_all_losses.append(loss_gepc)

                    tmp_gep_loss += loss_gep.item()
                    tmp_gepc_loss += loss_gepc.item()

            gate_loss = fusion_model.module.gate_loss()
            list_of_all_losses.append(config.gate_loss_weight * gate_loss)
            
            # Sum losses
            loss = sum(list_of_all_losses)
        
        # Backward & Optimizer Step (unchanged)
        original_loss_item = loss.item()
        loss = loss / config.gradient_accumulation_steps
        scaler.scale(loss).backward()
        
        if (batch + 1) % config.gradient_accumulation_steps == 0 or (batch + 1) == num_batches:
            scaler.unscale_(optimizer)
            all_params = []
            for param_group in optimizer.param_groups:
                all_params.extend(param_group['params'])
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Logging (unchanged)
        total_loss += original_loss_item
        total_gep += tmp_gep_loss
        total_gepc += tmp_gepc_loss
        total_gate_loss += gate_loss.item()
        total_simsiam_loss += final_simsiam_loss_item
        
        if batch % log_interval == 0 and batch > 0:
            lr = scheduler.get_last_lr()[0]
            ms_per_batch = (time.time() - start_time) * 1000 / log_interval
            cur_loss = total_loss / log_interval
            cur_gep = total_gep / log_interval if config.GEP else 0.0
            cur_gepc = total_gepc / log_interval if config.GEPC else 0.0
            cur_gate_loss = total_gate_loss / log_interval
            cur_simsiam_loss = total_simsiam_loss / log_interval
            sim_log_str = ""
            sim_posneg_str = ""
            
            if rank == 0:
                temp_str = ""
                if batch_sim_stats and 'temp' in batch_sim_stats:
                    temp_str = f" | T: {batch_sim_stats['temp']:.4f}"
                if sim_metrics_accumulator['pos']: 
                    avg_pos = sum(sim_metrics_accumulator['pos']) / len(sim_metrics_accumulator['pos'])
                    avg_neg = sum(sim_metrics_accumulator['neg']) / len(sim_metrics_accumulator['neg'])
                    gap = avg_pos - avg_neg
                    sim_posneg_str = f"Pos Sim: {avg_pos:.4f} | Neg Sim: {avg_neg:.4f} | GAP: {gap:.4f}{temp_str}"

                # Pairwise similarities on Clean Map can be computed manually here for logging (optional, or use SimCLR stats directly)
                # ... (original Sim Stats Logging logic can be kept)
                
                logger.info(
                    f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | "
                    f"lr {lr:05.5f} | ms/batch {ms_per_batch:5.2f} | "
                    f"loss {cur_loss:5.2f} | "
                    f"gate {cur_gate_loss:5.2f} |"
                    f"simclr {cur_simsiam_loss:5.2f} |"
                    f"{sim_posneg_str} | " +
                    f"uniform :{final_uni_loss.item():5.2f} | "
                    + (f"gep {cur_gep:5.2f} | " if config.GEP else "")
                    + (f"gepc {cur_gepc:5.2f} | " if config.GEPC else "")
                )
            
            total_loss = 0; total_gep = 0; total_gepc = 0; total_gate_loss = 0; total_simsiam_loss = 0
            start_time = time.time()
            sim_metrics_accumulator = {'pos': [], 'neg': []}

def define_wandb_metrcis():
    import wandb

    wandb.define_metric("valid/loss", summary="min", step_metric="epoch")
    wandb.define_metric("test/avg_bio", summary="max")


import time
import warnings
from itertools import combinations

import torch
import torch.nn.functional as F
import wandb
from tqdm import tqdm

# Assumes other dependencies used in train (e.g., time, warnings) are already imported

def evaluate(
    loader,
    encoder_dict,
    fusion_model,
    missing_embeds_dict,
    modality_patch_counts,
    vocab_dict,
    criterion_gep_gepc,
    device,
    config,
    epoch,
    logger,
    rank,
    vocab_mod
) -> float:
    """
    Evaluate the model on the validation data.
    Strictly decoupled: 
    - Clean Pass -> CLIP metrics
    - Masked Pass -> MLM metrics
    """
    import wandb
    modality_dict = config.modality_dict

    # 1. Switch to evaluation mode
    fusion_model.eval()
    for encoder in encoder_dict.values():
        encoder.eval()

    # Use unwrapped models during evaluation
    unwrapped_fusion_model = fusion_model.module if isinstance(fusion_model, DDP) else fusion_model
    unwrapped_encoder_dict = {
        name: (model.module if isinstance(model, DDP) else model) 
        for name, model in encoder_dict.items()
    }

    total_loss, total_gep, total_gepc, total_gate_loss, total_simsiam_loss = 0.0, 0.0, 0.0, 0.0, 0.0
    
    sorted_keys = sorted(modality_dict.keys())
    all_pairs_stats = {
        f"{m1}-{m2}": {'sum': 0.0, 'count': 0} 
        for m1, m2 in combinations(sorted_keys, 2)
    }
    sim_metrics_accumulator = {'pos': [], 'neg': []}
    
    modality_indices = list(range(config.num_modalities))
    modality_pairs = list(combinations(modality_indices, 2))
    pad_mod_id = vocab_mod[config.pad_token]

    # Initialize avg_uni_loss to avoid logging errors
    avg_uni_loss = 0.0

    with torch.no_grad():
        for batch, (batch_data, batch_targets, batch_mcs, batch_observed) in enumerate(tqdm(loader, disable=(rank != 0))):
            batch_samples = {k: v.to(device) for k, v in batch_data.items()}
            batch_targets = {k: v.to(device) for k, v in batch_targets.items()}
            batch_mcs = batch_mcs.to(device)
            batch_observed = batch_observed.to(device)
            list_of_all_losses = []
            
            batch_size = batch_observed.shape[0]

            with torch.cuda.amp.autocast(enabled=config.amp):
                
                # =========================================================
                # Pass 1: Clean Data (for CLIP / Uniformity)
                # =========================================================
                pre_fusion_map_clean = {} 
                
                for modality in modality_dict.keys():
                    mask = batch_observed[:, modality_dict[modality]]
                    if mask.sum() == 0: continue

                    if modality == 'TEXT': real_seq_len = 1
                    else: real_seq_len = batch_samples[f"{modality}_genes"].shape[1]
                    
                    # Prepare Clean Output container
                    full_out_clean = torch.zeros((batch_size, real_seq_len, config.layer_size), device=device)

                    if modality == 'TEXT':
                        input_ids = batch_samples["TEXT_input_ids"][mask]
                        attention_mask = batch_samples["TEXT_attention_mask"][mask]
                        encoded_out_clean, _ = unwrapped_encoder_dict[modality](
                            input_ids=input_ids, attention_mask=attention_mask
                        )
                    else:
                        input_genes = batch_samples[f"{modality}_genes"][mask]
                        # [Key] Use Clean Targets as Input Values
                        input_values_clean = batch_targets[f"{modality}_targets"][mask] 
                        src_key_padding_mask = input_genes.eq(vocab_dict[modality][config.pad_token])
                        
                        encoded_out_clean, _ = unwrapped_encoder_dict[modality](
                            src=input_genes, values=input_values_clean, 
                            src_key_padding_mask=src_key_padding_mask,
                            return_seq_embedding=True
                        )
                    
                    # Impute missing modalities (for Adapter alignment)
                    if (~mask).sum() > 0:
                        correct_missing_embeds_bank = missing_embeds_dict[modality]
                        full_out_clean[~mask] = correct_missing_embeds_bank[batch_mcs[~mask], modality_dict[modality]]
                    else:
                        full_out_clean[mask] = encoded_out_clean

                    full_out_clean = unwrapped_fusion_model.run_adapter(modality, full_out_clean)
                    pre_fusion_map_clean[modality_dict[modality]] = full_out_clean

                # =========================================================
                # Pass 2: Masked Data (for MLM Reconstruction)
                # =========================================================
                fusion_input_cls_masked = []
                fusion_input_masked = []
                mod_types_list = []
                modality_dict_keys = []
                gene_token_embs_dict = {}

                for modality in modality_dict.keys():
                    if modality == 'TEXT': real_seq_len = 1
                    else: real_seq_len = batch_samples[f"{modality}_genes"].shape[1]

                    num_patches = modality_patch_counts[modality]
                    mod_id = vocab_mod[modality]
                    
                    # Initialize containers
                    encoded_samples_masked = torch.zeros((batch_size, real_seq_len, config.layer_size), device=device)
                    current_mod_types = torch.full((batch_size, num_patches), mod_id, dtype=torch.long, device=device)
                    modality_padding_mask = torch.zeros((batch_size, num_patches), dtype=torch.bool, device=device)
                    
                    mask = batch_observed[:, modality_dict[modality]]

                    if mask.sum() > 0:
                        if modality == 'TEXT':
                            # Text is not masked; reuse Clean Pass output directly to save computation
                            encoded_samples_masked[mask] = pre_fusion_map_clean[modality_dict[modality]][mask]
                        else:
                            # [Key] Use Masked Samples
                            input_genes = batch_samples[f"{modality}_genes"][mask]
                            input_values_masked = batch_samples[f"{modality}_values"][mask]
                            
                            if modality not in gene_token_embs_dict:
                                gene_embs_shape = (batch_size, real_seq_len, config.layer_size)
                                gene_token_embs_dict[modality] = torch.zeros(gene_embs_shape, device=device)

                            src_key_padding_mask = input_genes.eq(vocab_dict[modality][config.pad_token])
                            
                            encoded_output, gene_token_embs = unwrapped_encoder_dict[modality](
                                src=input_genes, values=input_values_masked,
                                src_key_padding_mask=src_key_padding_mask,
                                return_seq_embedding=True
                            )
                            encoded_samples_masked[mask] = encoded_output
                            gene_token_embs_dict[modality][mask] = gene_token_embs

                    # Impute missing modalities
                    if (~mask).sum() > 0:
                        correct_missing_embeds_bank = missing_embeds_dict[modality]
                        # 1. Fetch Raw Missing Embeddings
                        missing_part = correct_missing_embeds_bank[batch_mcs[~mask], modality_dict[modality]]
                        
                        # 2. If TEXT, manually pass through Adapter once
                        if modality == 'TEXT':
                            missing_part = unwrapped_fusion_model.run_adapter(modality, missing_part)

                        # 3. Fill into Tensor
                        encoded_samples_masked[~mask] = missing_part
                    
                    # Adapter (Text already reused Clean output so skip; Omics still needs it)
                    if modality != 'TEXT':
                        encoded_samples_masked = unwrapped_fusion_model.run_adapter(modality, encoded_samples_masked)

                    current_mod_types[modality_padding_mask] = pad_mod_id
                    fusion_input_cls_masked.append(encoded_samples_masked[:,0,:].unsqueeze(1).clone())
                    fusion_input_masked.append(encoded_samples_masked.clone())
                    mod_types_list.append(current_mod_types)
                    modality_dict_keys.append(modality)

                # =========================================================
                # Metrics 1: Uniformity (Based on Clean)
                # =========================================================
                uni_loss_sum = 0.0
                uni_count = 0
                for mod_name, mod_idx in config.modality_dict.items():
                    mask = batch_observed[:, mod_idx]
                    if mask.sum() > 1:
                        # Use Clean output from Pass 1
                        raw_h = pre_fusion_map_clean[mod_idx].detach() 
                        h_cls = raw_h[mask][:, 0, :]
                        z = unwrapped_fusion_model.get_z(h_cls, mod_name)
                        sq_dist = torch.pdist(z, p=2).pow(2)
                        uni_l = sq_dist.mul(-2).exp().mean().log()
                        uni_loss_sum += uni_l.item()
                        uni_count += 1
                if uni_count > 0:
                    avg_uni_loss = uni_loss_sum / uni_count

                # =========================================================
                # Metrics 2: CLIP Similarity Statistics (Based on Clean)
                # =========================================================
                batch_z_map = {}
                for mod_name, mod_idx in modality_dict.items():
                    mask = batch_observed[:, mod_idx]
                    if mask.sum() > 0:
                        raw_h = pre_fusion_map_clean[mod_idx].detach()
                        h_cls = raw_h[:, 0, :] 
                        z = unwrapped_fusion_model.get_z(h_cls, mod_name)
                        batch_z_map[mod_name] = z

                for m1, m2 in combinations(sorted_keys, 2):
                    if m1 not in batch_z_map or m2 not in batch_z_map: continue
                    mod_idx1, mod_idx2 = modality_dict[m1], modality_dict[m2]
                    mask1 = batch_observed[:, mod_idx1]
                    mask2 = batch_observed[:, mod_idx2]
                    common_mask = mask1 & mask2
                    
                    if common_mask.sum() > 0:
                        z1 = batch_z_map[m1][common_mask]
                        z2 = batch_z_map[m2][common_mask]
                        sim_scores = F.cosine_similarity(z1, z2, dim=1)
                        
                        key = f"{m1}-{m2}"
                        all_pairs_stats[key]['sum'] += sim_scores.sum().item()
                        all_pairs_stats[key]['count'] += sim_scores.shape[0]

                # =========================================================
                # Metrics 3: OmniFusionBlock Forward & Loss
                # =========================================================
                mod_types = torch.cat(mod_types_list, dim=1)
                
                # Note:
                # 1. fusion_input_cls_masked -> for MLM interaction (Masked)
                # 2. pre_fusion_map_clean -> for SimCLR computation (Clean)
                # 3. pre_fusion_map_k -> During validation, we typically inspect "In-Batch" alignment,
                #    or "Validation Set vs Training Queue" alignment.
                #    The simplest approach is passing pre_fusion_map_clean as K to compute In-Batch SimCLR Loss.
                
                hidden_x, simclr_loss_val, batch_sim_stats = unwrapped_fusion_model(
                    *fusion_input_cls_masked, 
                    expert_indices=batch_mcs, 
                    mod_types=mod_types,
                    calculate_simclr=True,
                    batch_observed=batch_observed,
                    pre_fusion_map=pre_fusion_map_clean,    # Query (Clean)
                    pre_fusion_map_k=pre_fusion_map_clean,  # Key (Clean - Self Contrast)
                    modality_pairs=modality_pairs,
                    text_loss_weight=config.text_loss_weight,
                    bio_loss_weight=config.bio_loss_weight,
                    training=False # Do not update Queue
                )
                
                list_of_all_losses.append(config.simsiam_loss_weight * simclr_loss_val)
                total_simsiam_loss += simclr_loss_val.item()
                if batch_sim_stats:
                    sim_metrics_accumulator['pos'].append(batch_sim_stats['avg_pos_sim'])
                    sim_metrics_accumulator['neg'].append(batch_sim_stats['avg_neg_sim'])
                
                # --- MLM Loss (Masked) ---
                tmp_gep_loss = 0.0
                tmp_gepc_loss = 0.0
                for index, modality in enumerate(modality_dict_keys):
                    if modality == 'TEXT': continue

                    present_mask = batch_observed[:, config.modality_dict[modality]]
                    if present_mask.any():
                        # Use Hidden States from Masked Pass
                        original_sequence_subset = fusion_input_masked[index][present_mask]
                        condition_hidden_x_subset = torch.squeeze(torch.cat(hidden_x, dim=-1)[present_mask], dim=1)
                        modality_hidden_x_subset = unwrapped_fusion_model.get_adaln(original_sequence_subset, condition_hidden_x_subset)
                        
                        modality_gene_embs_subset = gene_token_embs_dict[modality][present_mask]
                        # Input: mask positions from Masked Values
                        values_subset = batch_samples[f"{modality}_values"][present_mask]
                        # Target: Clean Values
                        targets_subset = batch_targets[f"{modality}_targets"][present_mask]
                        
                        output_dict = unwrapped_encoder_dict[modality].decode_only(modality_hidden_x_subset, modality_gene_embs_subset)
                        masked_positions = values_subset.eq(config.mask_value)

                        if masked_positions.any():
                            loss_gep = criterion_gep_gepc(output_dict["mlm_output"], targets_subset, masked_positions)
                            loss_gepc = criterion_gep_gepc(output_dict["mvc_output"], targets_subset, masked_positions)
                            list_of_all_losses.append(loss_gep)
                            list_of_all_losses.append(loss_gepc)
                            tmp_gep_loss += loss_gep.item()
                            tmp_gepc_loss += loss_gepc.item()

                total_gep += tmp_gep_loss
                total_gepc += tmp_gepc_loss

                gate_loss = unwrapped_fusion_model.gate_loss()
                list_of_all_losses.append(config.gate_loss_weight * gate_loss)
                total_gate_loss += gate_loss.item()
                
                if list_of_all_losses:
                    final_loss_per_batch = torch.stack(list_of_all_losses).sum()
                    total_loss += final_loss_per_batch.item()

    # --- Subsequent logging unchanged ---
    num_batches = len(loader)
    if num_batches == 0:
        return 0.0

    avg_loss = total_loss / num_batches
    avg_gep = total_gep / num_batches
    avg_gepc = total_gepc / num_batches
    avg_gate = total_gate_loss / num_batches
    avg_simsiam = total_simsiam_loss / num_batches

    sim_log_dict = {}
    sim_log_str = ""
    for pair_key, stats in all_pairs_stats.items():
        if stats['count'] > 0:
            avg_sim = stats['sum'] / stats['count']
            sim_log_dict[f"valid/sim_{pair_key}"] = avg_sim
            sim_log_str += f" | {pair_key}: {avg_sim:.4f}"
        else:
            sim_log_str += f" | {pair_key}: ----"

    sim_posneg_str = ""
    if sim_metrics_accumulator['pos']:
        avg_pos = sum(sim_metrics_accumulator['pos']) / len(sim_metrics_accumulator['pos'])
        avg_neg = sum(sim_metrics_accumulator['neg']) / len(sim_metrics_accumulator['neg'])
        gap = avg_pos - avg_neg
        sim_posneg_str = f"Pos Sim: {avg_pos:.4f} | Neg Sim: {avg_neg:.4f} | GAP: {gap:.4f}"
    
    if rank == 0:
        logger.info(
            f"| epoch {epoch:3d} | valid loss {avg_loss:5.2f} | "
            f"gate {avg_gate:5.2f} | "
            f"simclr {avg_simsiam:5.2f} |"
            f"{sim_log_str} | "
            f"{sim_posneg_str} | "
            + f"uni: {avg_uni_loss:5.2f} |"
            + (f"gep {avg_gep:5.2f} |" if config.GEP else "")
            + (f"gepc {avg_gepc:5.2f} |" if config.GEPC else "")
        )

        wandb_dict = {
            "valid/loss": avg_loss,
            "valid/gep_loss": avg_gep,
            "valid/gepc_loss": avg_gepc,
            "valid/gate_loss": avg_gate,
            "valid/simclr_loss": avg_simsiam,
            "epoch": epoch,
        }
        if sim_metrics_accumulator['pos']:
            wandb_dict["valid/sim_pos"] = avg_pos
            wandb_dict["valid/sim_neg"] = avg_neg
            wandb_dict["valid/sim_gap"] = gap

        wandb_dict.update(sim_log_dict)
        wandb.log(wandb_dict)
        
    return avg_loss


def predict(
    model: nn.Module,
    loader: DataLoader,
    vocab,
    config,
    device,
) -> float:
    """
    Evaluate the model on the evaluation data.
    """
    model.eval()

    predictions = []
    with torch.no_grad():
        for batch_data in loader:
            input_gene_ids = batch_data["gene_ids"].to(device)
            input_values = batch_data["values"].to(device)
            target_values = batch_data["target_values"].to(device)
            batch_labels = batch_data["batch_labels"].to(device)
            celltype_labels = batch_data["celltype_labels"].to(device)

            src_key_padding_mask = input_gene_ids.eq(vocab[config.pad_token])

            with torch.cuda.amp.autocast(enabled=config.amp):
                output_dict = model(
                    input_gene_ids,
                    input_values,
                    src_key_padding_mask=src_key_padding_mask,
                    batch_labels=batch_labels
                    if config.use_batch_labels or config.DSBN
                    else None,
                    CLS=config.CLS,
                    MVC=config.GEPC,
                    ECS=config.ESC,
                )

                output_values = output_dict["cls_output"]
                preds = output_values.argmax(1).cpu().numpy()
                predictions.append(preds)

    return np.concatenate(predictions, axis=0)


# %% inference
def test(
    model: nn.Module, adata: DataLoader, gene_ids, vocab, config, device, logger
) -> float:
    all_counts = (
        adata.layers[config.input_layer_key].toarray()
        if issparse(adata.layers[config.input_layer_key])
        else adata.layers[config.input_layer_key]
    )

    celltypes_labels = adata.obs["celltype_id"].tolist()  # make sure count from 0
    celltypes_labels = np.array(celltypes_labels)

    batch_ids = adata.obs["batch_id"].tolist()
    batch_ids = np.array(batch_ids)

    tokenized_test = tokenize_and_pad_batch(
        all_counts,
        gene_ids,
        max_len=config.max_seq_len,
        vocab=vocab,
        pad_token=config.pad_token,
        pad_value=config.pad_value,
        append_cls=True,  # append <cls> token at the beginning
        include_zero_gene=config.include_zero_gene,
    )

    input_values_test = random_mask_value(
        tokenized_test["values"],
        mask_ratio=config.mask_ratio,
        mask_value=config.mask_value,
        pad_value=config.pad_value,
    )

    test_data_pt = {
        "gene_ids": tokenized_test["genes"],
        "values": input_values_test,
        "target_values": tokenized_test["values"],
        "batch_labels": torch.from_numpy(batch_ids).long(),
        "celltype_labels": torch.from_numpy(celltypes_labels).long(),
    }

    test_loader = DataLoader(
        dataset=SeqDataset(test_data_pt),
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=min(len(os.sched_getaffinity(0)), config.batch_size // 2),
        pin_memory=True,
    )

    model.eval()
    predictions = predict(
        model,
        test_loader,
        vocab,
        config,
        device,
    )

    # compute accuracy, precision, recall, f1
    accuracy = accuracy_score(celltypes_labels, predictions)
    precision = precision_score(celltypes_labels, predictions, average="macro")
    recall = recall_score(celltypes_labels, predictions, average="macro")
    macro_f1 = f1_score(celltypes_labels, predictions, average="macro")
    micro_f1 = f1_score(celltypes_labels, predictions, average="micro")

    logger.info(
        f"Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, "
        f"Macro F1: {macro_f1:.3f}, Micro F1: {micro_f1:.3f}"
    )

    results = {
        "test/accuracy": accuracy,
        "test/precision": precision,
        "test/recall": recall,
        "test/macro_f1": macro_f1,
        "test/micro_f1": micro_f1,
    }

    return predictions, celltypes_labels, results


def eval_testdata(
    model: nn.Module,
    adata_t: AnnData,
    gene_ids,
    vocab,
    config,
    logger,
    include_types: List[str] = ["cls"],
) -> Optional[Dict]:
    """evaluate the model on test dataset of adata_t"""
    model.eval()

    # copy adata_t to avoid reuse previously computed results stored in adata_t
    adata_t = adata_t.copy()

    all_counts = (
        adata_t.layers[config.input_layer_key].toarray()
        if issparse(adata_t.layers[config.input_layer_key])
        else adata_t.layers[config.input_layer_key]
    )

    celltypes_labels = adata_t.obs["celltype"].tolist()
    celltypes_labels = np.array(celltypes_labels)

    batch_ids = adata_t.obs["batch_id"].tolist()
    batch_ids = np.array(batch_ids)

    # Evaluate cls cell embeddings
    if "cls" in include_types:
        logger.info("Evaluating cls cell embeddings")
        tokenized_all = tokenize_and_pad_batch(
            all_counts,
            gene_ids,
            max_len=config.max_seq_len,
            vocab=vocab,
            pad_token=config.pad_token,
            pad_value=config.pad_value,
            append_cls=True,  # append <cls> token at the beginning
            include_zero_gene=config.include_zero_gene,
        )
        all_gene_ids, all_values = tokenized_all["genes"], tokenized_all["values"]
        src_key_padding_mask = all_gene_ids.eq(vocab[config.pad_token])
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=config.amp):
            cell_embeddings = model.encode_batch(
                all_gene_ids,
                all_values.float(),
                src_key_padding_mask=src_key_padding_mask,
                batch_size=config.batch_size,
                batch_labels=torch.from_numpy(batch_ids).long()
                if config.DSBN or config.DAR or config.use_batch_labels
                else None,
                time_step=0,
                return_np=True,
            )
        cell_embeddings = cell_embeddings / np.linalg.norm(
            cell_embeddings, axis=1, keepdims=True
        )

        adata_t.obsm["X_omix"] = cell_embeddings

        results = {}
        try:
            results = eval_scib_metrics(adata_t)
        except Exception as e:
            traceback.print_exc()
            logger.error(e)

        sc.pp.neighbors(adata_t, use_rep="X_omix")
        sc.tl.umap(adata_t, min_dist=0.3)
        fig = sc.pl.umap(
            adata_t,
            color=["str_batch"],
            title=[f"batch, avg_bio = {results.get('avg_bio', 0.0):.4f}"],
            frameon=False,
            return_fig=True,
            show=False,
        )

        results["batch_umap"] = fig

        sc.pp.neighbors(adata_t, use_rep="X_omix")
        sc.tl.umap(adata_t, min_dist=0.3)
        fig = sc.pl.umap(
            adata_t,
            color=["celltype"],
            title=[
                f"celltype, avg_bio = {results.get('avg_bio', 0.0):.4f}",
            ],
            frameon=False,
            return_fig=True,
            show=False,
        )

        results["celltype_umap"] = fig

    if len(include_types) == 1:
        return results
        return results
