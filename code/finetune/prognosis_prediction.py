# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).

import json
import logging
import os
import sys
import warnings
from itertools import combinations
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from lifelines.utils import concordance_index
from scipy.sparse import issparse
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if not hasattr(transformers.utils, "LossKwargs"):
    class LossKwargs: pass
    transformers.utils.LossKwargs = LossKwargs

# Add path
sys.path.append("../")
from omix.model.omni_fusion import \
    OmniFusionBlock
from omix.model.model_multi import PerformerModel
from omix.preprocess_bulk import Preprocessor as Preprocessor_RNA
from omix.preprocess_rppa import Preprocessor as Preprocessor_Protein
from omix.tokenizer import GeneVocab, tokenize_and_pad_batch

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ====================================================================================
# 1. Configuration
# ====================================================================================
# Use three omics modalities only
OPTION = 'RPM' 
MODALITIES_ORDER = ['RNA', 'Protein', 'METHYL']
MODALITY_CHARS = {'RNA': 'R', 'Protein': 'P', 'METHYL': 'M'}

# Survival Specific Configs
DISEASE_NAME_LIST = ['OV']  # e.g., ['BRCA'], ['LGG'], ['OV']
DATA_ROOT_DIR = "../../data/GDAC"
RENAME_MAP_PATH = '../../data/gene_name_mapping/protein_name_mapping.json'
LOAD_MODEL_PATH = "../pretrain/save/omix_o_pretrain"

model_epoch = "model_e8.pt"

# Hyperparameters
freeze_omics = True
freeze_fusion = True
use_hvg = False

print('using modality:', OPTION)
print('freeze_omics:', freeze_omics)
print('freeze_fusion:', freeze_fusion)
print('use_hvg:', use_hvg)

gpu_index = 0
DEVICE = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.set_device(DEVICE)

EXTRACT_BATCH_SIZE = 1
MLP_LRS = (1e-4, 1e-3)
WEIGHT_DECAY = 1e-4
EPOCHS = 50
N_SPLITS = 5
N_INNER_SPLITS = 3
RANDOM_STATE = 42
DROPOUT = 0.2
MAX_SEQ_LEN_PROTEIN = 17007 + 1
MAX_SEQ_LEN_RNA = 19205 + 1
MAX_SEQ_LEN_METHYL = 12920 + 1
PAD_TOKEN = "<pad>"
PAD_VALUE = 51
target_dir = f"survival_file_dir_novel/survival_frozen_breslow_mlp-{DISEASE_NAME_LIST[0]}-hvg{use_hvg}-DROPOUT{DROPOUT}"

print(f'freeze_omics: {freeze_omics}, freeze_fusion: {freeze_fusion}, use_hvg: {use_hvg}')
print(f'DROPOUT: {DROPOUT}, MLP_LRS: {MLP_LRS}, MAX_EPOCHS: {EPOCHS}')
print(f"Running Survival Prediction for {DISEASE_NAME_LIST} with OPTION: {OPTION}")

# ====================================================================================
# 2. Helper Functions (Shared with Drug Response Pipeline)
# ====================================================================================

def get_modality_combinations(modality_str):
    chars = list(modality_str)
    all_combs = []
    for r in range(1, len(chars) + 1):
        all_combs.extend(combinations(chars, r))
    sorted_combs = [''.join(sorted(comb)) for comb in all_combs]
    full_modality_str = ''.join(sorted(chars))
    # Move the full-modality combination to index 0
    if full_modality_str in sorted_combs:
        sorted_combs.remove(full_modality_str)
        sorted_combs.insert(0, full_modality_str)
    return {comb: i for i, comb in enumerate(sorted_combs)}, sorted_combs

# Build modality combination mapping
ALL_CHARS = "".join(sorted([MODALITY_CHARS[m] for m in MODALITIES_ORDER]))
COMBINATION_MAP, COMBINATION_LIST = get_modality_combinations(ALL_CHARS)
NUM_COMBINATIONS = len(COMBINATION_MAP)
print(COMBINATION_MAP)
print(f"Total Modality Combinations: {NUM_COMBINATIONS}")

def tokenize_omics(df, vocab, max_len, omics_type):
    """
    Convert an omics DataFrame to tokenized tensors.
    """
    adata = anndata.AnnData(df)
    adata.var['gene_name'] = adata.var.index

    if omics_type == 'METHYL':
        # RNA & Methylation logic
        pp = Preprocessor_RNA(use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
                            normalize_total=False, log1p=False, binning=51, result_binned_key="X_binned")
    elif omics_type == 'Protein':
        # Protein specific logic
        pp = Preprocessor_Protein(use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
                                normalize_total=False, log1p=False, binning=51, result_binned_key="X_binned")
    elif omics_type == 'RNA':
        # RNA & Methylation logic
        pp = Preprocessor_RNA(use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
                            normalize_total=False, log1p=True, binning=51, result_binned_key="X_binned")
    else:
        print('error')
        exit()
    pp(adata)
    
    # Check sparsity
    if issparse(adata.layers["X_binned"]):
        data_binned = adata.layers["X_binned"].toarray()
    else:
        data_binned = adata.layers["X_binned"]

    gene_ids = np.array(vocab(adata.var_names.tolist()), dtype=int)
    tokenized = tokenize_and_pad_batch(
        data_binned, gene_ids, max_len=max_len, 
        vocab=vocab, pad_token=PAD_TOKEN, pad_value=PAD_VALUE, append_cls=True, include_zero_gene=False
    )
    return tokenized, adata

def create_flexmoe_input_for_cv(all_sample_ids, metadata_df, modalities_data, modalities_order, modalities_to_keep, tokenizer=None, max_len_text=1024):
    """
    Align modalities and build dataset inputs for cross-validation.
    Adapted for survival metadata containing time and event columns.
    """
    print("Aligning all modalities and creating dataset inputs...")

    all_sample_ids_lower = [str(sid).lower() for sid in all_sample_ids]
    id_to_idx = {sid: i for i, sid in enumerate(all_sample_ids_lower)}
    n_patients_initial = len(all_sample_ids)

    omics_data_dict = {}
    modality_to_order_idx = {name: i for i, name in enumerate(modalities_order)}
    observed_idx_arr = np.zeros((n_patients_initial, len(modalities_order)), dtype=bool)
    
    # 1. Populate modality arrays
    for mod_name, mod_data in modalities_data.items():
        if mod_name not in modalities_order: continue
        
        mod_order_idx = modality_to_order_idx[mod_name]
        data_type = mod_data.get('type', 'omics')
        print(f"  - Processing '{mod_name}'...")

        # For omics modalities, sample IDs are stored in adata.obs.index
        ptids_in_modality = [str(pid).lower() for pid in mod_data['adata'].obs.index.tolist()]
        source_lookup = {str(pid).lower(): i for i, pid in enumerate(mod_data['adata'].obs.index)}

        global_indices = [id_to_idx[ptid] for ptid in ptids_in_modality if ptid in id_to_idx]
        if not global_indices: continue
        
        observed_idx_arr[global_indices, mod_order_idx] = True
        valid_ptids_lower = [all_sample_ids_lower[i] for i in global_indices]
        source_indices = [source_lookup[pid] for pid in valid_ptids_lower]

        if data_type == 'omics':
            tokenized_data = mod_data['tokenized']
            vocab = mod_data['vocab']
            
            genes_full = np.full((n_patients_initial, tokenized_data['genes'].shape[1]), vocab[PAD_TOKEN], dtype=np.int64)
            values_full = np.full((n_patients_initial, tokenized_data['values'].shape[1]), PAD_VALUE, dtype=np.float32)
            
            genes_full[global_indices] = tokenized_data['genes'][source_indices]
            values_full[global_indices] = tokenized_data['values'][source_indices]
            
            omics_data_dict[f'{mod_name}_genes'] = genes_full
            omics_data_dict[f'{mod_name}_values'] = values_full

    # 2. Sample filtering
    keep_indices = [i for i, m in enumerate(modalities_order) if m in modalities_to_keep]
    valid_observed_counts = observed_idx_arr[:, keep_indices].sum(axis=1)
    valid_sample_indices = np.where(valid_observed_counts > 0)[0]
    
    if len(valid_sample_indices) < n_patients_initial:
        print(f"    [FILTERING] Dropping {n_patients_initial - len(valid_sample_indices)} samples.")
        for key in list(omics_data_dict.keys()):
            omics_data_dict[key] = omics_data_dict[key][valid_sample_indices]
        observed_idx_arr = observed_idx_arr[valid_sample_indices]
        final_sample_ids = [all_sample_ids[i] for i in valid_sample_indices]
    else:
        final_sample_ids = all_sample_ids
        
    n_patients = len(final_sample_ids)

    # 3. Generate modality combination indices
    mod_name_to_char = {name: MODALITY_CHARS[name] for name in modalities_data.keys()}
    modality_comb_arr = np.zeros(n_patients, dtype=np.int64)
    
    for i in range(n_patients):
        valid_chars = []
        for m_idx in keep_indices:
            if observed_idx_arr[i, m_idx]:
                mod_name = modalities_order[m_idx]
                valid_chars.append(mod_name_to_char[mod_name])
        comb_str = "".join(sorted(valid_chars))
        modality_comb_arr[i] = COMBINATION_MAP.get(comb_str, 0)

    # 4. Align labels (Survival Specific: Time & Event)
    # metadata_df should contain 'OS' (Event) and 'OS.time' (Time)
    final_sample_ids_lower = [sid.lower() for sid in final_sample_ids]
    
    # Align survival events and times to final_sample_ids
    metadata_df.index = metadata_df.index.str.lower()
    aligned_events = metadata_df.loc[final_sample_ids_lower, 'OS'].values.astype(np.float32)
    aligned_times = metadata_df.loc[final_sample_ids_lower, 'OS.time'].values.astype(np.float32)

    metadata_dict = {
        'observed_idx': observed_idx_arr,
        'modality_comb': modality_comb_arr,
        'events': aligned_events,
        'times': aligned_times
    }
    return omics_data_dict, metadata_dict, final_sample_ids

# ====================================================================================
# 3. Adapted Dataset
# ====================================================================================

class OmniFusionBlockDataset(Dataset):
    """
    Dataset adapted for survival prediction.
    Returns a dict containing omics inputs, observed mask, comb_idx, time, and event.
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
# 4. CV Splitting Logic (Survival Adapted)
# ====================================================================================

def get_stratified_kfold_splits(metadata_df, n_splits, random_state):
    """
    Create stratified K-fold splits based on survival event status ('OS').
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    sample_ids = metadata_df.index
    # Stratify by survival event status
    stratify_labels = metadata_df['OS'].values 
    
    splits = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(sample_ids, stratify_labels)):
        splits.append({
            'fold': fold, 
            'train_ids': sample_ids[train_idx].tolist(), 
            'test_ids': sample_ids[test_idx].tolist()
        })
    return splits

def create_cv_splits_after_preprocessing(metadata_df, n_splits=5, random_state=42, filter_val_for_common=True):
    """
    Create or load cross-validation split files.
    """
    CV_SPLIT_FILE = Path(DATA_ROOT_DIR) / f"cv_splits_survival_{DISEASE_NAME_LIST[0]}_{n_splits}fold.csv"
    
    if CV_SPLIT_FILE.exists():
        print(f"Loading existing CV splits from {CV_SPLIT_FILE}")
        split_df = pd.read_csv(CV_SPLIT_FILE)
        cv_splits = []
        for fold in range(n_splits):
            train_ids = split_df[(split_df['fold'] == fold) & (split_df['split_type'] == 'train')]['sample_id'].tolist()
            test_ids = split_df[(split_df['fold'] == fold) & (split_df['split_type'] == 'test')]['sample_id'].tolist()
            cv_splits.append({'fold': fold, 'train_ids': train_ids, 'test_ids': test_ids})
    else:
        print(f"Creating new CV splits and saving to {CV_SPLIT_FILE}")
        cv_splits = get_stratified_kfold_splits(metadata_df, n_splits, random_state)
        
        records = []
        for fold_info in cv_splits:
            fold = fold_info['fold']
            for sample_id in fold_info['train_ids']:
                modalities = metadata_df.loc[sample_id, 'modalities'] if sample_id in metadata_df.index else ''
                sample_type = metadata_df.loc[sample_id, 'type'] if sample_id in metadata_df.index else ''
                records.append({
                    'fold': fold, 
                    'split_type': 'train', 
                    'sample_id': sample_id,
                    'modalities': modalities,
                    'type': sample_type
                })
            for sample_id in fold_info['test_ids']:
                modalities = metadata_df.loc[sample_id, 'modalities'] if sample_id in metadata_df.index else ''
                sample_type = metadata_df.loc[sample_id, 'type'] if sample_id in metadata_df.index else ''
                records.append({
                    'fold': fold, 
                    'split_type': 'test', 
                    'sample_id': sample_id,
                    'modalities': modalities,
                    'type': sample_type
                })
        pd.DataFrame(records).to_csv(CV_SPLIT_FILE, index=False)
    
    if filter_val_for_common:
        print("Filtering validation/test sets to keep only full modality samples.")
        
        # 1. Collect all sample IDs with 'full' modalities
        full_modality_sample_ids = set(metadata_df[metadata_df['type'] == 'full'].index)
        
        # 2. Filter test_ids in each fold
        filtered_cv_splits = []
        for fold_info in cv_splits:
            original_test_ids = set(fold_info['test_ids'])
            
            # Intersect original test_ids with full_modality_sample_ids
            filtered_test_ids = list(original_test_ids.intersection(full_modality_sample_ids))
            
            print(f"  Fold {fold_info['fold']}: Validation set size changed from {len(original_test_ids)} to {len(filtered_test_ids)}")

            # Build a new fold dict preserving original train_ids and filtered test_ids
            filtered_fold_info = {
                'fold': fold_info['fold'],
                'train_ids': fold_info['train_ids'], # Keep training set unchanged (includes partial samples)
                'test_ids': filtered_test_ids
            }
            filtered_cv_splits.append(filtered_fold_info)
        
        # 3. Return filtered splits
        return filtered_cv_splits
    else:
        # Return original splits without filtering
        print("Using original validation/test sets with both full and partial samples.")
        return cv_splits

# ====================================================================================
# 5. Data Loading (Adapted from Survival Code to match Drug Response Dict)
# ====================================================================================

def load_data_survival_union(data_dir, disease_list, vocab_dict, rename_map):
    """
    Load survival cohorts and format modality dictionaries to match the unified pipeline.
    """

    print("Loading raw data from GDAC...")
    all_rna_dfs, all_rppa_dfs, all_methyl_dfs = [], [], []
    sample_metadata_rows = []

    for disease in disease_list:
        disease_path = os.path.join(data_dir, disease)
        try:
            labels_df = pd.read_csv(os.path.join(disease_path, 'labels.csv'), sep='\t', index_col=0)
            mrna = pd.read_csv(os.path.join(disease_path, 'mRNA_TPM.csv'), index_col=0)
            methyl = pd.read_csv(os.path.join(disease_path, 'methylation.csv'), index_col=0)
            protein = pd.read_csv(os.path.join(disease_path, 'RPPA.csv'), index_col=0)
        except Exception as e:
            print(f"Skipping {disease}: {e}")
            continue

        # Standardize 12-character TCGA participant barcodes (one record per patient)
        def clean_idx(df):
            if df.empty: return df
            df.index = df.index.astype(str).str.replace("_", "-", regex=False).str.slice(0, 12).str.lower()
            return df[~df.index.duplicated(keep='first')]

        labels_df = clean_idx(labels_df)
        mrna = clean_idx(mrna)
        methyl = clean_idx(methyl)
        protein = clean_idx(protein)

        # Filter valid survival labels
        labels_df = labels_df[(labels_df['Time'] > 0) & (labels_df.index.isin(
            set(mrna.index) | set(methyl.index) | set(protein.index)
        ))]

        if not protein.empty:
            protein.columns = [x.lower() for x in protein.columns]
            protein = protein.rename(columns=rename_map)
            protein = protein.loc[:, ~protein.columns.duplicated()]

        all_rna_dfs.append(mrna)
        all_rppa_dfs.append(protein)
        all_methyl_dfs.append(methyl)

        # Build Metadata
        for sid in labels_df.index:
            mods = []
            if sid in mrna.index: mods.append('RNA')
            if sid in protein.index: mods.append('Protein')
            if sid in methyl.index: mods.append('METHYL')
            
            sample_metadata_rows.append({
                'sample_id': sid,
                'OS': labels_df.loc[sid, 'Event'],
                'OS.time': labels_df.loc[sid, 'Time'],
                'modalities': ",".join(mods),
                'type': 'full' if len(mods) == 3 else 'partial'
            })

    # Combine DataFrames
    def combine_dfs(dfs):
        if not dfs: return pd.DataFrame()
        return pd.concat(dfs).groupby(level=0).first()

    df_rna = combine_dfs(all_rna_dfs)
    df_prot = combine_dfs(all_rppa_dfs)
    df_meth = combine_dfs(all_methyl_dfs)
    
    metadata_df = pd.DataFrame(sample_metadata_rows).set_index('sample_id')
    metadata_df = metadata_df[~metadata_df.index.duplicated(keep='first')]

    # Prepare Dictionary for tokenize_omics
    modalities_data = {}
    
    # RNA
    if not df_rna.empty:
        tok_rna, adata_rna = tokenize_omics(df_rna, vocab_dict['RNA'], MAX_SEQ_LEN_RNA, 'RNA')
        modalities_data['RNA'] = {'type': 'omics', 'adata': adata_rna, 'tokenized': tok_rna, 'vocab': vocab_dict['RNA'], 'char': 'R'}
    
    # Protein
    if not df_prot.empty:
        tok_prot, adata_prot = tokenize_omics(df_prot, vocab_dict['Protein'], MAX_SEQ_LEN_PROTEIN, 'Protein')
        modalities_data['Protein'] = {'type': 'omics', 'adata': adata_prot, 'tokenized': tok_prot, 'vocab': vocab_dict['Protein'], 'char': 'P'}

    # Methyl
    if not df_meth.empty:
        tok_meth, adata_meth = tokenize_omics(df_meth, vocab_dict['METHYL'], MAX_SEQ_LEN_METHYL, 'METHYL')
        modalities_data['METHYL'] = {'type': 'omics', 'adata': adata_meth, 'tokenized': tok_meth, 'vocab': vocab_dict['METHYL'], 'char': 'M'}

    return modalities_data, metadata_df, metadata_df.index.tolist()

# ====================================================================================
# 6. Model Definition (SurvivalPredictor)
# ====================================================================================

class SurvivalPredictor(nn.Module):
    """
    Refactored from DrugResponsePredictor.
    Key differences: outputs a single scalar (log hazard) and omits the text encoder.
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

        # Survival Head: Output 1 scalar (log hazard ratio)
        head_in_dim = embed_dim * len(MODALITIES_ORDER)
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1) 
        )

    def load_missing_embeds(self, checkpoint, device):
        if 'missing_embeds' not in checkpoint: 
            print('missing embeds not in checkpoint')
            return
        pretrained_missing = checkpoint['missing_embeds']
        for mod_name, param in self.missing_embeds_dict.items():
            if mod_name in pretrained_missing:
                full_tensor = pretrained_missing[mod_name].to(device)
                mod_idx = self.vocab_mod_map.get(mod_name)
                sliced_tensor = full_tensor[:, mod_idx, :, :]
                if sliced_tensor.dim() == 2: sliced_tensor = sliced_tensor.unsqueeze(1)
                if sliced_tensor.shape == param.shape:
                    param.data.copy_(sliced_tensor)
        print('loading missing_embeds finished')

    def run_encoder(self, mod_name, batch_data, device):
        genes, vals, mask = batch_data
        genes, vals, mask = genes.to(device), vals.to(device), mask.to(device)
        enc_out, _ = self.encoder_dict[mod_name](
            src=genes, values=vals, src_key_padding_mask=mask, return_seq_embedding=True
        )
        return enc_out[:, 0:1, :] # CLS token

    def run_adapter_safe(self, mod_name, feat):
        if hasattr(self.fusion_model, "module"):
            return self.fusion_model.module.run_adapter(mod_name, feat)
        return self.fusion_model.run_adapter(mod_name, feat)

    def extract_fused_embedding(self, batch_dict):
        """Extract frozen Stage II O-MIX_O fused representations (B, 3 * embed_dim)."""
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

            if len(present_indices) > 0:
                sub_data_cpu = batch_dict[mod]
                sub_data_gpu = [t.to(device) for t in sub_data_cpu]
                sub_inputs = (sub_data_gpu[0][present_indices], sub_data_gpu[1][present_indices], sub_data_gpu[2][present_indices])
                feat_tensor[present_indices] = self.run_encoder(mod, sub_inputs, device)

            if len(missing_indices) > 0:
                missing_combs = comb_idx[missing_indices]
                feat_tensor[missing_indices] = self.missing_embeds_dict[mod][missing_combs]

            feat_tensor = self.run_adapter_safe(mod, feat_tensor)
            embeddings_list.append(feat_tensor)
            mod_id = self.vocab_mod_map[mod]
            mod_types_list.append(torch.full((batch_size, 1), mod_id, dtype=torch.long, device=device))

        mod_types = torch.cat(mod_types_list, dim=1)
        final_repr = self.fusion_model(
            *embeddings_list, expert_indices=comb_idx, mod_types=mod_types, return_cell_embedding=True, training=False
        )
        self.fusion_model.gate_loss()
        return final_repr.reshape(batch_size, -1)

    def forward(self, batch_dict):
        final_repr = self.extract_fused_embedding(batch_dict)
        risk_score = self.head(final_repr).squeeze(-1)
        return risk_score


class BreslowCoxObjective:
    """Breslow negative Cox partial log-likelihood and gradient."""

    def __init__(self, times: np.ndarray, events: np.ndarray):
        self.n_events = float(np.sum(events))
        if self.n_events <= 0:
            raise ValueError("Training fold contains zero observed survival events.")
        self.order = np.argsort(times, kind="stable")
        _, self.first, self.groups = np.unique(times[self.order], return_index=True, return_inverse=True)
        self.events = events[self.order].astype(np.float64)
        self.counts = np.bincount(self.groups, weights=self.events)
        self.log_events = np.full(len(self.counts), -np.inf, dtype=np.float64)
        nz = self.counts > 0
        self.log_events[nz] = np.log(self.counts[nz])

    def __call__(self, risk: np.ndarray):
        r = risk[self.order].astype(np.float64)
        log_risk_sum = np.logaddexp.accumulate(r[::-1])[::-1][self.first]
        log_hazard = np.logaddexp.accumulate(self.log_events - log_risk_sum)
        grad = np.zeros_like(risk, dtype=np.float64)
        grad[self.order] = np.exp(r + log_hazard[self.groups]) - self.events
        loss = float(self.counts @ log_risk_sum - self.events @ r)
        return loss / self.n_events, grad / self.n_events


# ====================================================================================
# 7. Feature Extraction & Cox MLP Training
# ====================================================================================

@torch.inference_mode()
def extract_all_frozen_embeddings(model, dataset, batch_size=1):
    """Extract fused embeddings from the frozen O-MIX_O backbone."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    chunks = []
    for batch in tqdm(loader, desc="Extracting frozen O-MIX_O embeddings"):
        emb = model.extract_fused_embedding(batch)
        chunks.append(emb.float().cpu().numpy())
    feats = np.concatenate(chunks, axis=0).astype(np.float32)
    assert np.isfinite(feats).all(), "Non-finite values in frozen Stage II representations!"
    return feats


def fit_fold_standardizer(X_train: np.ndarray):
    """Fit feature standardization on the training split."""
    mu = X_train.mean(axis=0, dtype=np.float64)
    sd = X_train.std(axis=0, dtype=np.float64)
    cols = np.flatnonzero(sd > 1e-7)
    mean_c = mu[cols].astype(np.float32)
    scale_c = np.maximum(sd[cols], np.quantile(sd[cols], 0.1) * 0.1).astype(np.float32)
    return cols, mean_c, scale_c


def apply_standardizer(X: np.ndarray, cols: np.ndarray, mean_c: np.ndarray, scale_c: np.ndarray) -> np.ndarray:
    return ((X[:, cols] - mean_c) / scale_c).astype(np.float32)


def build_cox_mlp(in_dim: int, hidden_dim: int = 256, dropout: float = DROPOUT) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def fit_breslow_mlp(X_train, times_train, events_train, X_eval, lr, max_epochs, seed, eval_curve=False):
    """Train the survival MLP head with Breslow Cox optimization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cols, mean_c, scale_c = fit_fold_standardizer(X_train)
    x_tr = torch.from_numpy(apply_standardizer(X_train, cols, mean_c, scale_c))
    x_ev = torch.from_numpy(apply_standardizer(X_eval, cols, mean_c, scale_c))

    objective = BreslowCoxObjective(times_train, events_train)
    net = build_cox_mlp(in_dim=len(cols), hidden_dim=256, dropout=DROPOUT)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    eval_risks_per_epoch = []
    for _ in range(max_epochs):
        net.train()
        risk_tr = net(x_tr).flatten()
        loss_val, grad_np = objective(risk_tr.detach().double().numpy())
        assert np.isfinite(loss_val), "Non-finite Breslow Cox loss!"
        optimizer.zero_grad()
        risk_tr.backward(torch.from_numpy(grad_np).to(risk_tr))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if eval_curve:
            net.eval()
            with torch.no_grad():
                eval_risks_per_epoch.append(net(x_ev).flatten().numpy())

    net.eval()
    with torch.no_grad():
        final_eval_risks = net(x_ev).flatten().numpy()

    state = {
        "head_state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "input_cols": cols,
        "input_mean": mean_c,
        "input_scale": scale_c,
    }
    return final_eval_risks, eval_risks_per_epoch, state


# ====================================================================================
# 8. Main
# ====================================================================================

def build_frozen_backbone(model_configs, vocab_dict, vocab_mod, checkpoint):
    """Load the frozen Stage II O-MIX_O backbone."""
    encoder_dict = {}
    for mod in MODALITIES_ORDER:
        encoder_dict[mod] = PerformerModel(
            ntoken=len(vocab_dict[mod]),
            d_model=model_configs["layer_size"], nhead=model_configs["nhead"],
            d_hid=model_configs["layer_size"], nlayers=model_configs["nlayers"],
            vocab=vocab_dict[mod], pad_token=model_configs["pad_token"], pad_value=model_configs["pad_value"],
            n_input_bins=model_configs["n_bins"] + 2, cell_emb_style="cls", input_emb_style="category",
            dropout=DROPOUT, feature_redraw_interval=None, auto_check_redraw=False
        ).to(DEVICE)

    fusion_model = OmniFusionBlock(
        model_configs["num_modalities"], 0, 3,
        model_configs["layer_size"], model_configs["num_layers_fus"],
        model_configs["num_experts"], model_configs["num_routers"],
        model_configs["top_k"], model_configs["nhead"],
        DROPOUT, vocab_mod=vocab_mod, device=DEVICE
    ).to(DEVICE)

    for mod in MODALITIES_ORDER:
        encoder_dict[mod].load_state_dict(checkpoint['encoder_dict'][mod], strict=True)
    fusion_model.load_state_dict(checkpoint['fusion_model'], strict=True)

    model = SurvivalPredictor(
        encoder_dict, fusion_model, model_configs["layer_size"], vocab_mod, DROPOUT, NUM_COMBINATIONS
    ).to(DEVICE)
    model.load_missing_embeds(checkpoint, DEVICE)
    model.requires_grad_(False)
    model.eval()
    return model


def main():
    output_dir = Path(target_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # 1. Config & Vocab
    model_dir = Path(LOAD_MODEL_PATH)
    with open(model_dir / "args.json", "r") as f:
        model_configs = json.load(f)
    
    vocab_mod = model_configs.get("modality_dict", {'RNA': 0, 'Protein': 1, 'METHYL': 2, PAD_TOKEN: 4})
    if PAD_TOKEN not in vocab_mod:
        vocab_mod[PAD_TOKEN] = len(vocab_mod)
    special_tokens = [PAD_TOKEN, "<cls>", "<eoc>"]
    vocab_dict = {
        'RNA': GeneVocab.from_file(model_dir / "vocab_rna.json"),
        'Protein': GeneVocab.from_file(model_dir / "vocab_protein.json"),
        'METHYL': GeneVocab.from_file(model_dir / "vocab_methyl.json")
    }

    for v in vocab_dict.values():
        for s in special_tokens:
            if s not in v: v.append_token(s)

    with open(RENAME_MAP_PATH, 'r') as f:
        rename_map = json.load(f)

    # 2. Load Data
    raw_mod_data, metadata_df, sample_ids_union = load_data_survival_union(
        DATA_ROOT_DIR, DISEASE_NAME_LIST, vocab_dict, rename_map
    )

    # 3. Create Inputs
    omics_data, metadata_clean, final_sample_ids = create_flexmoe_input_for_cv(
        sample_ids_union, metadata_df, raw_mod_data, MODALITIES_ORDER, MODALITIES_ORDER
    )
    metadata_df = metadata_df.loc[final_sample_ids]

    # 4. Dataset & Feature Extraction
    full_dataset = OmniFusionBlockDataset(omics_data, metadata_clean, vocab_dict)
    checkpoint = torch.load(model_dir / model_epoch, map_location='cpu')
    backbone = build_frozen_backbone(model_configs, vocab_dict, vocab_mod, checkpoint)
    fused_features = extract_all_frozen_embeddings(backbone, full_dataset, batch_size=EXTRACT_BATCH_SIZE)
    all_times = np.asarray(full_dataset.times, dtype=np.float64).ravel()
    all_events = np.asarray(full_dataset.events, dtype=np.float64).ravel()
    del backbone
    torch.cuda.empty_cache()

    # 5. Outer 5-fold patient-level splitting (stratified by OS event status)
    id_to_dataset_idx = {sid.lower(): i for i, sid in enumerate(final_sample_ids)}
    cv_splits = create_cv_splits_after_preprocessing(metadata_df, N_SPLITS, random_state=RANDOM_STATE)
    
    # 6. Cross-Validation
    results = []
    selected_configs = []
    all_folds_predictions = []
    
    for fold_info in cv_splits:
        fold = fold_info['fold']
        fold_dir = output_dir / f"fold_{fold + 1}"
        fold_dir.mkdir(exist_ok=True)
        print(f"\n{'='*20} Outer Fold {fold+1}/{N_SPLITS} (Frozen Stage II + Full-Fold Breslow Cox MLP) {'='*20}")
        
        outer_train_ids = [str(sid).lower() for sid in fold_info['train_ids'] if str(sid).lower() in id_to_dataset_idx]
        outer_test_ids = [str(sid).lower() for sid in fold_info['test_ids'] if str(sid).lower() in id_to_dataset_idx]
        assert set(outer_train_ids).isdisjoint(set(outer_test_ids)), "Patient leakage between outer train and outer test!"

        outer_train_idx = np.array([id_to_dataset_idx[sid] for sid in outer_train_ids], dtype=int)
        outer_test_idx = np.array([id_to_dataset_idx[sid] for sid in outer_test_ids], dtype=int)

        np.save(fold_dir / "train_idx.npy", outer_train_idx)
        np.save(fold_dir / "test_idx.npy", outer_test_idx)
        pd.Series(outer_train_ids).to_csv(fold_dir / "train_ids.csv", index=False)
        pd.Series(outer_test_ids).to_csv(fold_dir / "test_ids.csv", index=False)

        # --- Inner CV to select (lr, epoch) ---
        outer_train_events = all_events[outer_train_idx].astype(int)
        inner_skf = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold)
        inner_scores = {lr: np.full((N_INNER_SPLITS, EPOCHS), np.nan, dtype=np.float64) for lr in MLP_LRS}

        for inner_fold, (in_tr_pos, in_va_pos) in enumerate(inner_skf.split(outer_train_idx, outer_train_events)):
            in_tr = outer_train_idx[in_tr_pos]
            in_va = outer_train_idx[in_va_pos]
            assert set(in_tr).isdisjoint(set(in_va)) and set(in_va).isdisjoint(set(outer_test_idx))

            for lr in MLP_LRS:
                seed = RANDOM_STATE + 100 * (fold + 1) + (inner_fold + 1)
                _, va_risks_curve, _ = fit_breslow_mlp(
                    fused_features[in_tr], all_times[in_tr], all_events[in_tr],
                    fused_features[in_va], lr=lr, max_epochs=EPOCHS, seed=seed, eval_curve=True
                )
                for ep_idx, r_va in enumerate(va_risks_curve):
                    inner_scores[lr][inner_fold, ep_idx] = concordance_index(all_times[in_va], -r_va, all_events[in_va])

        best_lr, best_epoch, best_inner_c = None, None, -1.0
        for lr in MLP_LRS:
            mean_curve = np.nanmean(inner_scores[lr], axis=0)
            ep_idx = int(np.nanargmax(mean_curve))
            if float(mean_curve[ep_idx]) > best_inner_c:
                best_inner_c = float(mean_curve[ep_idx])
                best_lr = lr
                best_epoch = ep_idx + 1

        selected_configs.append({"fold": fold + 1, "lr": best_lr, "epoch": best_epoch, "mean_inner_c_index": best_inner_c})
        print(f"  Inner-CV selected: lr={best_lr:g}, epoch={best_epoch} (mean inner-val C-index = {best_inner_c:.4f})")

        # --- Refit on outer_train and evaluate on outer_test ---
        refit_seed = RANDOM_STATE + 100 * (fold + 1) + 99
        test_risks, _, head_state = fit_breslow_mlp(
            fused_features[outer_train_idx], all_times[outer_train_idx], all_events[outer_train_idx],
            fused_features[outer_test_idx], lr=best_lr, max_epochs=best_epoch, seed=refit_seed, eval_curve=False
        )
        test_times = all_times[outer_test_idx]
        test_events = all_events[outer_test_idx]
        test_c_index = float(concordance_index(test_times, -test_risks, test_events))

        save_path = fold_dir / "best_model.pt"
        torch.save({
            **head_state,
            'selected_lr': best_lr,
            'selected_epoch': best_epoch,
            'test_c_index': test_c_index
        }, save_path)
        print(f"--- Outer Fold {fold + 1} Finished (lr={best_lr:g}, epoch={best_epoch}). Held-Out Test C-index: {test_c_index:.4f} ---")
        results.append(test_c_index)

        fold_df = pd.DataFrame({
            'Fold': [fold] * len(test_times),
            'Time': test_times.copy(),
            'Event': test_events.copy(),
            'Risk_Score': test_risks.copy()
        })
        all_folds_predictions.append(fold_df)

    # --- Final summary ---
    print(f"\n{'=' * 25} FINAL NESTED CROSS-VALIDATION SUMMARY {'=' * 25}")
    mean_c_index = float(np.mean(results))
    std_c_index = float(np.std(results, ddof=1))

    print(f"Held-out outer test C-index over {N_SPLITS} folds: {results}")
    print(f"Selected (lr, epoch) per fold: {selected_configs}")
    print(f"Average Held-Out Test C-index: {mean_c_index:.4f} ± {std_c_index:.4f}")

    save_results = {
        "disease": DISEASE_NAME_LIST[0],
        "protocol": "Frozen Stage II O-MIX_O (1536-d fused embedding) + full-training-fold Breslow Cox MLP head",
        "n_outer_splits": N_SPLITS,
        "n_inner_splits": N_INNER_SPLITS,
        "mean_test_c_index": mean_c_index,
        "std_test_c_index": std_c_index,
        "individual_fold_c_indices": results,
        "selected_configs_per_fold": selected_configs,
        "candidate_lrs": list(MLP_LRS),
        "max_epochs": EPOCHS,
    }
    with open(output_dir / "final_results.json", 'w') as f:
        json.dump(save_results, f, indent=4)

    if all_folds_predictions:
        final_df = pd.concat(all_folds_predictions, ignore_index=True)
        model_suffix = os.path.basename(os.path.normpath(LOAD_MODEL_PATH))
        save_path = output_dir / f"predictions_for_plots_{DISEASE_NAME_LIST[0]}_{model_suffix}_hvg{use_hvg}.csv"
        final_df.to_csv(save_path, index=False)
        print(f"Detailed predictions saved to: {save_path}")
        print("Columns: Fold, Time, Event, Risk_Score")

    print(f"\nTraining finished. All results saved to {output_dir}")
        

if __name__ == '__main__':
    main()
