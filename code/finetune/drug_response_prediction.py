# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# CCLE drug-response prediction fine-tuning.

import copy
import json
import logging
import os
import random
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import transformers
from peft import LoraConfig, get_peft_model
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

if not hasattr(transformers.utils, "LossKwargs"):
    class LossKwargs: pass
    transformers.utils.LossKwargs = LossKwargs

# Add path to import local modules
sys.path.append("../")
from omix.model.omni_fusion import (
    OmniFusionBlock, TrainableTextEncoder)
from omix.model.model_multi import PerformerModel
from omix.preprocess_bulk import Preprocessor as Preprocessor_RNA
from omix.preprocess_rppa import Preprocessor as Preprocessor_Protein
from omix.tokenizer import GeneVocab, tokenize_and_pad_batch

# Suppress warnings
warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ====================================================================================
# 1. Configuration
# ====================================================================================
OPTION = 'RPMT' # Must include all required modalities
MODALITIES_ORDER = ['RNA', 'Protein', 'METHYL', 'TEXT']
MODALITY_CHARS = {'RNA': 'R', 'Protein': 'P', 'METHYL': 'M', 'TEXT': 'T'}

MODALITIES_TO_KEEP = ['RNA', 'Protein', 'METHYL', 'TEXT']

freeze_text = True
freeze_omics = True
freeze_fusion = True
use_gate_loss = False
# Drug Name: e.g., 'LAPATINIB', 'ERLOTINIB', 'PACLITAXEL', 'NILOTINIB', 'SORAFENIB', 'IRINOTECAN', 'TOPOTECAN'
DRUG_NAME = "ERLOTINIB"
print('using modality:', OPTION)
print('freeze_text:', freeze_text)
print('freeze_omics:', freeze_omics)
print('freeze_fusion:', freeze_fusion)
print('use_gate_loss:', use_gate_loss)
print('modality to keep:', MODALITIES_TO_KEEP)

# Path settings
LOAD_MODEL_PATH = "../pretrain/save/omix_t_pretrain"
model_epoch = "model_e5.pt"
DATA_ROOT_DIR = "../../data/CCLE2019/preprocessed"
YOUTU_PATH = "../omix/Youtu_embedding"
TEXT_EMBEDDING_FILE = '../../data/pretraining_data/generated_files/textual_annotations_ccle2019.json'
OUTPUT_DIR = f"drug_response_results/{DRUG_NAME}"

gpu_index = 0
DEVICE = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.set_device(DEVICE)

# Hyperparameters
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
EPOCHS = 100
N_SPLITS = 5
N_INNER_SPLITS = 3
RANDOM_STATE = 42
DROPOUT = 0.2
MAX_SEQ_LEN_PROTEIN = 17007 + 1
MAX_SEQ_LEN_RNA = 19205 + 1
MAX_SEQ_LEN_METHYL = 12920 + 1
MAX_SEQ_LEN_TEXT = 1024 
PAD_TOKEN = "<pad>"
PAD_VALUE = 51

print('model dir:', LOAD_MODEL_PATH, model_epoch)
print(f"Running Drug Response Finetuning for {DRUG_NAME} with OPTION: {OPTION}")
print(f"Dropout {DROPOUT} | BATCH_SIZE {BATCH_SIZE} | LEARNING_RATE {LEARNING_RATE} | GRADIENT_ACCUMULATION_STEPS {GRADIENT_ACCUMULATION_STEPS}")

# ====================================================================================
# 2. Helper Functions: Modality Combinations & Data Alignment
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


print(f"Total Modality Combinations: {NUM_COMBINATIONS}")
print(f"Combinations: {COMBINATION_LIST}")

def create_flexmoe_input_for_cv(all_sample_ids, metadata_df, modalities_data, modalities_order, modalities_to_keep, tokenizer=None, max_len_text=1024):
    """
    Align and pad arbitrary modalities and build input dictionaries for cross-validation.
    """
    logger = logging.getLogger()
    print("Aligning all modalities and creating dataset inputs...")

    all_sample_ids_lower = [sid.lower() for sid in all_sample_ids]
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
        print(f"  - Processing '{mod_name}' (type: {data_type})...")

        if data_type == 'text_raw':
            ptids_in_modality = [str(pid).lower() for pid in mod_data['df'].index.tolist()]
            source_lookup = {str(pid).lower(): i for i, pid in enumerate(mod_data['df'].index)}
        else:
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
        
        elif data_type == 'text_raw':
            if tokenizer is None: raise ValueError(f"Tokenizer required for {mod_name}")
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            input_ids_full = np.full((n_patients_initial, max_len_text), pad_id, dtype=np.int64)
            attn_mask_full = np.zeros((n_patients_initial, max_len_text), dtype=np.int64)
            
            raw_texts = mod_data['df'].iloc[source_indices]['text'].astype(str).tolist()
            encoded = tokenizer(raw_texts, padding='max_length', truncation=True, max_length=max_len_text, return_tensors='np')
            
            input_ids_full[global_indices] = encoded['input_ids']
            attn_mask_full[global_indices] = encoded['attention_mask']
            
            omics_data_dict[f'{mod_name}_input_ids'] = input_ids_full
            omics_data_dict[f'{mod_name}_attention_masks'] = attn_mask_full

    # 2. Sample filtering
    keep_indices = [i for i, m in enumerate(modalities_order) if m in modalities_to_keep]

    # Force observed mask to False for excluded modalities to prevent leakage
    ignore_indices = [i for i, m in enumerate(modalities_order) if m not in modalities_to_keep]
    if ignore_indices:
        observed_idx_arr[:, ignore_indices] = False

    valid_observed_counts = observed_idx_arr[:, keep_indices].sum(axis=1)
    valid_sample_indices = np.where(valid_observed_counts > 0)[0]
    
    # Log sample filtering details
    if len(valid_sample_indices) < n_patients_initial:
        n_dropped = n_patients_initial - len(valid_sample_indices)
        print(f"    [FILTERING] Dropping {n_dropped} samples (No valid data in {modalities_to_keep}).")
        print(f"    [FILTERING] Retaining {len(valid_sample_indices)} / {n_patients_initial} samples.")
        
        for key in list(omics_data_dict.keys()):
            omics_data_dict[key] = omics_data_dict[key][valid_sample_indices]
        observed_idx_arr = observed_idx_arr[valid_sample_indices]
        final_sample_ids = [all_sample_ids[i] for i in valid_sample_indices]
    else:
        print("    [FILTERING] No samples dropped.")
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
        modality_comb_arr[i] = COMBINATION_MAP.get(comb_str, 0) # Default to 0 (Full) if weirdness, usually safe

    # 4. Align labels
    temp_labels = metadata_df['label']
    temp_labels.index = temp_labels.index.str.lower()
    final_sample_ids_lower = [sid.lower() for sid in final_sample_ids]
    aligned_labels = temp_labels.loc[final_sample_ids_lower].values.astype(np.float32)

    metadata_dict = {
        'observed_idx': observed_idx_arr,
        'modality_comb': modality_comb_arr,
        'labels': aligned_labels
    }
    return omics_data_dict, metadata_dict, final_sample_ids

# ====================================================================================
# 3. Data Loading & Dataset
# ====================================================================================

def tokenize_omics(df, vocab, max_len, omics_type):
    """Aux helper to tokenize omics dataframe"""
    adata = anndata.AnnData(df)
    adata.var['gene_name'] = adata.var.index

    # Use Preprocessor_RNA for non-protein omics and Preprocessor_Protein for RPPA
    if omics_type != 'Protein':
        pp = Preprocessor_RNA(use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
                            normalize_total=False, log1p=False, binning=51, result_binned_key="X_binned")
    else:
        pp = Preprocessor_Protein(use_key="X", filter_gene_by_counts=False, filter_cell_by_counts=False,
                                  normalize_total=False, log1p=False, binning=51, result_binned_key="X_binned")
    pp(adata)
    
    gene_ids = np.array(vocab(adata.var_names.tolist()), dtype=int)
    tokenized = tokenize_and_pad_batch(
        adata.layers["X_binned"], gene_ids, max_len=max_len, 
        vocab=vocab, pad_token=PAD_TOKEN, pad_value=PAD_VALUE, append_cls=True, include_zero_gene=False
    )
    return tokenized, adata

def load_data_union(data_dir, drug_name, text_json_path, vocab_dict):

    """Load all modalities and construct a union dataset dictionary."""
    print(f"Loading labels for {drug_name}...")
    labels_df = pd.read_csv(os.path.join(data_dir, 'drug_resposne_labels.csv'), index_col=0)
    labels_df = labels_df[labels_df['DRUG_NAME'] == drug_name]
    if 'SAMPLE_NAME' in labels_df.columns:
        labels_df.set_index('SAMPLE_NAME', inplace=True)
    labels_df.index = labels_df.index.str.split('_').str[0].str.upper()
    labels_df = labels_df[~labels_df.index.duplicated(keep='first')]

    modalities_data = {}
    
    # RNA
    print("Loading RNA...")
    df_rna = pd.read_csv(os.path.join(data_dir, 'rna.csv'), index_col=0)
    df_rna.index = df_rna.index.str.split('_').str[0].str.upper()
    df_rna = df_rna[~df_rna.index.duplicated(keep='first')]

    tok_rna, adata_rna = tokenize_omics(df_rna, vocab_dict['RNA'], MAX_SEQ_LEN_RNA, omics_type='RNA')
    modalities_data['RNA'] = {
        'type': 'omics', 'adata': adata_rna, 'tokenized': tok_rna, 'vocab': vocab_dict['RNA'], 'char': 'R'
    }

    # Protein
    print("Loading Protein...")
    df_prot = pd.read_csv(os.path.join(data_dir, 'rppa.csv'), index_col=0)
    df_prot.index = df_prot.index.str.split('_').str[0].str.upper()
    df_prot = df_prot[~df_prot.index.duplicated(keep='first')]
    tok_prot, adata_prot = tokenize_omics(df_prot, vocab_dict['Protein'], MAX_SEQ_LEN_PROTEIN, omics_type='Protein')
    modalities_data['Protein'] = {
        'type': 'omics', 'adata': adata_prot, 'tokenized': tok_prot, 'vocab': vocab_dict['Protein'], 'char': 'P'
    }

    # Methyl
    print("Loading Methylation...")
    df_meth = pd.read_csv(os.path.join(data_dir, 'methylation.csv'), index_col=0)
    df_meth.index = df_meth.index.str.split('_').str[0].str.upper()
    df_meth = df_meth[~df_meth.index.duplicated(keep='first')]

    tok_meth, adata_meth = tokenize_omics(df_meth, vocab_dict['METHYL'], MAX_SEQ_LEN_METHYL, omics_type='METHYL')
    modalities_data['METHYL'] = {
        'type': 'omics', 'adata': adata_meth, 'tokenized': tok_meth, 'vocab': vocab_dict['METHYL'], 'char': 'M'
    }

    # Text
    print("Loading Text...")
    with open(text_json_path, 'r') as f:
        raw_text_dict = json.load(f)
    cleaned_text = {}
    for k, v in raw_text_dict.items():
        simple_id = k.split('-')[0].upper()
        cleaned_text[simple_id] = v
    df_text = pd.DataFrame.from_dict(cleaned_text, orient='index', columns=['text'])
    modalities_data['TEXT'] = {
        'type': 'text_raw', 'df': df_text, 'char': 'T'
    }

    # Initial Union of Sample IDs (Intersection of Label and (Union of Mods))
    all_mod_ids = set()
    for m in modalities_data:
        if m == 'TEXT': all_mod_ids.update(df_text.index)
        else: all_mod_ids.update(modalities_data[m]['adata'].obs.index)
    
    # Retain only samples with drug-response labels
    common_ids = sorted(list(set(labels_df.index).intersection(all_mod_ids)))
    print(f"Total samples with Labels and at least one modality: {len(common_ids)}")

    # Construct metadata DF for splitting logic
    metadata_df = pd.DataFrame(index=common_ids)
    metadata_df['label'] = labels_df.loc[common_ids, 'aac_published']
    
    # Determine 'type' (full vs partial) for splitting
    # Track modality availability across samples
    is_full = np.ones(len(common_ids), dtype=bool)
    modality_strings = []
    
    for sid in common_ids:
        mods_present = []
        for m in MODALITIES_ORDER:
            # Check existence
            if m == 'TEXT': exists = sid in df_text.index
            else: exists = sid in modalities_data[m]['adata'].obs.index
            
            if not exists: is_full[common_ids.index(sid)] = False
            if exists: mods_present.append(MODALITY_CHARS[m])
        modality_strings.append(",".join([MODALITIES_ORDER[i] for i, x in enumerate(mods_present) if x]))

    metadata_df['type'] = ['full' if x else 'partial' for x in is_full]
    metadata_df['modalities'] = modality_strings

    return modalities_data, metadata_df, common_ids

class OmniFusionBlockDataset(Dataset):
    def __init__(self, omics_data, metadata, vocab_dict):
        self.omics_data = omics_data
        self.observed_idx = metadata['observed_idx']
        self.modality_comb = metadata['modality_comb']
        self.labels = metadata['labels']
        self.length = len(self.labels)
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
                torch.tensor(self.omics_data['RNA_genes'][idx]).eq(self.vocab_dict['RNA'][PAD_TOKEN]) # Mask (Assuming 0 is PAD_ID in this context check logic)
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
        # Text
        if 'TEXT_input_ids' in self.omics_data:
            item['TEXT'] = (
                torch.tensor(self.omics_data['TEXT_input_ids'][idx]),
                torch.tensor(self.omics_data['TEXT_attention_masks'][idx])
            )
            
        item['observed'] = torch.tensor(self.observed_idx[idx], dtype=torch.bool)
        item['comb_idx'] = torch.tensor(self.modality_comb[idx], dtype=torch.long)
        item['label'] = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        return item

# ====================================================================================
# 4. CV Splitting Logic (Refactored)
# ====================================================================================

def get_stratified_kfold_splits(metadata_df, n_splits, random_state):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    sample_ids = metadata_df.index
    stratify_labels = metadata_df['type'] # Stratify by 'full' vs 'partial'
    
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
    Create cross-validation splits after preprocessing and save per-sample modality metadata.
    """
    CV_SPLIT_FILE = Path(DATA_ROOT_DIR) / f"cv_splits_drug_{DRUG_NAME}_{n_splits}fold.csv"
    
    if CV_SPLIT_FILE.exists():
        print(f"Loading existing CV splits from {CV_SPLIT_FILE}")
        split_df = pd.read_csv(CV_SPLIT_FILE)
        cv_splits = []
        for fold in range(n_splits):
            train_ids = split_df[(split_df['fold'] == fold) & (split_df['split_type'] == 'train')]['sample_id'].tolist()
            test_ids = split_df[(split_df['fold'] == fold) & (split_df['split_type'] == 'test')]['sample_id'].tolist()
            cv_splits.append({'fold': fold, 'train_ids': train_ids, 'test_ids': test_ids})
    else:
        print(f"Creating new cell-line-level CV splits and saving to {CV_SPLIT_FILE}")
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
# 5. Model Definition (Modified for Missing Embeddings)
# ====================================================================================

class DrugResponsePredictor(nn.Module):
    def __init__(self, encoder_dict, fusion_model, embed_dim, vocab_mod_map, dropout, num_combinations):
        super().__init__()
        self.encoder_dict = nn.ModuleDict(encoder_dict)
        self.fusion_model = fusion_model
        self.vocab_mod_map = vocab_mod_map
        self.num_modalities = 4
        self.embed_dim = embed_dim
        self.num_combinations = num_combinations
        
        self.missing_embeds_dict = nn.ParameterDict()
        for mod in MODALITIES_ORDER:
            self.missing_embeds_dict[mod] = nn.Parameter(
                torch.randn(num_combinations, 1, embed_dim)
            )

        head_in_dim = embed_dim * self.num_modalities
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )

    def load_missing_embeds(self, checkpoint, device):
        if 'missing_embeds' not in checkpoint:
            print("[Warning] No 'missing_embeds' found in checkpoint. Using random init.")
            return

        print("Loading and slicing missing_embeds from pretrained model...")
        pretrained_missing = checkpoint['missing_embeds']
        
        for mod_name, param in self.missing_embeds_dict.items():
            if mod_name in pretrained_missing:
                full_tensor = pretrained_missing[mod_name].to(device)
                mod_idx = self.vocab_mod_map.get(mod_name)
                if mod_idx is None: continue
                
                sliced_tensor = full_tensor[:, mod_idx, :, :] 
                if sliced_tensor.dim() == 2: 
                    sliced_tensor = sliced_tensor.unsqueeze(1)
                    
                if sliced_tensor.shape == param.shape:
                    param.data.copy_(sliced_tensor)
                    print(f"  Loaded {mod_name} missing embedding. Shape: {sliced_tensor.shape}")
                else:
                    print(f"  [Shape Mismatch] {mod_name}: Checkpoint {sliced_tensor.shape} != Model {param.shape}")

    def run_encoder(self, mod_name, batch_data, device):
        """Running Encoder to get CLS (Pre-Adapter)"""
        # Note: batch_data is already moved to device in forward(); calling .to(device) again is safe
        if mod_name == 'TEXT':
            input_ids, attn_mask = batch_data
            input_ids, attn_mask = input_ids.to(device), attn_mask.to(device)
            enc_out, _ = self.encoder_dict['TEXT'](input_ids, attn_mask)
            feat = enc_out[:, 0:1, :] if enc_out.dim() == 3 else enc_out.unsqueeze(1)
        else:
            genes, vals, mask = batch_data
            genes, vals, mask = genes.to(device), vals.to(device), mask.to(device)
            enc_out, _ = self.encoder_dict[mod_name](
                src=genes, values=vals, src_key_padding_mask=mask, return_seq_embedding=True
            )
            feat = enc_out[:, 0:1, :]
        return feat

    def run_adapter_safe(self, mod_name, feat):
        if hasattr(self.fusion_model, "module"):
            return self.fusion_model.module.run_adapter(mod_name, feat)
        return self.fusion_model.run_adapter(mod_name, feat)

    def forward(self, batch_dict):
        device = next(self.parameters()).device
        
        # 1. Move observed mask and combination indices to device
        observed_mask = batch_dict['observed'].to(device) # [B, 4]
        comb_idx = batch_dict['comb_idx'].to(device)      # [B]
        batch_size = observed_mask.shape[0]

        embeddings_list = []
        mod_types_list = []
        
        for i, mod in enumerate(MODALITIES_ORDER):
            # Initialize feature tensor
            feat_tensor = torch.zeros(batch_size, 1, self.embed_dim, device=device)
            
            # present_indices is on device
            present_indices = torch.where(observed_mask[:, i])[0]
            missing_indices = torch.where(~observed_mask[:, i])[0]
            
            # === Process samples with observed modality ===
            if len(present_indices) > 0:
                # Retrieve raw input tuple (still on CPU)
                sub_data_cpu = batch_dict[mod]
                
                # Move input tensors to device before indexing with present_indices
                sub_data_gpu = [t.to(device) for t in sub_data_cpu]
                
                if mod == 'TEXT':
                    sub_inputs = (
                        sub_data_gpu[0][present_indices], 
                        sub_data_gpu[1][present_indices]
                    )
                else:
                    sub_inputs = (
                        sub_data_gpu[0][present_indices], 
                        sub_data_gpu[1][present_indices], 
                        sub_data_gpu[2][present_indices]
                    )
                
                # Run modality encoder
                raw_feat = self.run_encoder(mod, sub_inputs, device)
                feat_tensor[present_indices] = raw_feat

            # === Process samples with missing modality ===
            if len(missing_indices) > 0:
                missing_combs = comb_idx[missing_indices]
                # self.missing_embeds_dict is already on device and can be indexed directly
                miss_feat = self.missing_embeds_dict[mod][missing_combs] 
                feat_tensor[missing_indices] = miss_feat
            
            # === Apply modality adapter ===
            feat_tensor = self.run_adapter_safe(mod, feat_tensor)
            
            embeddings_list.append(feat_tensor)
            
            # Build modality type IDs
            mod_id = self.vocab_mod_map[mod]
            mod_types_list.append(torch.full((batch_size, 1), mod_id, dtype=torch.long, device=device))

        # Fusion
        mod_types = torch.cat(mod_types_list, dim=1)
        expert_indices = comb_idx
        
        final_repr = self.fusion_model(
            *embeddings_list,
            expert_indices=expert_indices,
            mod_types=mod_types,
            return_cell_embedding=True
        )
        final_repr = final_repr.reshape(batch_size, -1)
        
        # Prediction
        pred = self.head(final_repr).squeeze(-1)
        gate_loss = self.fusion_model.gate_loss()
        return pred, gate_loss

# ====================================================================================
# 6. Training Functions
# ====================================================================================

def train_one_epoch(model, dataloader, optimizer, criterion, device, modalities_to_keep):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for i, batch in enumerate(tqdm(dataloader, desc="Training")):
        targets = batch['label'].to(device)

        if modalities_to_keep is not None:
            # MODALITIES_ORDER is the global list ['RNA', 'Protein', 'METHYL', 'TEXT']
            keep_mask = torch.tensor(
                [mod in modalities_to_keep for mod in MODALITIES_ORDER], 
                dtype=torch.bool, 
                device=device
            )
            # Move batch['observed'] to device and apply keep_mask
            batch['observed'] = batch['observed'].to(device) & keep_mask

        preds, gate_loss = model(batch)
        loss = criterion(preds, targets)
        if use_gate_loss:
            loss = loss + 0.01 * gate_loss
        else:
            loss = loss + 0.00 * gate_loss
        
        loss = loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()
        
        if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            
        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device, modalities_to_keep):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            targets = batch['label'].to(device)

            if modalities_to_keep is not None:
                # MODALITIES_ORDER is the global list ['RNA', 'Protein', 'METHYL', 'TEXT']
                keep_mask = torch.tensor(
                    [mod in modalities_to_keep for mod in MODALITIES_ORDER], 
                    dtype=torch.bool, 
                    device=device
                )
                # Move batch['observed'] to device and apply keep_mask
                batch['observed'] = batch['observed'].to(device) & keep_mask

            preds, gate_loss= model(batch)
            loss = criterion(preds, targets)
            if use_gate_loss:
                loss = loss + 0.01 * gate_loss
            else:
                loss = loss + 0.00 * gate_loss
            
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    mse = mean_squared_error(all_targets, all_preds)
    pcc, _ = pearsonr(all_targets, all_preds)
    scc, _ = spearmanr(all_targets, all_preds)
    return mse, pcc, scc

# ====================================================================================
# 7. Main Pipeline
# ====================================================================================

def build_drug_model(model_configs, vocab_dict, vocab_mod, checkpoint):
    """Initialize a fresh DrugResponsePredictor from the pretrained checkpoint."""
    encoder_dict = {}
    for mod in ['RNA', 'Protein', 'METHYL']:
        encoder_dict[mod] = PerformerModel(
            ntoken=len(vocab_dict[mod]),
            d_model=model_configs["layer_size"],
            nhead=model_configs["nhead"],
            d_hid=model_configs["layer_size"],
            nlayers=model_configs["nlayers"],
            vocab=vocab_dict[mod],
            pad_token=model_configs["pad_token"],
            pad_value=model_configs["pad_value"],
            n_input_bins=model_configs["n_bins"] + 2,
            cell_emb_style="cls",
            input_emb_style="category",
            dropout=DROPOUT,
        ).to(DEVICE)

    encoder_dict['TEXT'] = TrainableTextEncoder(
        model_name_or_path=YOUTU_PATH,
        output_dim=model_configs["layer_size"],
        dropout=DROPOUT,
        trust_remote_code=True
    ).to(DEVICE)
    text_lora_config = LoraConfig(
        r=model_configs.get("lora_rank", 16),
        lora_alpha=model_configs.get("lora_alpha", 32),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=model_configs.get("dropout", 0.1), bias="none",
        modules_to_save=["projection"]
    )
    encoder_dict['TEXT'] = get_peft_model(encoder_dict['TEXT'], text_lora_config).to(DEVICE)

    fusion_model = OmniFusionBlock(
        model_configs["num_modalities"], 0, 4,
        model_configs["layer_size"], model_configs["num_layers_fus"],
        model_configs["num_experts"], model_configs["num_routers"],
        model_configs["top_k"], model_configs["nhead"],
        DROPOUT, device=DEVICE
    ).to(DEVICE)

    for mod in ['RNA', 'Protein', 'METHYL']:
        encoder_dict[mod].load_state_dict(checkpoint['encoder_dict'][mod], strict=True)
    encoder_dict['TEXT'].load_state_dict(checkpoint['encoder_dict']['TEXT'], strict=True)
    fusion_model.load_state_dict(checkpoint['fusion_model'], strict=True)

    model = DrugResponsePredictor(
        encoder_dict, fusion_model, model_configs["layer_size"], vocab_mod, DROPOUT, NUM_COMBINATIONS
    ).to(DEVICE)

    # Freeze unused Stage II pretraining heads so they never enter the optimizer
    if hasattr(fusion_model, "simclr"):
        fusion_model.simclr.requires_grad_(False)
    if hasattr(fusion_model, "adaln"):
        fusion_model.adaln.requires_grad_(False)

    if freeze_text:
        for p in encoder_dict['TEXT'].parameters():
            p.requires_grad = False
    if freeze_omics:
        for mod in ['RNA', 'Protein', 'METHYL']:
            for p in encoder_dict[mod].parameters():
                p.requires_grad = False
    if freeze_fusion:
        for p in fusion_model.parameters():
            p.requires_grad = False
        for p in model.missing_embeds_dict.values():
            p.requires_grad = False

    model.load_missing_embeds(checkpoint, DEVICE)
    return model


@torch.inference_mode()
def extract_frozen_drug_embeddings(model, dataset, modalities_to_keep):
    """Extract frozen Stage II O-MIX_T embeddings."""
    model.eval()
    orig_head = model.head
    model.head = nn.Identity()
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    feats, targets = [], []
    for batch in tqdm(loader, desc="Extracting frozen O-MIX_T embeddings"):
        emb, _ = model(batch, modalities_to_keep=modalities_to_keep)
        feats.append(emb.reshape(emb.shape[0], -1).float().cpu())
        targets.append(batch['label'].float().cpu())
    model.head = orig_head
    X = torch.cat(feats, dim=0)
    y = torch.cat(targets, dim=0).reshape(-1)
    assert torch.isfinite(X).all(), "Non-finite frozen O-MIX_T embeddings!"
    return X, y


def fit_frozen_drug_mlp(X_tr, y_tr, X_ev, y_ev, epochs, seed, eval_curve=False):
    """Train the regression MLP head on frozen embeddings."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = nn.Sequential(
        nn.Linear(X_tr.shape[1], 256),
        nn.LayerNorm(256),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(256, 1),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pcc_curve = []
    for _ in range(epochs):
        head.train()
        for ix in torch.randperm(len(X_tr)).split(16):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(head(X_tr[ix]).flatten(), y_tr[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        if eval_curve:
            head.eval()
            with torch.no_grad():
                pred = head(X_ev).flatten().numpy()
                pcc, _ = pearsonr(y_ev.numpy(), pred)
                pcc_curve.append(float(pcc))
    head.eval()
    with torch.no_grad():
        pred = head(X_ev).flatten().numpy()
    mse = float(mean_squared_error(y_ev.numpy(), pred))
    pcc, _ = pearsonr(y_ev.numpy(), pred)
    scc, _ = spearmanr(y_ev.numpy(), pred)
    return (mse, float(pcc), float(scc)), pcc_curve


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer & Vocab
    tokenizer = AutoTokenizer.from_pretrained(YOUTU_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    model_dir = Path(LOAD_MODEL_PATH)
    with open(model_dir / "args.json", "r") as f:
        model_configs = json.load(f)
    
    vocab_mod = model_configs.get("modality_dict", {'RNA': 0, 'Protein': 1, 'METHYL': 2, 'TEXT': 3, PAD_TOKEN: 4})
    special_tokens = [PAD_TOKEN, "<cls>", "<eoc>"]
    vocab_dict = {
        'RNA': GeneVocab.from_file(model_dir / "vocab_rna.json"),
        'Protein': GeneVocab.from_file(model_dir / "vocab_protein.json"),
        'METHYL': GeneVocab.from_file(model_dir / "vocab_methyl.json")
    }
    for v in vocab_dict.values():
        for s in special_tokens:
            if s not in v: v.append_token(s)

    # 2. Load & Align Data (Union)
    raw_mod_data, metadata_df, sample_ids_union = load_data_union(DATA_ROOT_DIR, DRUG_NAME, TEXT_EMBEDDING_FILE, vocab_dict)

    # 3. Create OmniFusionBlock Inputs (Masking, Comb Indices)
    omics_data, metadata_clean, final_sample_ids = create_flexmoe_input_for_cv(
        sample_ids_union, metadata_df, raw_mod_data, MODALITIES_ORDER, MODALITIES_TO_KEEP, tokenizer
    )
    metadata_df = metadata_df.loc[final_sample_ids]

    # 4. Dataset & Outer 5-fold cell-line-level splitting
    full_dataset = OmniFusionBlockDataset(omics_data, metadata_clean, vocab_dict)
    cv_splits = create_cv_splits_after_preprocessing(metadata_df, N_SPLITS, random_state=RANDOM_STATE)
    id_to_dataset_idx = {sid.lower(): i for i, sid in enumerate(final_sample_ids)}
    checkpoint = torch.load(model_dir / model_epoch, map_location='cpu')

    # 5. Cross-Validation
    results = []
    selected_epochs = []
    criterion = nn.MSELoss()

    frozen_X, frozen_y = None, None
    if freeze_fusion and freeze_omics and freeze_text:
        frozen_model = build_drug_model(model_configs, vocab_dict, vocab_mod, checkpoint)
        frozen_X, frozen_y = extract_frozen_drug_embeddings(frozen_model, full_dataset, MODALITIES_TO_KEEP)
        del frozen_model
        torch.cuda.empty_cache()
    
    for fold_info in cv_splits:
        fold = fold_info['fold']
        print(f"\n{'='*20} Outer Fold {fold+1}/{N_SPLITS} (Nested {N_INNER_SPLITS}-fold inner selection) {'='*20}")
        
        outer_train_ids = [sid.lower() for sid in fold_info['train_ids'] if sid.lower() in id_to_dataset_idx]
        outer_test_ids = [sid.lower() for sid in fold_info['test_ids'] if sid.lower() in id_to_dataset_idx]
        assert set(outer_train_ids).isdisjoint(set(outer_test_ids)), "Cell-line leakage between outer train and outer test!"

        outer_train_indices = [id_to_dataset_idx[sid] for sid in outer_train_ids]
        outer_test_indices = [id_to_dataset_idx[sid] for sid in outer_test_ids]

        # --- Inner CV to select epoch ---
        outer_train_strata = metadata_df.loc[outer_train_ids, 'type'].values
        inner_skf = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold)
        inner_val_pcc = np.full((N_INNER_SPLITS, EPOCHS), np.nan, dtype=np.float64)

        for inner_fold, (in_tr_pos, in_va_pos) in enumerate(inner_skf.split(outer_train_indices, outer_train_strata)):
            in_tr_idx = [outer_train_indices[i] for i in in_tr_pos]
            in_va_idx = [outer_train_indices[i] for i in in_va_pos]
            assert set(in_tr_idx).isdisjoint(set(in_va_idx)) and set(in_va_idx).isdisjoint(set(outer_test_indices))

            if frozen_X is not None:
                seed = RANDOM_STATE + 100 * (fold + 1) + (inner_fold + 1)
                _, pcc_curve = fit_frozen_drug_mlp(
                    frozen_X[in_tr_idx], frozen_y[in_tr_idx],
                    frozen_X[in_va_idx], frozen_y[in_va_idx],
                    epochs=EPOCHS, seed=seed, eval_curve=True
                )
                inner_val_pcc[inner_fold, :] = pcc_curve
            else:
                in_train_loader = DataLoader(torch.utils.data.Subset(full_dataset, in_tr_idx), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
                in_val_loader = DataLoader(torch.utils.data.Subset(full_dataset, in_va_idx), batch_size=BATCH_SIZE, shuffle=False)

                inner_model = build_drug_model(model_configs, vocab_dict, vocab_mod, checkpoint)
                inner_opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, inner_model.parameters()), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

                for epoch in range(EPOCHS):
                    train_one_epoch(inner_model, in_train_loader, inner_opt, criterion, DEVICE, modalities_to_keep=MODALITIES_TO_KEEP)
                    _, va_pcc, _ = evaluate(inner_model, in_val_loader, criterion, DEVICE, modalities_to_keep=MODALITIES_TO_KEEP)
                    inner_val_pcc[inner_fold, epoch] = va_pcc

                del inner_model, inner_opt
                torch.cuda.empty_cache()

        mean_inner_pcc = np.nanmean(inner_val_pcc, axis=0)
        best_epoch = int(np.nanargmax(mean_inner_pcc)) + 1
        selected_epochs.append(best_epoch)
        print(f"  Inner-CV selected epoch: {best_epoch} (mean inner-val PCC = {mean_inner_pcc[best_epoch - 1]:.4f})")

        # --- Refit on outer_train and evaluate on outer_test ---
        if frozen_X is not None:
            refit_seed = RANDOM_STATE + 100 * (fold + 1) + 99
            test_results, _ = fit_frozen_drug_mlp(
                frozen_X[outer_train_indices], frozen_y[outer_train_indices],
                frozen_X[outer_test_indices], frozen_y[outer_test_indices],
                epochs=best_epoch, seed=refit_seed, eval_curve=False
            )
            test_mse, test_pcc, test_scc = test_results
        else:
            train_loader = DataLoader(torch.utils.data.Subset(full_dataset, outer_train_indices), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
            test_loader = DataLoader(torch.utils.data.Subset(full_dataset, outer_test_indices), batch_size=BATCH_SIZE, shuffle=False)

            model = build_drug_model(model_configs, vocab_dict, vocab_mod, checkpoint)
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

            for epoch in range(best_epoch):
                train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, modalities_to_keep=MODALITIES_TO_KEEP)
                if (epoch + 1) == best_epoch or (epoch + 1) % 10 == 0:
                    print(f"  Refit Ep {epoch+1}/{best_epoch}: Train Loss {train_loss:.4f}")

            test_mse, test_pcc, test_scc = evaluate(model, test_loader, criterion, DEVICE, modalities_to_keep=MODALITIES_TO_KEEP)
            test_results = (float(test_mse), float(test_pcc), float(test_scc))
            del model, optimizer
            torch.cuda.empty_cache()

        results.append({'fold': fold, 'selected_epoch': best_epoch, 'metrics': test_results})
        print(f"Outer Fold {fold+1} Held-Out Test (epoch {best_epoch}): MSE={test_mse:.4f}, PCC={test_pcc:.4f}, SCC={test_scc:.4f}")

    # Summary
    metrics = np.array([r['metrics'] for r in results])
    print(f"\nFinal Nested CV ({DRUG_NAME}, {OPTION}): MSE {metrics[:,0].mean():.4f}±{metrics[:,0].std():.4f}, PCC {metrics[:,1].mean():.4f}±{metrics[:,1].std():.4f}, SCC {metrics[:,2].mean():.4f}±{metrics[:,2].std():.4f}")

    with open(output_dir / f"nested_cv_results_{DRUG_NAME}.json", "w") as f:
        json.dump({
            "drug": DRUG_NAME,
            "option": OPTION,
            "modalities_to_keep": MODALITIES_TO_KEEP,
            "n_outer_splits": N_SPLITS,
            "n_inner_splits": N_INNER_SPLITS,
            "selected_epochs": selected_epochs,
            "folds": results,
            "summary": {
                "mse_mean": float(metrics[:, 0].mean()), "mse_std": float(metrics[:, 0].std()),
                "pcc_mean": float(metrics[:, 1].mean()), "pcc_std": float(metrics[:, 1].std()),
                "scc_mean": float(metrics[:, 2].mean()), "scc_std": float(metrics[:, 2].std()),
            }
        }, f, indent=4)

if __name__ == '__main__':
    main()
