# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Original O-MIX component: OmniFusionBlock, learnable missing-modality embedding pool,
# MultiModalAdaLN, ModalityAdapter, and momentum-queue contrastive alignment.

import copy
import math
from itertools import combinations
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, nn

from .moe_module import *
from .performer_pytorch import *


class OmniFusionBlock(nn.Module):
    def __init__(self, num_modalities, full_modality_index, total_length, hidden_dim, num_layers, num_experts, num_routers, top_k, num_heads=2, dropout=0.5, vocab_mod={'RNA':0, 'Protein': 1, 'METHYL':2, 'TEXT':3, '<pad>': 4}, device=None, n_cls=None, queue_K=1024):
        super(OmniFusionBlock, self).__init__()
        layers = []
        _sparse = True
        self.use_mod = True
        self.n_cls = n_cls
        if self.n_cls:
            self.cls_decoder = FunnelDecoder(num_modalities * hidden_dim, self.n_cls, dropout)

        self.id2mod = {v: k for k, v in vocab_mod.items() if k not in ['<pad>', '<cls>', '<sep>']}

        self.adapters = nn.ModuleDict()
        for mod_name, mod_idx in vocab_mod.items():
            if mod_name in ['<pad>', '<cls>', '<sep>']: # Skip special tokens
                continue
            # Create an Adapter for each modality
            self.adapters[mod_name] = ModalityAdapter(hidden_dim, hidden_dim, dropout=dropout)
        
        if self.use_mod:
            self.mod_encoder = ModalityTokenEncoder(len(vocab_mod), hidden_dim, padding_idx=vocab_mod['<pad>'])

        layers.append(TransformerEncoderLayer(num_experts, num_routers, hidden_dim, num_head=num_heads, dropout=dropout, hidden_times=2, mlp_sparse=_sparse, full_modality_index=full_modality_index, top_k=top_k))
        for _ in range(num_layers - 1):
            _sparse = not _sparse
            layers.append(TransformerEncoderLayer(num_experts, num_routers, hidden_dim, num_head=num_heads, dropout=dropout, hidden_times=2, mlp_sparse=_sparse, full_modality_index=full_modality_index, top_k=top_k))
        # layers.append(MLP(hidden_dim*num_modalities, hidden_dim, output_dim, num_layers_pred, activation=nn.ReLU(), dropout=0.5))
        
        self.network = nn.Sequential(*layers)
        self.combination_to_index = self._create_combination_index(num_modalities)

        modality_names = [k for k, v in sorted(vocab_mod.items(), key=lambda x: x[1]) if k not in ['<pad>']]
        self.simclr = MultiModalSimCLR(
            dim=hidden_dim, 
            modality_names=modality_names,
            K=queue_K,
            T=0.07, 
            device=device
        )
        self.adaln = MultiModalAdaLN(hidden_dim, num_modalities=num_modalities)

    def forward(self, *inputs, masks=None, expert_indices=None, mod_types=None, return_cell_embedding=False, return_cls_result=False,
                # [Added params] For internal SimCLR computation
                calculate_simclr=False,
                batch_observed=None,
                pre_fusion_map=None,    # Query Features
                pre_fusion_map_k=None,  # Key Features (from Momentum Encoder)
                modality_pairs=None,
                text_loss_weight=None,
                bio_loss_weight=None,
                training=True,
                protein_loss_weight=None):
        self.training = training
        # Get sequence length of each modality
        chunk_size = [input.shape[1] for input in inputs]
        x = torch.cat(inputs, dim=1)

        if self.use_mod:
            mod_emb = self.mod_encoder(mod_types)
            x = x + mod_emb

        x = torch.split(x, chunk_size, dim=1)

        for i in range(len(self.network)):
            if expert_indices is not None and hasattr(self.network[i], 'set_expert_index'):
                self.network[i].set_expert_index(expert_indices)
            x = self.network[i](x, attn_mask=masks)
        fusion_output = x

        if return_cell_embedding:
            sample_embedding = torch.cat(fusion_output, dim=-1)
            return torch.squeeze(sample_embedding)

        if return_cls_result:
            sample_embedding = torch.cat(fusion_output, dim=-1)
            sample_embedding = torch.squeeze(sample_embedding)
            return self.cls_decoder(sample_embedding)

        # ================== 2. [Added] Internal SimCLR computation logic ==================
        simclr_loss_val = torch.tensor(0.0, device=x[0].device)

        sim_stats_agg = {'pos_sum': 0.0, 'neg_sum': 0.0, 'pair_count': 0}

        if calculate_simclr and batch_observed is not None and pre_fusion_map is not None and modality_pairs is not None and pre_fusion_map_k is not None:
            sim_losses = []
            if self.training:
                self.simclr.update_momentum_projectors()

            for mod_idx1, mod_idx2 in modality_pairs:
                mod_name1 = self.id2mod.get(mod_idx1)
                mod_name2 = self.id2mod.get(mod_idx2)
                if mod_name1 is None or mod_name2 is None: continue

                # ==============================================================================
                # [Fix] Verify that the current batch actually contains both modalities
                # If a modality is completely absent in this batch, it will not exist in pre_fusion_map or pre_fusion_map_k
                # Skip directly to prevent KeyError
                # ==============================================================================
                if mod_idx1 not in pre_fusion_map or mod_idx2 not in pre_fusion_map:
                    continue
                if mod_idx1 not in pre_fusion_map_k or mod_idx2 not in pre_fusion_map_k:
                    continue
                # ==============================================================================

                mask1 = batch_observed[:, mod_idx1]
                mask2 = batch_observed[:, mod_idx2]
                pair_present_mask = mask1 & mask2
                
                x1_q = pre_fusion_map[mod_idx1][:, 0, :]
                x2_k = pre_fusion_map_k[mod_idx2][:, 0, :]
                
                x2_q = pre_fusion_map[mod_idx2][:, 0, :]
                x1_k = pre_fusion_map_k[mod_idx1][:, 0, :]
                
                loss_1to2, stats1 = self.simclr(x1_q, mod_name1, x2_k, mod_name2, 
                                                mask=pair_present_mask, update_queue=True,training=self.training)
                
                # 2. Mod2 retrieves Mod1 (Query: Mod2, Key: Mod1 Queue)
                # update_queue=True enqueues x1_k into Queue_Mod1
                loss_2to1, stats2 = self.simclr(x2_q, mod_name2, x1_k, mod_name1, 
                                                mask=pair_present_mask, update_queue=True,training=self.training)

                pair_loss = (loss_1to2 + loss_2to1) / 2

                if 'TEXT' in [mod_name1, mod_name2] and text_loss_weight:
                    pair_loss = pair_loss * text_loss_weight
                # Apply weight for bio-to-bio pairs when TEXT is absent
                if 'TEXT' not in [mod_name1, mod_name2] and bio_loss_weight:
                    pair_loss = pair_loss * bio_loss_weight
                if 'Protein' in [mod_name1, mod_name2] and protein_loss_weight:
                    pair_loss = pair_loss * protein_loss_weight

                sim_losses.append(pair_loss)

                if stats1['count'] > 0:
                    sim_stats_agg['pos_sum'] += (stats1['pos_sim'] + stats2['pos_sim']) / 2
                    sim_stats_agg['neg_sum'] += (stats1['neg_sim'] + stats2['neg_sim']) / 2
                    sim_stats_agg['pair_count'] += 1

            if sim_losses:
                simclr_loss_val = torch.stack(sim_losses).mean()

        final_sim_stats = {}
        if sim_stats_agg['pair_count'] > 0:
            final_sim_stats['avg_pos_sim'] = sim_stats_agg['pos_sum'] / sim_stats_agg['pair_count']
            final_sim_stats['avg_neg_sim'] = sim_stats_agg['neg_sum'] / sim_stats_agg['pair_count']

        # --- [Modification 5: Return three values] ---
        return fusion_output, simclr_loss_val, final_sim_stats
    
    def run_adapter(self, modality_name, x):
        if modality_name in self.adapters:
            return self.adapters[modality_name](x)
        return x

    def gate_loss(self):
        g_loss = []
        for mn, mm in self.named_modules():
            if hasattr(mm, 'all_gates'):
                for i in range(len(mm.all_gates)):
                    i_loss = mm.all_gates[f'{i}'].get_loss_clear(clear=True)  # Clear loss
                    if i_loss is not None:
                        g_loss.append(i_loss)
                    mm.all_gates[f'{i}'].get_topk_logit(clear=True)
        return sum(g_loss) if g_loss else torch.tensor(0.0, device=next(self.parameters()).device)

    def get_simsiam(self, x1, x2):
        return self.simsiam(x1, x2)

    def get_simclr(self, x1, mod_name1, x2, mod_name2, training):
        # 1. Call self.simclr directly (triggers forward)
        # 2. Crucial: set update_queue=False.
        #    This method is called in the training loop for a dummy loss; avoid polluting the Memory Bank (Queue) with dummy data
        # 3. MoCo returns (loss, stats); only loss is needed here
        loss, _ = self.simclr(x1, mod_name1, x2, mod_name2, update_queue=False, training=training)
        return loss

    def get_z(self, x, mod_name):
        return self.simclr.project(x, mod_name)


    def get_adaln(self, x, list_of_cls_tokens):
        return self.adaln(x, list_of_cls_tokens)

    def _create_combination_index(self, num_modalities):
        combinations_list = []
        for r in range(1, num_modalities + 1):
            combinations_list.extend(combinations(range(num_modalities), r))
        combination_to_index = {tuple(sorted(comb)): idx for idx, comb in enumerate(combinations_list)}
        return combination_to_index

    def assign_expert(self, combination):
        index = self.combination_to_index.get(tuple(sorted(combination)))
        return index

    def set_full_modality(self, is_full_modality):
        for layer in self.network:
            if hasattr(layer, 'set_full_modality'):
                layer.set_full_modality(is_full_modality)

class MultiModalAdaLN(nn.Module):
    def __init__(self, d_model, num_modalities=4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        input_dim = num_modalities * d_model
        
        self.proj = nn.Linear(input_dim, 2 * d_model) # Outputs gamma and beta
        
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, condition):
        style = self.proj(condition)
        gamma, beta = style.view(style.size(0), 1, -1).chunk(2, dim=-1)
        
        # 3. FiLM modulation
        return self.norm(x) * (1 + gamma) + beta

class ModalityTokenEncoder(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings, embedding_dim, padding_idx=padding_idx
        )
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)  # (batch, embsize)
        x = self.enc_norm(x)
        return x


class ModalityAdapter(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
    
    def forward(self, x):
        return self.net(x)
    

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, activation=nn.ReLU(), dropout=0.5):
        super(MLP, self).__init__()
        layers = []
        self.drop = nn.Dropout(dropout)
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            layers.append(self.drop)
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(activation)
                layers.append(self.drop)
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    """
    # Return directly if distributed training is not initialized
    if not dist.is_initialized():
        return tensor

    # 1. Prepare container
    tensors_gather = [torch.ones_like(tensor) for _ in range(dist.get_world_size())]
    
    # 2. Perform all-gather
    dist.all_gather(tensors_gather, tensor, async_op=False)

    # 3. Restore local tensor (follows standard MoCo convention even under no_grad)
    tensors_gather[dist.get_rank()] = tensor
    
    # 4. Concatenate
    return torch.cat(tensors_gather, dim=0)

@torch.no_grad()
def momentum_update(model_q, model_k, m=0.999):
    """
    Momentum update of the key encoder
    model_k = m * model_k + (1 - m) * model_q
    """
    for param_q, param_k in zip(model_q.parameters(), model_k.parameters()):
        param_k.data = param_k.data * m + param_q.data * (1. - m)


class MultiModalSimCLR(nn.Module):
    def __init__(self, dim, K=65536, m=0.999, T=0.07, modality_names=['RNA', 'Protein', 'METHYL', 'TEXT'], device=None):
        """
        dim: feature dimension (output of projector)
        K: queue size; number of negative keys (default: 65536)
        m: momentum coefficient (default: 0.999)
        T: softmax temperature (default: 0.07)
        """
        super(MultiModalSimCLR, self).__init__()
        
        self.K = K
        self.m = m
        self.T = T
        self.modality_names = modality_names
        self.device = device

        # 1. Online Projectors (Query) & Momentum Projectors (Key)
        # Shared-space projection: Projector(Modality) -> Shared Space
        self.projectors_q = nn.ModuleDict()
        self.projectors_k = nn.ModuleDict()

        for mod in modality_names:
            # Define Projector architecture
            proj = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.ReLU(),
                nn.Linear(dim, dim, bias=False)
            )
            self.projectors_q[mod] = proj
            
            # Key Projector must match Query Projector architecture
            self.projectors_k[mod] = copy.deepcopy(proj)
            
            # Key Projector does not require gradients
            for param in self.projectors_k[mod].parameters():
                param.requires_grad = False

        # 2. Create queues
        # Maintain one queue per modality storing projected features
        for mod in modality_names:
            self.register_buffer(f"queue_{mod}", torch.randn(dim, K))
            self.register_buffer(f"queue_ptr_{mod}", torch.zeros(1, dtype=torch.long))
            self.queue_norm(mod) # Initial normalization

    def queue_norm(self, mod_name):
        q_name = f"queue_{mod_name}"
        queue = getattr(self, q_name)
        setattr(self, q_name, F.normalize(queue, dim=0))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, mod_name, mask=None):
        """
        keys: (Batch_Size, Dim) local rank data, may contain all-zero vectors
        mask: (Batch_Size,) True indicates valid data
        """
        # 1. Gather data across all GPUs -> (World_Size * B, Dim)
        all_keys = concat_all_gather(keys)

        # 2. Key fix: filter out all-zero vectors using mask
        if mask is not None:
            # Cast to float before all_gather
            all_masks = concat_all_gather(mask.float())
            all_masks = all_masks.bool() # Cast back to bool
            
            # Global filtering: keep only valid keys
            valid_keys = all_keys[all_masks]
        else:
            valid_keys = all_keys

        # Return early if all ranks contain only zero vectors
        if valid_keys.shape[0] == 0:
            return

        batch_size = valid_keys.shape[0]
        q_name = f"queue_{mod_name}"
        ptr_name = f"queue_ptr_{mod_name}"

        queue = getattr(self, q_name)
        ptr = int(getattr(self, ptr_name))

        # 3. Enqueue (using filtered clean data)
        if ptr + batch_size <= self.K:
            queue[:, ptr:ptr + batch_size] = valid_keys.T
            ptr = (ptr + batch_size) % self.K
        else:
            rem = self.K - ptr
            queue[:, ptr:self.K] = valid_keys.T[:, :rem]
            queue[:, 0:batch_size - rem] = valid_keys.T[:, rem:]
            ptr = batch_size - rem

        setattr(self, ptr_name, torch.tensor([ptr], dtype=torch.long, device=keys.device))

    @torch.no_grad()
    def update_momentum_projectors(self):
        """Update momentum projector parameters (called outside the inner loss step)."""
        for mod in self.modality_names:
            momentum_update(self.projectors_q[mod], self.projectors_k[mod], self.m)

    def project_q(self, x, mod_name):
        return F.normalize(self.projectors_q[mod_name](x), dim=-1)

    @torch.no_grad()
    def project_k(self, x, mod_name):
        return F.normalize(self.projectors_k[mod_name](x), dim=-1)
        
    # Keep the project interface pointing to project_q for compatibility with Top-k retrieval
    def project(self, x, src_mod, tgt_mod=None):
        # tgt_mod is no longer needed due to shared-space projection, retained for API compatibility
        if src_mod not in self.projectors_q:
             return F.normalize(x, dim=-1)
        return self.project_q(x, src_mod)

    def forward(self, x_q, mod_q, x_k, mod_k, mask=None, update_queue=True, training=True):
        self.training = training
        
        # 1. Compute loss
        q = self.project_q(x_q, mod_q) 
        k = self.project_k(x_k, mod_k) 

        # Compute similarities
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        queue_k = getattr(self, f"queue_{mod_k}").clone().detach()
        l_neg = torch.einsum('nc,ck->nk', [q, queue_k])

        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels, reduction='none')
        
        stats = {
            'pos_sim': l_pos.mean().item(),
            'neg_sim': l_neg.mean().item(),
            'count': x_q.shape[0],
            'temp': self.T
        }
        
        # Loss masking (ignore zero vectors in the current batch)
        if mask is not None:
            if mask.sum() > 0:
                loss = (loss * mask).sum() / mask.sum()
            else:
                loss = loss.sum() * 0.0
        else:
            loss = loss.mean()

        # 2. Update queue (key fix: pass mask)
        if self.training and update_queue:
            # Pass mask here; _dequeue_and_enqueue handles filtering internally
            self._dequeue_and_enqueue(k, mod_k, mask=mask)

        return loss, stats


class L2Norm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return F.normalize(x, dim=-1)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, 
                num_experts,
                num_routers,
                d_model, 
                num_head, 
                dropout=0.1, 
                activation=nn.GELU, 
                hidden_times=2, 
                mlp_sparse = False, 
                self_attn = True,
                full_modality_index=4,
                top_k=2,
                world_size=1,
                **kwargs) -> None:
        super(TransformerEncoderLayer, self).__init__()

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation()

        self.attn = SelfAttention(
            d_model,
            causal = False, 
            heads = num_head, 
            dim_head = d_model // num_head, 
            dropout = dropout, 
        )
        
        self.mlp_sparse = mlp_sparse
        self.self_attn = self_attn
        self.expert_index = None
        self.full_modality_index = full_modality_index

        if self.mlp_sparse:
            self.mlp = FMoETransformerMLP(num_expert=num_experts, n_router=num_routers, d_model=d_model, d_hidden=d_model * hidden_times, activation=nn.GELU(), top_k=top_k, world_size=world_size, **kwargs)
        else:
            self.mlp = MLP(input_dim=d_model, hidden_dim=d_model * hidden_times, output_dim=d_model, num_layers=2, activation=nn.GELU(), dropout=dropout)

    def forward(self, x, attn_mask = None):
        if self.self_attn:
            # Get sequence length of each modality (e.g., 3 items for 3 modalities)
            chunk_size = [item.shape[1] for item in x]
            x_concat = torch.cat(x, dim=1)  # Save original input
            x_norm = self.norm1(x_concat)
            kv = x_norm

            if attn_mask is not None:
                key_padding_mask = torch.cat(attn_mask, dim=1)
                performer_mask = ~key_padding_mask
            else:
                performer_mask = attn_mask

            attn_out = self.attn(x_norm, mask=performer_mask)


            x = x_concat + self.dropout1(attn_out)  # Residual connection
            x = torch.split(x, chunk_size, dim=1)
            x = [item for item in x]
            if self.mlp_sparse:
                for i in range(len(chunk_size)):
                    # Run MLP forward pass separately for each modality
                    x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i]), self.expert_index))
            else:
                for i in range(len(chunk_size)):
                    x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i])))
        else:
            chunk_size = [item.shape[1] for item in x]
            x = [item for item in x]
            for i in range(len(chunk_size)):
                other_m = [x[j] for j in range(len(chunk_size)) if j != i]
                other_m = torch.cat([x[i], *other_m], dim=1)
                attn_mask = torch.cat(attn_mask, dim=1)
                x[i] = self.attn(x[i], other_m, attn_mask)
            x = [x[i]+self.dropout1(x[i]) for i in range(len(chunk_size))]
            if self.mlp_sparse:
                for i in range(len(chunk_size)):
                    x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i]), self.expert_index))
            else:
                for i in range(len(chunk_size)):
                    x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i])))
        return x

    def set_expert_index(self, expert_index):
        self.expert_index = expert_index

    def set_full_modality(self, is_full_modality):
        if hasattr(self.mlp, 'set_full_modality'):
            self.mlp.set_full_modality(is_full_modality)


class ExprDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        explicit_zero_prob: bool = False,
        use_batch_labels: bool = False,
    ):
        super().__init__()
        d_in = d_model * 2 if use_batch_labels else d_model
        self.fc = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, 1),
        )
        self.explicit_zero_prob = explicit_zero_prob
        if explicit_zero_prob:
            self.zero_logit = nn.Sequential(
                nn.Linear(d_in, d_model),
                nn.LeakyReLU(),
                nn.Linear(d_model, d_model),
                nn.LeakyReLU(),
                nn.Linear(d_model, 1),
            )

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """x is the output of the transformer, (batch, seq_len, d_model)"""
        pred_value = self.fc(x).squeeze(-1)  # (batch, seq_len)

        if not self.explicit_zero_prob:
            return dict(pred=pred_value)
        zero_logits = self.zero_logit(x).squeeze(-1)  # (batch, seq_len)
        zero_probs = torch.sigmoid(zero_logits)
        return dict(pred=pred_value, zero_probs=zero_probs)

class TextEncoder(nn.Module):
    """
    A simple encoder for precomputed text embeddings.
    Projects high-dimensional input embeddings to the model hidden dimension.
    """
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )
        
        # Define identity decoders to match the PerformerModel interface,
        # as the text modality has no reconstruction objective
        self.decoder = nn.Identity()
        self.mvc_decoder = nn.Identity()

    def forward(self, embeddings, attention_mask=None, **kwargs):
        """
        Forward pass.
        
        Args:
            embeddings (torch.Tensor): Input embeddings of shape (batch_size, seq_len, input_dim).
            attention_mask (torch.Tensor): Attention mask of shape (batch_size, seq_len).
        
        Returns:
            tuple: (projected_embeddings, None) to match PerformerModel's output signature.
        """
        target_dtype = self.projection[0].weight.dtype
        
        # Cast input embeddings to match the model weight dtype
        projected_embeddings = self.projection(embeddings.to(target_dtype))
        
        return projected_embeddings, None

    def decode_only(self, hidden_x, gene_embs):
        """
        No-op decode function for the text modality.
        Returns a dictionary of zero tensors to avoid errors in the training loop.
        """
        return {"mlm_output": torch.tensor(0.0, device=hidden_x.device), 
                "mvc_output": torch.tensor(0.0, device=hidden_x.device)}

from transformers import AutoModel, AutoTokenizer


class TrainableTextEncoder(nn.Module):
    def __init__(self, model_name_or_path, output_dim, dropout=0.1, trust_remote_code=True):
        super().__init__()
        # Load pretrained model (Youtu)
        self.bert = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        
        # Freeze BERT backbone parameters (good practice before applying LoRA)
        for param in self.bert.parameters():
            param.requires_grad = False
            
        self.hidden_size = self.bert.config.hidden_size
        
        # Projection layer: map BERT hidden size (e.g., 768/1024) to O-MIX layer_size (e.g., 512)
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout)
        )

    def mean_pooling(self, hidden_state, attention_mask):
        # Mean pooling logic
        s = torch.sum(hidden_state * attention_mask.unsqueeze(-1).float(), dim=1)
        d = attention_mask.sum(dim=1, keepdim=True).float()
        embedding = s / d
        return embedding

    def forward(self, input_ids, attention_mask):
        # BERT Forward
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]
        
        # Pooling
        embeddings = self.mean_pooling(last_hidden_state, attention_mask)
        
        # L2-normalize pooled embeddings
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        
        # Projection -> (Batch, output_dim)
        # Shape is (B, Dim); unsqueeze to (B, 1, Dim) to match the O-MIX fusion layer
        projected = self.projection(embeddings)
        return projected.unsqueeze(1), None # Return (B, 1, Dim), None (placeholder for gene_token_embs)

class FunnelDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,  # e.g., 1536 (512 * 3)
        output_dim: int = 1,
        dropout: float = 0.3 # Add dropout to prevent overfitting
    ):
        super().__init__()
        
        # Layer 1: dimensionality reduction
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),            # GELU is smoother than ReLU
            nn.Dropout(dropout)
        )
        
        # Layer 2: further compression
        self.layer2 = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Output head
        self.head = nn.Linear(32, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.head(x)
