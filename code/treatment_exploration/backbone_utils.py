# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Self-contained O-MIX_T backbone loader and shared path configuration for
# TransNEO neoadjuvant breast cancer in silico treatment-response exploration.

import json
import os
import sys
from itertools import combinations
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from omix.model.model_multi import PerformerModel
from omix.model.omni_fusion import OmniFusionBlock, TrainableTextEncoder
from omix.tokenizer import GeneVocab

DATA_DIR = Path(os.environ.get("OMIX_TRANSNEO_DATA", REPO_ROOT / "data/TransNEO"))
OUT = Path(os.environ.get("OMIX_TRANSNEO_OUT", REPO_ROOT / "results/treatment_exploration"))
MODEL_DIR = Path(os.environ.get("OMIX_T_MODEL_DIR", CODE_ROOT / "pretrain/save/omix_t_pretrain"))
YOUTU_DIR = Path(os.environ.get("OMIX_YOUTU_DIR", CODE_ROOT / "omix/Youtu_embedding"))
CHECKPOINT_NAME = os.environ.get("OMIX_T_CKPT", "model_e5.pt")


def _build_combination_map():
    chars = ["M", "P", "R", "T"]
    combs = ["".join(sorted(c)) for r in range(1, len(chars) + 1) for c in combinations(chars, r)]
    full = "".join(sorted(chars))
    combs.remove(full)
    combs.insert(0, full)
    return {c: i for i, c in enumerate(combs)}


COMB = _build_combination_map()


def save(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class OMIXTBackbone(nn.Module):
    """Frozen pretrained O-MIX_T backbone wrapper for TransNEO treatment exploration."""

    def __init__(self, model_dir: Path = MODEL_DIR, ckpt_name: str = CHECKPOINT_NAME):
        super().__init__()
        args = json.loads((model_dir / "args.json").read_text())
        self.args = args
        ckpt = torch.load(model_dir / ckpt_name, map_location="cpu")

        special_tokens = [args["pad_token"], "<cls>", "<eoc>"]
        self.vocab = {}
        self.encoder_dict = nn.ModuleDict()
        for mod, fn in [("RNA", "vocab_rna.json"), ("Protein", "vocab_protein.json"), ("METHYL", "vocab_methyl.json")]:
            v = GeneVocab.from_file(model_dir / fn)
            for s in special_tokens:
                if s not in v:
                    v.append_token(s)
            self.vocab[mod] = v
            enc = PerformerModel(
                ntoken=len(v),
                d_model=args["layer_size"],
                nhead=args["nhead"],
                d_hid=args["layer_size"],
                nlayers=args["nlayers"],
                vocab=v,
                pad_token=args["pad_token"],
                pad_value=args["pad_value"],
                n_input_bins=args["n_bins"] + 2,
                cell_emb_style="cls",
                input_emb_style="category",
                dropout=0.2,
                feature_redraw_interval=None,
                auto_check_redraw=False,
            )
            enc.load_state_dict(ckpt["encoder_dict"][mod], strict=True)
            self.encoder_dict[mod] = enc

        vocab_mod = dict(args.get("modality_dict", {"RNA": 0, "Protein": 1, "METHYL": 2, "TEXT": 3}))
        vocab_mod[args["pad_token"]] = 4
        self.fusion_model = OmniFusionBlock(
            args["num_modalities"], 0, 4,
            args["layer_size"], args["num_layers_fus"],
            args["num_experts"], args["num_routers"],
            args["top_k"], args["nhead"],
            0.2, vocab_mod=vocab_mod, device=torch.device("cpu"),
        )
        self.fusion_model.load_state_dict(ckpt["fusion_model"], strict=True)

        self.missing_embeds_dict = nn.ParameterDict()
        for mod, idx in args.get("modality_dict", {"RNA": 0, "Protein": 1, "METHYL": 2, "TEXT": 3}).items():
            full = ckpt["missing_embeds"][mod]
            if full.ndim == 4:
                self.missing_embeds_dict[mod] = nn.Parameter(full[:, idx].clone())
            else:
                self.missing_embeds_dict[mod] = nn.Parameter(full.clone())

        self.requires_grad_(False)
        self.eval()


def load_omix_t_backbone(model_dir: Path = MODEL_DIR, ckpt_name: str = CHECKPOINT_NAME) -> OMIXTBackbone:
    return OMIXTBackbone(model_dir=model_dir, ckpt_name=ckpt_name)


def init_text(model_dir: Path = MODEL_DIR, ckpt_name: str = CHECKPOINT_NAME, youtu_dir: Path = YOUTU_DIR):
    """Load the pretrained O-MIX_T LoRA text encoder and tokenizer for label-independent caching."""
    args = json.loads((model_dir / "args.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(youtu_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_text = TrainableTextEncoder(
        model_name_or_path=str(youtu_dir),
        output_dim=args["layer_size"],
        dropout=0.0,
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=args.get("lora_rank", 16),
        lora_alpha=args.get("lora_alpha", 32),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        modules_to_save=["projection"],
    )
    text_enc = get_peft_model(base_text, lora_cfg)
    ckpt = torch.load(model_dir / ckpt_name, map_location="cpu")
    text_enc.load_state_dict(ckpt["encoder_dict"]["TEXT"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_enc = text_enc.to(device).eval()
    text_enc.requires_grad_(False)
    return tokenizer, text_enc
