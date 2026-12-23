# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Cache label-independent frozen O-MIX_T RNA and biomedical text representations
# for the TransNEO neoadjuvant breast cancer cohort.

import argparse
import json

import anndata
import numpy as np
import pandas as pd
import torch

from backbone_utils import MODEL_DIR, OUT, init_text, load_omix_t_backbone, save
from omix.preprocess_bulk import Preprocessor
from omix.tokenizer import tokenize_and_pad_batch


@torch.inference_mode()
def text_cache(records):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = init_text()
    all_text = [r[k] for k in ["profile", "condition"] for r in records]
    unique = list(dict.fromkeys(all_text))
    vectors = {}
    for i in range(0, len(unique), 4):
        texts = unique[i:i + 4]
        batch = tok(texts, padding="max_length", truncation=True, max_length=1024, return_tensors="pt").to(device)
        z = model(batch.input_ids, batch.attention_mask)[0].reshape(len(texts), 512)
        assert torch.isfinite(z).all()
        vectors.update(zip(texts, z.float().cpu()))
    save(
        OUT / "text.pt",
        dict(
            ids=[r["id"] for r in records],
            **{k: torch.stack([vectors[r[k]] for r in records]) for k in ["profile", "condition"]},
        ),
    )


@torch.inference_mode()
def rna_cache(records):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_omix_t_backbone()
    enc = model.encoder_dict["RNA"].to(device).eval()
    vocab = model.vocab["RNA"]

    with np.load(OUT / "expression.npz") as data:
        assert [r["id"] for r in records] == data["ids"].tolist()
        gene_names = data["genes"].tolist()
        ad = anndata.AnnData(pd.DataFrame(data["x"], index=data["ids"].tolist(), columns=gene_names))

    np.random.seed(42)
    Preprocessor(
        use_key="X",
        filter_gene_by_counts=False,
        filter_cell_by_counts=False,
        normalize_total=False,
        log1p=False,
        binning=51,
        result_binned_key="X_binned",
        repair=False,
    )(ad)
    z = tokenize_and_pad_batch(
        ad.layers["X_binned"],
        np.array(vocab(gene_names)),
        max_len=19206,
        vocab=vocab,
        pad_token="<pad>",
        pad_value=51,
        append_cls=True,
        include_zero_gene=False,
    )
    g = z["genes"].long()
    v = z["values"]
    ids = [r["id"] for r in records]
    save(OUT / "tokens.pt", dict(ids=ids, g=g, v=v))

    rna = []
    for k in range(len(ids)):
        gg = g[k:k + 1].to(device)
        vv = v[k:k + 1].to(device)
        h = enc(src=gg, values=vv, src_key_padding_mask=gg.eq(vocab["<pad>"]), return_seq_embedding=True)[0][:, 0, :]
        assert torch.isfinite(h).all()
        rna.append(h.float().cpu())
    save(OUT / "rna.pt", dict(ids=ids, rna=torch.cat(rna), encoder_batch_size=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["text", "rna"])
    args = parser.parse_args()
    records = json.loads((OUT / "cohort.json").read_text())
    (text_cache if args.part == "text" else rna_cache)(records)
    print(f"Cached {args.part} representations to {OUT}", flush=True)
