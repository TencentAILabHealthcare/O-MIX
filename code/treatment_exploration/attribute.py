# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Held-out first-order RNA expression gene attribution for each refitted
# TransNEO nested-CV predictor.

import argparse
import json

import numpy as np
import pandas as pd
import torch

from backbone_utils import MODEL_DIR, OUT, load_omix_t_backbone
from fit import ARMS, NAMES, Predictor, load_inputs, read_design, set_mode

TARGETS = ["RT_single_pCR", "R_multi_pCR", "R_multi_PAM50", "RT_multi_pCR", "RT_multi_PAM50"]


def refits(base, fold, device):
    nets = {}
    for arm in ARMS:
        net = Predictor(base, arm)
        weights = torch.load(OUT / f"fold{fold}_{arm}.pt", weights_only=True, map_location="cpu")
        assert set(weights) == {n for n, p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(weights, strict=False)
        net = net.requires_grad_(False).eval().to(device)
        set_mode(net, False)
        saved = pd.read_csv(OUT / f"fold{fold}_{arm}.csv").set_index("id")
        nets[arm] = (net, saved)
    return nets


def run_fold(fold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, folds = read_design()
    f = folds[fold - 1]
    base = load_omix_t_backbone()
    encoder = base.encoder_dict["RNA"].eval().to(device)
    nets = refits(base, fold, device)
    inputs = load_inputs(df, device)
    t = torch.load(OUT / "tokens.pt", weights_only=True)
    assert t["ids"] == list(df.index)

    vocab = json.loads((MODEL_DIR / "vocab_rna.json").read_text())
    symbols = np.asarray([name for name, _ in sorted(vocab.items(), key=lambda kv: kv[1])])
    pad, cls = vocab["<pad>"], vocab["<cls>"]

    totals = np.zeros((len(f["test"]), len(TARGETS), len(symbols)), dtype="float32")
    observed = np.zeros((len(f["test"]), len(symbols)), dtype=bool)
    for j, sid in enumerate(f["test"]):
        i = df.index.get_loc(sid)
        g = t["g"][i:i + 1].to(device)
        v = t["v"][i:i + 1].to(device)
        live = g.ne(pad) & g.ne(cls)
        pos = torch.nonzero(live[0]).flatten()
        gene_ids = g[0, pos].cpu().numpy()

        with torch.no_grad():
            normal = encoder.value_encoder(v).detach()
            delta = (normal - encoder.value_encoder(torch.zeros_like(v))).detach()
        active = normal.requires_grad_()
        hook = encoder.value_encoder.register_forward_hook(lambda _m, _args, _result: active)
        try:
            h = encoder(src=g, values=v, src_key_padding_mask=g.eq(pad), return_seq_embedding=True)[0][:, 0, :]
        finally:
            hook.remove()

        outputs = []
        for arm, (net, _saved) in nets.items():
            p, q = net(h, inputs[1][i:i + 1], inputs[2][i:i + 1])
            outputs.append(p[0])
            if q is not None:
                outputs.append(q[0, q.argmax(1).item()])
        observed[j, gene_ids] = True
        for k, target in enumerate(outputs):
            (grad,) = torch.autograd.grad(target, active, retain_graph=k < len(outputs) - 1)
            scores = (grad[0, pos] * delta[0, pos]).sum(-1).detach().cpu().numpy()
            totals[j, k, gene_ids] = scores
        if (j + 1) % 5 == 0:
            print("Attributed fold", fold, j + 1, "/", len(f["test"]), flush=True)

    path = OUT / f"fold{fold}_attributions.npz"
    np.savez_compressed(path, ids=np.array(f["test"]), scores=totals, observed=observed, symbols=symbols, targets=np.array(TARGETS))


def aggregate():
    df, folds = read_design()
    subjects, data, seen, fs = [], [], [], []
    for f in folds:
        with np.load(OUT / f"fold{f['fold']}_attributions.npz") as z:
            symbols = z["symbols"].copy()
            subjects.extend(f["test"])
            data.append(z["scores"])
            seen.append(z["observed"])
            fs.extend([f["fold"]] * len(f["test"]))
    scores = np.concatenate(data)
    observed = np.concatenate(seen)
    fs = np.array(fs)
    meta = df.loc[subjects]
    groups = {
        "all": np.ones(len(meta), dtype=bool),
        "Basal_T_to_A_pCR": ((meta.pam50 == 0) & (meta.regimen == 4) & (meta.pcr == 1)).to_numpy(),
        "Basal_T_to_A_RD": ((meta.pam50 == 0) & (meta.regimen == 4) & (meta.pcr == 0)).to_numpy(),
    }
    results = []
    for group, which in groups.items():
        for k, target in enumerate(TARGETS):
            if group != "all" and target != "RT_multi_pCR":
                continue
            abs_scores = np.abs(scores[which, k])
            denom = which.sum()
            count = observed[which].sum(0)
            summary = pd.DataFrame(
                dict(
                    gene=symbols,
                    mean_abs_score=abs_scores.mean(0),
                    mean_signed_score=scores[which, k].mean(0),
                    patients_with_token=count,
                    group_n=denom,
                )
            )
            summary = summary.loc[(count > 0) & (summary.mean_abs_score > 0) & (~summary.gene.str.startswith("<"))]
            summary = summary.sort_values(["mean_abs_score", "gene"], ascending=[False, True]).head(100).copy()
            for fold in range(1, 6):
                mask = which & (fs == fold)
                by_gene = pd.Series(np.abs(scores[mask, k]).mean(0), index=symbols) if mask.any() else pd.Series(dtype=float)
                summary[f"fold{fold}_mean_abs"] = summary.gene.map(by_gene)
            summary.insert(0, "rank", np.arange(1, len(summary) + 1))
            summary.insert(0, "target", target)
            summary.insert(0, "group", group)
            results.append(summary)
    pd.concat(results).to_csv(OUT / "gene_top100.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, choices=range(1, 6))
    args = p.parse_args()
    if args.fold:
        run_fold(args.fold)
    else:
        aggregate()
