# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Treatment-response prediction and multi-task PAM50/pCR modeling on the
# TransNEO neoadjuvant cohort.

import argparse
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from torch import nn

from backbone_utils import COMB, OUT, load_omix_t_backbone, save

ARMS = ("RT_single", "R_multi", "RT_multi")
CANDIDATES = (2, 4, 8, 12)
RF_DEPTHS = (3, 5, 8)
NAMES = ("Basal", "Her2", "LumA", "LumB", "Normal")


def read_design():
    df = pd.read_json(OUT / "cohort.json", orient="records").set_index("id")
    folds = json.loads((OUT / "splits.json").read_text())
    assert df.index.is_unique
    tests = []
    for f in folds:
        a, b = set(f["train"]), set(f["test"])
        tests.extend(b)
        assert not (a & b) and (a | b) == set(df.index)
        val = []
        for inner in f["inner"]:
            i, j = set(inner["train"]), set(inner["validation"])
            val.extend(j)
            assert not (i & j) and (i | j) == a
        assert sorted(val) == sorted(a)
    assert sorted(tests) == sorted(df.index)
    return df, folds


def rf_fit(df, train, test, depth):
    cats = df[["pam50", "regimen"]].astype(str)
    enc = OneHotEncoder(handle_unknown="ignore")
    x = enc.fit_transform(cats.loc[train])
    rf = RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=42, class_weight="balanced", n_jobs=1)
    rf.fit(x, df.loc[train, "pcr"])
    return rf.predict_proba(enc.transform(cats.loc[test]))[:, 1], dict(zip(enc.get_feature_names_out(), rf.feature_importances_))


def random_forest():
    df, folds = read_design()
    records, feature, details = [], [], []
    for f in folds:
        history = []
        for inner in f["inner"]:
            history.append([roc_auc_score(df.loc[inner["validation"], "pcr"], rf_fit(df, inner["train"], inner["validation"], d)[0]) for d in RF_DEPTHS])
        depth = RF_DEPTHS[int(np.argmax(np.mean(history, axis=0)))]
        test = f["test"]
        pred, importance = rf_fit(df, f["train"], test, depth)
        records.extend(dict(id=s, fold=f["fold"], pcr_prob=float(p)) for s, p in zip(test, pred))
        feature.extend(dict(fold=f["fold"], feature=s, importance=v) for s, v in importance.items())
        details.append(dict(fold=f["fold"], depth=depth, candidates=RF_DEPTHS, inner_pcr_auc=history))
    pd.DataFrame(records).to_csv(OUT / "rf_predictions.csv", index=False)
    pd.DataFrame(feature).to_csv(OUT / "rf_feature_importance.csv", index=False)
    (OUT / "rf_selection.json").write_text(json.dumps(details, indent=2))


class Predictor(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        self.use_profile = arm.startswith("RT")
        self.multi = arm.endswith("multi")
        self.combination = COMB["RT" if self.use_profile else "R"]
        self.fusion = copy.deepcopy(base.fusion_model).requires_grad_(False)
        self.fusion.adapters.requires_grad_(True)
        self.register_buffer(
            "missing",
            torch.stack([base.missing_embeds_dict[m][self.combination, 0].detach().clone() for m in ["RNA", "Protein", "METHYL", "TEXT"]]),
        )
        self.condition = nn.Sequential(
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 512), nn.LayerNorm(512)
        )

        def head(dim, outputs):
            return nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, outputs))

        self.pcr = head(2560, 1)
        if self.multi:
            self.pam = head(2048, 5)

    def forward(self, rna, profile, condition):
        n = len(rna)
        inputs = [rna, self.missing[1].expand(n, -1), self.missing[2].expand(n, -1), profile if self.use_profile else self.missing[3].expand(n, -1)]
        h = [self.fusion.run_adapter(m, v[:, None, :]) for m, v in zip(["RNA", "Protein", "METHYL", "TEXT"], inputs)]
        c = torch.full((n,), self.combination, device=rna.device, dtype=torch.long)
        mod = torch.arange(4, device=rna.device).expand(n, 4)
        z = self.fusion(*h, expert_indices=c, mod_types=mod, return_cell_embedding=True, training=False)
        self.fusion.gate_loss()
        return self.pcr(torch.cat([z, self.condition(condition)], dim=1)).flatten(), self.pam(z) if self.multi else None


def set_mode(m, train):
    m.train(train)
    # Preserve the frozen gate inference path and frozen fusion blocks; train only adapters and heads.
    m.fusion.eval()
    m.fusion.adapters.train(train)


def initial(base, arm, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return Predictor(base, arm).to(device)


def load_inputs(df, device):
    a = torch.load(OUT / "rna.pt", weights_only=True)
    b = torch.load(OUT / "text.pt", weights_only=True)
    assert a["ids"] == b["ids"] == list(df.index) and a["encoder_batch_size"] == 1
    return tuple(
        t.to(device)
        for t in (
            a["rna"],
            b["profile"],
            b["condition"],
            torch.as_tensor(df.pcr.values, dtype=torch.float32),
            torch.as_tensor(df.pam50.values, dtype=torch.long),
        )
    )


def predict(net, inputs, ix):
    set_mode(net, False)
    with torch.no_grad():
        raw, pam = net(*(x[ix] for x in inputs[:3]))
        return raw.sigmoid().cpu().numpy(), pam.softmax(dim=1).cpu().numpy() if pam is not None else None


def fit(net, inputs, tr, epochs, device, validation=None):
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0, device=device))
    history = []
    for epoch in range(1, epochs + 1):
        set_mode(net, True)
        order = tr[torch.randperm(len(tr), device=tr.device)]
        for idx in order.split(16):
            raw, pam = net(*(x[idx] for x in inputs[:3]))
            loss = bce(raw, inputs[3][idx])
            if pam is not None:
                loss = loss + nn.functional.cross_entropy(pam, inputs[4][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if validation is not None and epoch in CANDIDATES:
            p, _ = predict(net, inputs, validation)
            history.append(float(roc_auc_score(inputs[3][validation].cpu().numpy(), p)))
    return history


def run_net(only=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_omix_t_backbone()
    df, folds = read_design()
    inputs = load_inputs(df, device)

    def indices(ids):
        ix = df.index.get_indexer(ids)
        assert (ix >= 0).all()
        return torch.as_tensor(ix, device=device)

    for f in folds:
        for arm in ARMS:
            if only and arm != only:
                continue
            prefix = OUT / f"fold{f['fold']}_{arm}"
            history = []
            for j, inner in enumerate(f["inner"]):
                net = initial(base, arm, 1000 * f["fold"] + j + 1, device)
                history.append(fit(net, inputs, indices(inner["train"]), max(CANDIDATES), device, indices(inner["validation"])))
                del net
            epochs = CANDIDATES[int(np.argmax(np.mean(history, axis=0)))]
            net = initial(base, arm, 1000 * f["fold"] + 100, device)
            fit(net, inputs, indices(f["train"]), epochs, device)

            independent = [predict(net, inputs, indices([sid])) for sid in f["test"]]
            p = np.concatenate([item[0] for item in independent])
            q = np.concatenate([item[1] for item in independent]) if net.multi else None
            frame = pd.DataFrame(dict(id=f["test"], fold=f["fold"], pcr_prob=p))
            if q is not None:
                for j, name in enumerate(NAMES):
                    frame["prob_" + name] = q[:, j]
            frame.to_csv(prefix.with_suffix(".csv"), index=False, float_format="%.10g")
            state = {n: v.detach().cpu() for n, v in net.named_parameters() if v.requires_grad}
            save(prefix.with_suffix(".pt"), state)
            doc = dict(
                arm=arm,
                fold=f["fold"],
                candidate_epochs=CANDIDATES,
                inner_pcr_auc=history,
                refit_epochs=epochs,
                tuned_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
            )
            prefix.with_suffix(".json").write_text(json.dumps(doc, indent=2))
            print(arm, f["fold"], "refit epoch", epochs, flush=True)
            del net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("rf", "net"))
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    if args.mode == "rf":
        random_forest()
    else:
        run_net(args.arm)
