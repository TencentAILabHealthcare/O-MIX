# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Aggregate outer-fold and pooled out-of-fold AUROC metrics for TransNEO
# treatment-response prediction.

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backbone_utils import OUT
from fit import ARMS, NAMES, read_design


def main():
    d, folds = read_design()
    rows, all_predictions = [], []
    for arm in ["RF", *ARMS]:
        if arm == "RF":
            pred = pd.read_csv(OUT / "rf_predictions.csv")
        else:
            pred = pd.concat([pd.read_csv(OUT / f"fold{f['fold']}_{arm}.csv") for f in folds])
        assert sorted(pred.id) == sorted(d.index)
        t = d[["pcr", "pam50", "regimen"]].join(pred.set_index("id"), how="inner")
        t["arm"] = arm
        cols = ["prob_" + n for n in NAMES]
        for fold in [*range(1, 6), "pooled"]:
            data = t if fold == "pooled" else t.loc[t.fold == fold]
            rows.append(dict(arm=arm, target="pCR", fold=fold, n=len(data), auc=roc_auc_score(data.pcr, data.pcr_prob)))
            if arm.endswith("multi"):
                rows.append(
                    dict(
                        arm=arm,
                        target="PAM50",
                        fold=fold,
                        n=len(data),
                        auc=roc_auc_score(data.pam50, data[cols], multi_class="ovr", average="macro", labels=list(range(5))),
                    )
                )
        all_predictions.append(t.reset_index())

    details = pd.DataFrame(rows)
    details.to_csv(OUT / "fold_auc.csv", index=False)
    fold_results = details.loc[details.fold != "pooled"].groupby(["arm", "target"]).auc
    summary = (
        fold_results.agg(["mean", "std"])
        .join(details.loc[details.fold == "pooled"].set_index(["arm", "target"]).auc.rename("pooled_oof_auc"))
        .reset_index()
    )
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(OUT / "out_of_fold_predictions.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
