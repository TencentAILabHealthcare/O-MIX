# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Rebuild baseline-only TransNEO inputs (excluding post-treatment outcomes and
# PAM50 labels from textual profiles) and freeze 5-outer x 3-inner patient-level
# nested splits before training.

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from backbone_utils import DATA_DIR, MODEL_DIR, OUT, REPO_ROOT

SUBTYPES = ["Basal", "Her2", "LumA", "LumB", "Normal"]
CLIN_FIELDS = {
    "Age": "Age at diagnosis",
    "T.stage": "Tumour size",
    "LN.status.at.diagnosis": "Lymph node involvement",
    "Histology": "Histological subtype",
    "Grade.pre.NAT": "Histological grade",
    "ER.status": "ER status",
    "HER2.status": "HER2 status",
}
TREATMENT_DESCRIPTIONS = {
    0: "The patient is scheduled to receive taxane-based neoadjuvant chemotherapy (T).",
    1: "The patient is scheduled to receive taxane plus anti-HER2 neoadjuvant therapy (T + H).",
    2: "The patient is scheduled to receive anthracycline plus anti-HER2 neoadjuvant therapy (A + H).",
    3: "The patient is scheduled to receive taxane plus anti-HER2 followed by anthracycline therapy (T + H -> A).",
    4: "The patient is scheduled to receive sequential taxane followed by anthracycline chemotherapy (T -> A).",
    5: "The patient is scheduled to receive sequential anthracycline followed by taxane plus anti-HER2 therapy (A -> T + H).",
    6: "The patient is scheduled to receive sequential anthracycline followed by taxane chemotherapy (A -> T).",
}


def main():
    clinical_path = DATA_DIR / "Supplementary Tables.xlsx"
    counts_path = DATA_DIR / "transneo-diagnosis-RNAseq-rawcounts.tsv"
    pathology_path = DATA_DIR / "transneo-diagnosis-DigPathology.tsv.gz"
    mutation_path = DATA_DIR / "NewData_Binary_Matrix.csv"
    regimen_path = DATA_DIR / "regimen_labels.csv"
    lengths_path = REPO_ROOT / "data/gene_name_mapping/hg19_merge_genelength_pc.csv"
    vocab_path = MODEL_DIR / "vocab_rna.json"

    clinical_data = pd.read_excel(clinical_path).set_index("Donor.ID")
    regimen_df = pd.read_csv(regimen_path).set_index("Sample_ID")
    ids = regimen_df.index.intersection(clinical_data.index).sort_values()
    clinical_data = clinical_data.loc[ids]

    y = clinical_data["pCR.RD"].map({"pCR": 1, "RD": 0})
    pam = clinical_data["PAM50"].map(dict(zip(SUBTYPES, range(len(SUBTYPES)))))
    valid = y.notna() & pam.notna()
    ids = ids[valid]
    clinical_data, y, pam = clinical_data.loc[ids], y.loc[ids].astype(int), pam.loc[ids].astype(int)

    # Construct strictly baseline-only clinical text (excluding pCR/RD/RCB and PAM50)
    profile = clinical_data[list(CLIN_FIELDS)].rename(columns=CLIN_FIELDS)
    if pathology_path.exists():
        patho = pd.read_csv(pathology_path, sep="\t").set_index("Trial.ID")
        if "median_lymph_KDE_knn_50" in patho.columns:
            profile = profile.join(patho[["median_lymph_KDE_knn_50"]])

    mut = pd.read_csv(mutation_path, index_col=0) if mutation_path.exists() else pd.DataFrame()
    rows = []
    for sid, row in profile.iterrows():
        fields = [f"{k}: {v}" for k, v in row.items() if pd.notna(v)]
        if not mut.empty and sid in mut.index:
            mutated = mut.columns[mut.loc[sid].eq(1)].tolist()
            fields.append("Gene mutations: " + (", ".join(mutated) if mutated else "none detected"))
        regimen = int(regimen_df.loc[sid, "Original_Treatment_ID"])
        rows.append(
            dict(
                id=sid,
                pcr=int(y.loc[sid]),
                pam50=int(pam.loc[sid]),
                regimen=regimen,
                profile=". ".join(fields) + ".",
                condition=TREATMENT_DESCRIPTIONS[regimen],
            )
        )

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(OUT / "cohort.json", orient="records", indent=2)

    # Convert raw gene counts to log2(TPM + 1) aligned to the O-MIX RNA vocabulary
    counts = pd.read_csv(counts_path, sep="\t", index_col=0)
    ref = pd.read_csv(lengths_path)
    ref.index = ref["gene_id"].str.split(".").str[0]
    ref = ref.loc[~ref.index.duplicated()]
    vocab_genes = [g for g in json.loads(vocab_path.read_text()) if not g.startswith("<")]

    aligned = counts.join(ref[["gene_name", "length"]], how="inner")
    aligned = aligned[aligned["gene_name"].isin(vocab_genes)]
    rpk = aligned[counts.columns].div(aligned["length"] / 1000.0, axis=0)
    keep = (
        aligned.assign(ens=aligned.index)
        .sort_values(["gene_name", "length", "ens"], ascending=[True, False, True])
        .drop_duplicates("gene_name")
    )
    rpk = rpk.loc[keep.index]
    rpk.index = keep["gene_name"]
    expr = np.log2(1.0 + rpk[ids].div(rpk[ids].sum(axis=0), axis=1) * 1e6).T.reindex(columns=vocab_genes, fill_value=0.0)
    np.savez_compressed(OUT / "expression.npz", ids=np.array(ids.tolist()), genes=np.array(vocab_genes), x=expr.values.astype("float32"))

    # Create patient-level 5-outer x 3-inner stratified nested CV splits
    outer_strata = (pam.astype(str) + "_" + y.astype(str))
    rare_outer = outer_strata.map(outer_strata.value_counts()) < 5
    outer_strata.loc[rare_outer] = pam.astype(str).loc[rare_outer]
    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    splits = []
    id_list = ids.tolist()
    for fold_idx, (tr_pos, te_pos) in enumerate(outer_skf.split(id_list, outer_strata), start=1):
        train_ids = sorted(id_list[i] for i in tr_pos)
        test_ids = sorted(id_list[i] for i in te_pos)
        assert set(train_ids).isdisjoint(test_ids)

        inner_strata = (pam.astype(str) + "_" + y.astype(str)).loc[train_ids]
        rare_inner = inner_strata.map(inner_strata.value_counts()) < 3
        inner_strata.loc[rare_inner] = "rare"
        if (inner_strata.value_counts() < 3).any():
            inner_strata = pam.loc[train_ids]
        inner_folds = []
        for a, b in StratifiedKFold(n_splits=3, shuffle=True, random_state=5010 + fold_idx).split(train_ids, inner_strata):
            inner_folds.append(dict(train=[train_ids[i] for i in a], validation=[train_ids[i] for i in b]))
        splits.append(dict(fold=fold_idx, train=train_ids, test=test_ids, inner=inner_folds))

    (OUT / "splits.json").write_text(json.dumps(splits, indent=2))
    print(f"Prepared {len(ids)} TransNEO patients and {len(keep)} mapped RNA genes in {OUT}")


if __name__ == "__main__":
    main()
