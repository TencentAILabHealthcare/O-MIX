# Cross-modal retrieval and zero-shot classification

The human-disease evaluation pipelines live under `code/crossmodal_retrieval/`.
All of them use the Stage-II text-aligned checkpoint (`omix_t_pretrain/`) and
the `data/cellwhisper/human_disease/` cohort (#10 in `README.md`).

## Pipeline overview

| Pipeline | Goal | Scripts | Checkpoint |
|---|---|---|---|
| **Human-disease zero-shot** | Given a clinical query about a disease, retrieve the most similar patient and predict the disease label without training. | `humandisease_retrieval_evaluation.py`, `humandisease_zeroshot_classification.py` | `omix_t_pretrain` **required** (needs text encoder) |
| **OMIM ↔ GSVA baseline** | Compare the learned embedding's disease–gene alignment to a classical GSVA baseline on OMIM. | `omim_save_embedding.py` → `omim_gsva_comparison.py` | `omix_t_pretrain` |

## §1 Human-disease zero-shot retrieval & classification

There are **three** different scripts here, with subtly different inputs and
outputs. Pick the one that matches the user's actual question.

### §1a — `omim_save_embedding.py` (text → omics retrieval)

Encodes OMIM disease names through O-MIX-T's text encoder, then computes a
similarity matrix against all stored patient omics embeddings.

**Important**: the text input is a **hardcoded template**, not a free-form
OMIM description. L361–362 of `omim_save_embedding.py`:

```python
disease_names = list(omim_gene_sets.keys())   # from OMIM_gene_score.json
for d in disease_names:
    p = f"- Patient diagnosed with {d}."
```

So the model sees `"- Patient diagnosed with breast cancer."`, not the
full OMIM text entry. If the user wants long descriptions, they must edit
the prompt construction loop themselves.

Outputs:
- `sim_matrix.csv` — diseases × samples CSLS similarity table.
- `adata_text_emb.h5ad` — cached text embeddings keyed by `disease_names`.

Per-sample predicted disease = `argmax` along the rows.

Required: `omix_t_pretrain` checkpoint + `omix/Youtu_embedding/`.
Input data: `data/cellwhisper/human_disease/OMIM_gene_score.json`.

### §1b — `humandisease_zeroshot_classification.py` (RNA → class-prompt)

Different direction from §1a. Encodes **RNA embeddings of patients** against
a set of **class-name prompts**, and reports classification metrics.

- Reads `adata.obs[<label_col>]` (e.g. disease type) as the ground truth.
- Builds one prompt per class, encodes via the text encoder.
- For each patient, picks the class whose prompt is most similar.

Metrics printed: **accuracy, macro AUROC**. Outputs: similarity CSV plus an
annotated `.h5ad` with predicted labels.

Note: this script is RNA-only — it does not consume Protein / Methyl.

### §1c — `humandisease_retrieval_evaluation.py` (text-RNA zero-shot retrieval)

Uses pre-generated **biomedical narratives** (one per sample) and randomly draws 100 matched text-RNA pairs without replacement (configurable via `SELECT_STRATEGY = "Random"` or `"Kmeans"`) to compute **Recall@K** retrieval metrics. Not the right script for "OMIM description as query"; reserve it for narrative-based retrieval benchmarks.

### How to launch any of the three

```bash
cd code/crossmodal_retrieval
PYTHONPATH=../ python omim_save_embedding.py            # §1a, must run first before §2 GSVA comparison
PYTHONPATH=../ python humandisease_zeroshot_classification.py
PYTHONPATH=../ python humandisease_retrieval_evaluation.py
```

All three require: `omix_t_pretrain` + `omix/Youtu_embedding/` + `peft`.
**`peft` is referenced by the project but is NOT pinned in
`requirements.txt`** — install separately if missing.

## §2 OMIM vs GSVA baseline

Used in the manuscript to demonstrate that the O-MIX-learned embedding
beats classical GSVA-style enrichment on disease–gene retrieval.

```bash
cd code/crossmodal_retrieval
PYTHONPATH=../ python omim_save_embedding.py   # if not already done
PYTHONPATH=../ python omim_gsva_comparison.py
```

`omim_gsva_comparison.py` expects `data/cellwhisper/human_disease/gsva.parquet`
(included in the Zenodo human-disease bundle #10).

## Gotchas

1. **`encoder_dict['TEXT']` requires `omix/Youtu_embedding/`** to be present
   on disk. If the user only has the bare `omix_t_pretrain/` checkpoint
   without the Youtu submodule, model loading will fail loudly.
2. **PEFT key mismatches** between the saved checkpoint and the freshly
   built LoRA modules — handled by `clean_and_fix_keys(...)` inside
   `omim_save_embedding.py` and `humandisease_retrieval_evaluation.py`.
3. **Output directory**: outputs are written to
   `data/cellwhisper/human_disease/outputs/` by default; change `OUTPUT_DIR` /
   `save_dir` if running on a read-only mount.

## When the user only wants embeddings (not retrieval metrics)

Redirect them to `embedding.md` for a minimal patient-embedding extraction
template.
