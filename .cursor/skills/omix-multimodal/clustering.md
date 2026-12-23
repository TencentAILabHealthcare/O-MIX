# Clustering and visualization

Goal: take pretrained O-MIX embeddings (or raw omics matrices) and visualize
how well they separate pan-cancer types. The output is a t-SNE / UMAP plot
plus three quality metrics: **ARI, NMI, Silhouette**.

Scripts live in `code/clustering/`. Four multi-seed scripts in total, one per modality/representation:

| Modality | Multi-seed script (5 seeds) |
|---|---|
| RNA | `clustering_visualization_RNA_multirun.py` |
| Protein | `clustering_visualization_Protein_multirun.py` |
| Methylation | `clustering_visualization_methylation_multirun.py` |
| O-MIX-O (fused) | `clustering_visualization_OMIX_O_multirun.py` |

There is no `OMIX_T` clustering script — text-only modality is not a
clustering target on its own.

## Multi-seed evaluation

Each `*_multirun.py` script extracts pretrained embeddings once (eval mode
is deterministic), then runs Leiden clustering and t-SNE across 5 random
seeds (`SEEDS = [100, 101, 102, 103, 104]`), reporting ARI and NMI as
mean ± std and saving per-seed metrics alongside the figures.

## Common knobs (any script)

Open the top of any clustering script — they all share the same config block:

```python
LOAD_MODEL_PATH = "../pretrain/save/omix_o_pretrain"
DATA_ROOT_DIR   = "../../data/GDAC"
DISEASE_NAME_LIST = ['ACC', 'BLCA', 'BRCA', ...]   # 30 TCGA types
gpu_index = 0
BATCH_SIZE = 4
cell_emb_style = "cls"
```

Override before launching if the user has different paths or only wants
a subset of cancer types.

## Launch

```bash
conda activate omix
cd code/clustering

PYTHONPATH=../ python clustering_visualization_OMIX_O_multirun.py
PYTHONPATH=../ python clustering_visualization_RNA_multirun.py
```

The script will:

1. Load the Stage-II checkpoint and per-modality vocabs.
2. Tokenize and encode all samples from `DATA_ROOT_DIR/<cancer>/`.
3. Compute neighbors + Leiden clusters with `scanpy`.
4. Compute ARI / NMI / Silhouette against the true `pancancer_type` label.
5. Save a t-SNE PNG and print the metrics.

## What the script saves

- Per-seed t-SNE plots (`tsne_*_by_cancer_type_*.png`, `tsne_*_by_leiden_*.png`)
  and a CSV summary of per-seed ARI / NMI metrics (plus mean ± std on stdout).

Outputs are written into `code/clustering/save_figs/` by default.

## Comparison baseline (PCA + Leiden on raw data)

Each script **defines** a helper `run_raw_data_analysis(adata_raw)` that
clusters the raw RNA / Protein / Methyl matrix via PCA + Leiden (no O-MIX
embedding). It is **not** called from `main()` by default — the function
sits in the script as an opt-in. To produce the apples-to-apples comparison
"O-MIX embedding vs. classical PCA":

1. Load the per-modality `AnnData` you want to compare.
2. Make a copy: `adata_raw = adata.copy()`.
3. Add `adata_raw.obs['pancancer_type']` if not already present.
4. Call `run_raw_data_analysis(adata_raw)` manually before or after the
   O-MIX section.

The function prints `ARI / NMI / silhouette` for the raw baseline and saves
a `tsne_raw_by_cancer_type_*.png` plot.

## Gotchas

1. **t-SNE not UMAP by default.** The shipped scripts use `sc.tl.tsne`. To
   switch to UMAP, replace with `sc.tl.umap` and `sc.pl.umap`. Metrics are
   identical because they are computed on the neighbor graph, not the 2D
   embedding.
2. **Silhouette can be expensive** on > 5,000 samples (O(n²)). If the user
   sees the script hang at the "computing silhouette" step, they should
   either subsample or set `silhouette_score(..., sample_size=2000)`.
3. **`pancancer_type` label must exist in `adata.obs`.** The TCGA `.h5ad`
   files in `data/GDAC/<cancer>/` set this automatically. If a user supplies
   their own AnnData they must add the label column before launching.
4. **GPU memory is the bottleneck**, not the clustering step. Encoding 30
   cancers × ~500 samples × 3 modalities at `BATCH_SIZE=4` fits on a single
   24 GB card; lower batch size for smaller cards.

## Linking back

Once a user has a clean cluster plot, they typically move to one of:
- `retrieval.md` → "now check whether nearest neighbors are the same cancer"
- `biomarker.md` → "now extract the genes that drive the separation"
- `finetune.md` § 1 → "now actually train a classifier on top"
