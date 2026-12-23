# O-MIX: Language-grounded multimodal foundation model for multi-omics integration

O-MIX is a language-grounded multimodal foundation model for learning unified representations from RNA, protein, DNA methylation, and LLM-generated textual annotations. The framework is designed for biomedical cohorts in which modalities are heterogeneous and frequently incomplete, and it combines large-scale unimodal pretraining with multimodal alignment under incomplete pairing.

Unlike task-specific multi-omics models trained from scratch for individual downstream applications, O-MIX adopts a two-stage pretraining strategy. In **Stage I**, modality-specific encoders are pretrained on large-scale unimodal omics datasets to capture within-modality biological structure. In **Stage II**, pretrained omics encoders are aligned with textual annotations through an Omni-Fusion block equipped with multimodal mixture-of-experts (MMoE) routing, enabling robust integration across arbitrary modality combinations.

The resulting representations support a broad range of downstream applications, including pan-cancer classification, prognosis modeling, drug response prediction, zero-shot cross-modal retrieval and classification, biomarker analysis, *in silico* treatment-response exploration, and retrieval-augmented clinical summary generation.

![O-MIX overview](github_fig.png)

---

## Highlights

- **Two-stage pretraining.** Stage I performs modality-specific self-supervised pretraining for RNA, protein, and methylation; Stage II performs multimodal alignment and fusion.
- **Flexible multimodal integration.** O-MIX accommodates arbitrary modality combinations through an Omni-Fusion block with MMoE routing.
- **Missing-modality robustness.** Missing inputs are modeled through a learnable embedding pool rather than explicit imputation.
- **Language-grounded representation learning.** Textual annotations synthesized from clinical metadata and mutations are aligned with omics data in a shared embedding space.
- **Generalist downstream utility.** The learned representations support prediction, retrieval, interpretation, and report generation.

---

## Supported applications

### 1. Representation learning and biological discovery
- Embedding clustering
- Zero-shot retrieval
- Zero-shot classification
- Biomarker analysis

### 2. Clinical predictive modeling
- Pan-cancer classification
- Prognosis prediction
- Drug response prediction

### 3. Language-grounded and generative applications
- *In silico* treatment-response exploration (neoadjuvant breast cancer)
- Retrieval-augmented clinical summary generation (PubMed RAG)

---

## Repository structure

```text
code/
├── pretrain/                # Stage I and Stage II pretraining scripts
├── finetune/                # Downstream predictive tasks (TCGA & CCLE)
├── clustering/              # Embedding visualization and clustering analysis
├── crossmodal_retrieval/    # Cross-modal retrieval and zero-shot classification
├── biomarker_analysis/      # Feature attribution and biomarker discovery
├── treatment_exploration/   # TransNEO in silico treatment-response exploration & attribution
├── rag_summary/             # PubMed dense retrieval, reranking & RAG summary generation
├── data_preprocess/         # Metadata preprocessing & textual-annotation generation
└── omix/                    # Core library (models, tokenizer, training utilities)
```

Core model components:

```text
omix/model/model_uni.py      # Single-modality Performer encoder (adapted from scGPT + performer-pytorch)
omix/model/model_multi.py    # Multi-modality encoder (adapted from scGPT + performer-pytorch)
omix/model/moe_module.py     # Multimodal MoE routing (adapted from FastMoE)
omix/model/omni_fusion.py    # Original O-MIX Omni-Fusion block, missing-modality pool & contrastive alignment
omix/Youtu_embedding/        # Text encoder for textual annotations
```

For full file-by-file provenance delineating third-party open-source modules (`scGPT`, `performer-pytorch`, `FastMoE`, `DSBN`) from original O-MIX components, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`NOTICE`](NOTICE).

---

## Conda environments

This project uses two separate conda environments:

| Environment | Python | PyTorch | CUDA | Purpose | Requirements |
|-------------|--------|---------|------|---------|--------------|
| `omix` | 3.10 | 2.3.1+cu121 | 12.1 | Training & evaluation (all scripts except LLM-based annotation generation) | `requirements.txt` |
| `vllm` | 3.10 | 2.9.0+cu128 | 12.8 | vLLM server & textual annotation generation | `requirements_vllm.txt` |

### Install `omix` (training & evaluation)

```bash
conda create -n omix python=3.10
conda activate omix

# Option A: install from requirements
pip install -r requirements.txt

# Option B: manual install (core packages)
pip install torch==2.3.1 torchtext scanpy anndata wandb h5py peft
```

> **FastMoE** (required by `OmniFusionBlock`) is **not** installable via pip and must be built from source against your CUDA / NCCL versions. Please follow the official installation guide:
>
> [https://github.com/laekov/fastmoe/blob/master/doc/installation-guide.md](https://github.com/laekov/fastmoe/blob/master/doc/installation-guide.md)
>
> A minimal (non-distributed) build is typically:
>
> ```bash
> git clone https://github.com/laekov/fastmoe.git
> cd fastmoe && USE_NCCL=0 python setup.py install && cd ..
> ```

### Install `vllm` (textual annotation generation)

```bash
conda create -n vllm python=3.10
conda activate vllm

# Option A: install from requirements
pip install -r requirements_vllm.txt

# Option B: manual install (core packages)
pip install torch==2.9.0
pip install vllm openai transformers
```

Key versions: `torch==2.9.0+cu128`, `vllm==0.13.0`, `transformers==4.57.3`.

### Experiment tracking (WandB)

All pretraining/finetuning scripts use Weights & Biases for metric logging. Before launching training, log in (one-time):

```bash
export WANDB_API_KEY=<your_key>     # or run `wandb login` interactively
```

The scripts read `WANDB_API_KEY` from the environment; no key is hard-coded.

---

## Data acquisition

O-MIX uses public multi-omics resources for downstream evaluation, including pan-cancer cohorts (TCGA via GDAC Firehose), prognosis cohorts, **CCLE** drug response data, a human-diseases retrieval dataset, and a neoadjuvant breast cancer cohort. The Stage I/II **pretraining corpus** is described in the manuscript (*Methods* / *Data availability*) and is **not** distributed with this repository.

Raw and preprocessed evaluation data are **not bundled with this repository** (they exceed GitHub's size limits and have their own data-use agreements). Download the cohorts listed below and place them under the structure expected by the scripts:

```text
data/
├── GDAC/                              # TCGA per-cancer-type omics (ACC, BLCA, BRCA, ...)
├── CCLE2019/preprocessed/             # Drug response data
├── example_input/                     # Tiny samples bundled with the repo
│   ├── raw_metadata.csv               #   3 rows for the preprocessing demo
│   ├── protein_input.csv
│   ├── cpg_matrix.csv
│   └── textual_annotations_example.json   # 5 sample LLM outputs (format reference)
└── gene_name_mapping/                 # Reference vocabularies (gene/probe/protein)
```

A minimal `data/example_input/raw_metadata.csv` is included for the **Data preprocessing** demo below. Downstream cohorts (#8–#10) and pretrained weights (#1–#7) are listed in the tables below. For pretraining data sources and access policies, see the manuscript.

### Required external resources

The following files / weights are **not** shipped with this repository and must be obtained separately. Place each item at the **exact** local path shown below; the code uses these paths directly (no extra configuration needed).

#### A. Model weights (Hugging Face Hub)

All finalized Stage I and Stage II model weights are hosted on Hugging Face Hub ([`myang998/O-MIX`](https://huggingface.co/myang998/O-MIX)):

| # | Resource | Local destination | Download |
|---|---|---|---|
| 1 | **Youtu-Embedding** text encoder (drop the entire HF repo content into this folder) | `code/omix/Youtu_embedding/` | [tencent/Youtu-Embedding (Hugging Face)](https://huggingface.co/tencent/Youtu-Embedding/tree/main) |
| 2 | **DeepSeek-BFT** merged weights (for textual annotation & RAG summary generation) | `code/pretrain/save/deepseek_bft/` | [Hugging Face Hub (`deepseek_bft`)](https://huggingface.co/myang998/O-MIX/tree/main/deepseek_bft) |
| 3 | Stage I — **RNA** pretrain bundle (`model_e15.pt` + `args.json` + `vocab.json`) | `code/pretrain/save/rna_pretrain/` | [Hugging Face Hub (`rna_pretrain`)](https://huggingface.co/myang998/O-MIX/tree/main/rna_pretrain) |
| 4 | Stage I — **Protein** pretrain bundle (`model_e5.pt` + `args.json` + `vocab.json`) | `code/pretrain/save/protein_pretrain/` | [Hugging Face Hub (`protein_pretrain`)](https://huggingface.co/myang998/O-MIX/tree/main/protein_pretrain) |
| 5 | Stage I — **Methylation** pretrain bundle (`model_e40.pt` + `args.json` + `vocab.json`) | `code/pretrain/save/methylation_pretrain/` | [Hugging Face Hub (`methylation_pretrain`)](https://huggingface.co/myang998/O-MIX/tree/main/methylation_pretrain) |
| 6 | Stage II — **O-MIX-O** (omics-only) bundle (`model_e8.pt` + `args.json` + 3 × `vocab_*.json`) | `code/pretrain/save/omix_o_pretrain/` | [Hugging Face Hub (`omix_o_pretrain`)](https://huggingface.co/myang998/O-MIX/tree/main/omix_o_pretrain) |
| 7 | Stage II — **O-MIX-T** (omics + text) bundle (`model_e5.pt` + `args.json` + 3 × `vocab_*.json`) | `code/pretrain/save/omix_t_pretrain/` | [Hugging Face Hub (`omix_t_pretrain`)](https://huggingface.co/myang998/O-MIX/tree/main/omix_t_pretrain) |

> Each pretrain bundle (#3–#7) is a **folder**, not a single file. Download the folder and place its contents at the local path shown above. The downstream scripts read `args.json` and `vocab_*.json` from the same directory as the `.pt` file.

> Per-script minimum download lists for downstream tasks are summarised in [§5 Downstream fine-tuning and Evaluation](#5-downstream-fine-tuning-and-evaluation) — you don't need to grab everything.

#### B. Datasets / cohorts (Zenodo & public repositories)

| # | Resource | Local destination | Download |
|---|---|---|---|
| 8 | **GDAC TCGA** pan-cancer cohorts (`GDAC.tar.gz`; per cancer-type `mRNA_TPM.csv`, `methylation.csv`, `RPPA.csv`, clinical, mutations) | `data/GDAC/{ACC,BLCA,BRCA,...,UCEC}/` | [Zenodo (`10.5281/zenodo.25554617`)](https://doi.org/10.5281/zenodo.25554617) |
| 9 | **CCLE** drug-response preprocessed cohort (`CCLE2019_preprocessed.tar.gz`; RNA / methylation / protein / drug response) | `data/CCLE2019/preprocessed/` | [Zenodo (`10.5281/zenodo.25554617`)](https://doi.org/10.5281/zenodo.25554617) |
| 10 | **Human-disease retrieval** dataset (`cellwhisper_human_disease.tar.gz`) — `human_disease_tpm_log1p_filtered.h5ad`, `gsva.parquet`, etc. | `data/cellwhisper/human_disease/` | [Zenodo (`10.5281/zenodo.25554617`)](https://doi.org/10.5281/zenodo.25554617) |
| 11 | **TransNEO** neoadjuvant breast cancer cohort (clinical metadata, raw RNA counts, digital pathology) | `data/TransNEO/` | [cclab-brca/neoadjuvant-therapy-response-predictor](https://github.com/cclab-brca/neoadjuvant-therapy-response-predictor) |
| 12 | **PubMed abstracts** corpus (for RAG summary generation) | `data/Pubmed_RAG/` | [pankajrajdeo/PUBMED (Hugging Face)](https://huggingface.co/datasets/pankajrajdeo/PUBMED) |

> **Zenodo persistent archive:** The processed downstream evaluation cohorts (`GDAC.tar.gz`, `CCLE2019_preprocessed.tar.gz`, and `cellwhisper_human_disease.tar.gz`) and the `v1.0.0` source-code snapshot (`O-MIX-v1.0.0.zip`) are permanently archived on Zenodo at [https://doi.org/10.5281/zenodo.25554617](https://doi.org/10.5281/zenodo.25554617).

---

## Pipeline overview

```
raw_metadata.csv
   │  preprocess_metadata.py            (omix env)
   ▼
preprocessed_metadata.json
   │  generate_textual_annotations.py   (vllm env, needs vLLM server)
   ▼
textual_annotations_{part}.json
   │  pretrain_OMIX_T.py / drug_response_prediction.py / ...
   ▼
(training / evaluation / retrieval)
```

All scripts use relative paths and expect to be launched from their own directory with `PYTHONPATH=../` (so `import omix` resolves).

---

## Quick start: which sections do I actually need?

We release **downstream evaluation cohorts** (#8–#10) and **pretrained checkpoints** (Stage I × 3 and Stage II × 2) in [§Required external resources](#required-external-resources). The pretraining corpus is not bundled here; see the manuscript. Most users do **not** need to rerun §§1–4.

| Your goal | Sections to follow |
|---|---|
| **Just run downstream fine-tuning / evaluation on our released cohorts** (disease classification, prognosis, drug response, retrieval, zero-shot, biomarker analysis) | Download the relevant rows from the resource tables above → jump straight to [§5 Downstream fine-tuning and Evaluation](#5-downstream-fine-tuning-and-evaluation) |
| **Run downstream fine-tuning on your own data** | §1 Data preprocessing → §2 Textual annotation generation (LLM) → §5 |
| **Pretrain Stage II on your own multimodal data** (re-using our Stage I encoders) | §1 → §2 → §4 |
| **Pretrain everything from scratch** on your own data | §1 → §2 → §3 → §4 → §5 |

In short: §§1–4 are only needed when you bring your own data; if you use our released cohorts, downloading the tables above is sufficient.

---

### Installation and expected runtime

On Linux with Conda and CUDA configured, creating the `omix` environment and installing dependencies typically takes **20–40 minutes**.

- **Pretraining (Stage I / II):** Designed for multi-GPU distributed training (`torchrun`); pretrained checkpoints are released above so end users do not need to repeat pretraining.
- **Downstream fine-tuning & inference:** Runs on a single GPU (minutes to a few hours depending on task and cohort size).
- **Metadata-preprocessing demo:** Runs on CPU in less than 1 minute.

## 1. Data preprocessing

Before LLM-based textual-annotation generation, the raw clinical metadata CSV must be flattened into a per-sample JSON. This is done by `code/data_preprocess/preprocess_metadata.py`.

```bash
conda activate omix
cd code/data_preprocess
python preprocess_metadata.py
```

Input and output paths (configurable inside the script):

```text
Input:  data/example_input/raw_metadata.csv
Output: data/example_input/preprocessed_metadata.json
```

For each sample, the script concatenates all valid metadata columns into a single string of the form `"clinical text: KEY: VALUE; \n KEY: VALUE; ..."`. If mutation genes are available, you can manually append `"; \n gene mutations: GENE1, GENE2, ..."` per sample (see the example comment in the script). The resulting JSON is the input file consumed by the next step.

---

## 2. Textual annotation generation (LLM)

This step uses a biomedically fine-tuned LLM (**DeepSeek-BFT**) served via **vLLM** to synthesize metadata and gene mutations into concise natural-language summaries. It requires the **`vllm`** conda environment.

### Step 2a — Launch the vLLM server (keep running in a dedicated terminal)

Replace `<DEEPSEEK_BFT_DIR>` below with the absolute path to your **local DeepSeek-BFT merged weights directory** (`code/pretrain/save/deepseek_bft/`). The directory should contain the merged checkpoint plus a `chat_template.jinja` file.

```bash
conda activate vllm
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m vllm.entrypoints.openai.api_server \
    --model <DEEPSEEK_BFT_DIR> \
    --served-model-name bft \
    --port 8000 \
    --trust-remote-code \
    --max-model-len 16384 \
    --tensor-parallel-size 4 \
    --chat-template <DEEPSEEK_BFT_DIR>/chat_template.jinja
```

> **Note**: Serving DeepSeek-BFT with `tensor-parallel-size=4` requires 4 GPUs with sufficient VRAM (~140 GB+ total). The server exposes an OpenAI-compatible API at `http://127.0.0.1:8000/v1`.

### Step 2b — Run textual annotation generation (in a separate terminal)

```bash
conda activate vllm
cd code/data_preprocess
python generate_textual_annotations.py
```

The script connects to the local vLLM server, processes metadata from `data/example_input/preprocessed_metadata.json` (generated by `preprocess_metadata.py`), and saves textual annotations to `data/example_input/textual_annotations_{part}.json`. It supports checkpointing — interrupted runs can be resumed and will skip already-processed samples.

---

## 3. Stage I — Single-modality pretraining

Run from `code/pretrain/` with `PYTHONPATH=../`:

```bash
cd code/pretrain

# RNA pretraining (DDP, 4 GPUs)
PYTHONPATH=../ torchrun --nnodes=1 --nproc_per_node=4 pretrain_RNA.py

# Protein pretraining (single GPU)
PYTHONPATH=../ CUDA_VISIBLE_DEVICES=0 python pretrain_protein.py

# Methylation pretraining (DDP, 4 GPUs)
PYTHONPATH=../ torchrun --nnodes=1 --nproc_per_node=4 pretrain_Methylation.py
```

Checkpoints are saved to `code/pretrain/save/{rna,protein,methylation}_pretrain/`.

---

## 4. Stage II — Multimodal fusion pretraining

```bash
cd code/pretrain

# O-MIX-O: omics-only (RNA + Protein + Methylation)
PYTHONPATH=../ torchrun --nnodes=1 --nproc_per_node=8 pretrain_OMIX_O.py

# O-MIX-T: with textual annotations (RNA + Protein + Methylation + Text)
PYTHONPATH=../ torchrun --nnodes=1 --nproc_per_node=8 pretrain_OMIX_T.py
```

Checkpoints are saved to `code/pretrain/save/{omix_o,omix_t}_pretrain/`.

---

## 5. Downstream fine-tuning and Evaluation

If you only want to run the downstream tasks, this is the entry point. The table below tells you exactly which rows from [§Required external resources](#required-external-resources) you need to download for each script (you do **not** need to download everything).

| Script | Required resources |
|---|---|
| `clustering_visualization_RNA_multirun.py` | **#3** (RNA Stage I ckpt) + **#8** (GDAC) |
| `clustering_visualization_Protein_multirun.py` | **#4** (Protein Stage I ckpt) + **#8** |
| `clustering_visualization_methylation_multirun.py` | **#5** (Methylation Stage I ckpt) + **#8** |
| `clustering_visualization_OMIX_O_multirun.py` | **#6** (O-MIX-O ckpt) + **#8** |
| `disease_classification.py` | **#1** (Youtu-Embedding) + **#6** (O-MIX-O ckpt) + **#8** (GDAC) |
| `prognosis_prediction.py` | **#1** + **#6** + **#8** |
| `drug_response_prediction.py` | **#1** + **#7** (O-MIX-T ckpt) + **#9** (CCLE2019) |
| `humandisease_zeroshot_classification.py` | **#1** + **#7** + **#10** (cellwhisper) |
| `humandisease_retrieval_evaluation.py` | **#1** + **#7** + **#10** |
| `omim_save_embedding.py` / `omim_gsva_comparison.py` | **#1** + **#7** + **#10** |
| `top100_genes_extraction_gradient.py` | **#1** + **#6** + **#8** |
| `code/treatment_exploration/*` | **#1** + **#7** (O-MIX-T ckpt) + **#11** (TransNEO) |
| `code/rag_summary/*` | **#2** (DeepSeek-BFT) + **#12** (PubMed abstracts) + `BAAI/bge-large-en-v1.5` & `BAAI/bge-reranker-large` |

### 5.1 Downstream fine-tuning

```bash
cd code/finetune

# Pan-cancer disease classification
PYTHONPATH=../ python disease_classification.py

# Prognosis (survival) prediction
PYTHONPATH=../ python prognosis_prediction.py

# Drug response prediction (CCLE2019)
PYTHONPATH=../ python drug_response_prediction.py
```

### 5.2 Clustering & representation visualization

```bash
cd code/clustering
PYTHONPATH=../ python clustering_visualization_RNA_multirun.py
PYTHONPATH=../ python clustering_visualization_OMIX_O_multirun.py
```

### 5.3 Cross-modal retrieval & zero-shot classification

```bash
cd code/crossmodal_retrieval

# Zero-shot disease classification (human-disease cohort)
PYTHONPATH=../ python humandisease_zeroshot_classification.py

# Zero-shot text-to-RNA retrieval evaluation
PYTHONPATH=../ python humandisease_retrieval_evaluation.py

# OMIM disease-gene alignment vs. GSVA
PYTHONPATH=../ python omim_save_embedding.py
PYTHONPATH=../ python omim_gsva_comparison.py
```

### 5.4 Biomarker analysis

```bash
cd code/biomarker_analysis
PYTHONPATH=../ python top100_genes_extraction_gradient.py
```

### 5.5 *In silico* treatment-response exploration (TransNEO)

```bash
cd code/treatment_exploration

# 1. Prepare baseline inputs and cross-validation splits
PYTHONPATH=../ python prepare_cohort.py

# 2. Cache frozen O-MIX-T RNA and text representations
PYTHONPATH=../ python model_inputs.py text
PYTHONPATH=../ python model_inputs.py rna

# 3. Train predictors (Random Forest baseline and O-MIX-T) and report AUROCs
PYTHONPATH=../ python fit.py rf
PYTHONPATH=../ python fit.py net
PYTHONPATH=../ python report.py

# 4. Compute held-out RNA gene attributions
for f in 1 2 3 4 5; do PYTHONPATH=../ python attribute.py --fold $f; done
PYTHONPATH=../ python attribute.py

# 5. Normalize and plot regimen-level response profiles across subgroups
PYTHONPATH=../ python analyze_regimen_profiles.py
```

### 5.6 Retrieval-augmented clinical summary generation (PubMed RAG)

```bash
cd code/rag_summary

# 1. Chunk PubMed abstracts and build BGE-large FAISS dense index
python chunk_doc_corpus.py --help
python encode_corpus_bge.py --help
python merge_pubmed_embeddings.py --help

# 2. Run multi-query retrieval, BGE cross-encoder reranking, and RAG summary generation (representative cases: T136, T008)
bash run_rag_summary.sh T136
# Or invoke rag_generate_summary.py directly:
python rag_generate_summary.py \
    --pubmed_dir ../../data/Pubmed_RAG \
    --query_model_path ../pretrain/save/deepseek_bft \
    --dense_model_path BAAI/bge-large-en-v1.5 \
    --reranker_model_path BAAI/bge-reranker-large \
    --case T136
```

---

## Cursor IDE skills (optional)

For users editing this repository in [Cursor IDE](https://www.cursor.com/), we ship a set of agent-assist Skills under `.cursor/skills/omix-multimodal/`. They let the Cursor agent guide you through the most common O-MIX workflows without having to re-read the source code each time — modality codes, sequence-length constants, checkpoint layout, the `PYTHONPATH=../` invocation rule, and the typical `KeyError` / `size mismatch` pitfalls are all encoded.

| File | Workflow |
|---|---|
| `SKILL.md` | Entry point — decision tree, repository orientation, key conventions, common-error quick-reference |
| `embedding.md` | Extracting patient-level embeddings from `omix_o_pretrain` / `omix_t_pretrain` |
| `finetune.md` | Three downstream fine-tunes: disease classification / prognosis / drug response |
| `retrieval.md` | Cross-modal retrieval, zero-shot disease classification, OMIM ↔ GSVA comparison |
| `clustering.md` | t-SNE / UMAP / Leiden clustering with ARI / NMI / silhouette metrics |
| `biomarker.md` | Gradient-based biomarker discovery (Integrated Gradients, top-K genes) |
| `pretraining.md` | Stage I & II retraining from scratch (DDP / `torchrun`) |

The Cursor agent loads these automatically when it sees relevant keywords (O-MIX, `OmniFusionBlock`, `model_e8.pt`, OMIM, GSVA, etc.). If you don't use Cursor, you can safely ignore `.cursor/`.

---

## License and Third-Party Attribution

This project is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

O-MIX incorporates and adapts open-source modules from [`scGPT`](https://github.com/bowang-lab/scGPT) (MIT License; Cui et al., *Nature Methods* 2024), [`performer-pytorch`](https://github.com/lucidrains/performer-pytorch) (MIT License; Phil Wang), [`FastMoE`](https://github.com/laekov/fastmoe) (Apache License 2.0), and [`DSBN`](https://github.com/wgchang/DSBN) (MIT License, via scGPT). All retained upstream copyright notices, full license texts, and a file-by-file breakdown delineating inherited modules from original O-MIX components are provided in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

O-MIX is developed and maintained by **Tencent AI for Life Sciences Lab**. Copyright © 2026 Tencent AI for Life Sciences Lab. All rights reserved.

---

## Acknowledgements

O-MIX builds on large-scale public multi-omics resources (TCGA, cBioPortal, UCSC Xena, CCLE, CPTAC, ARCHS4, MethylGPT, TCPA, ArrayExpress) and pretrained language-model infrastructure (DeepSeek, vLLM, BGE-large) for textual annotation generation and retrieval-augmented interpretation. We thank the maintainers of these resources for making their data and tools openly available.
