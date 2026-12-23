#!/usr/bin/env bash
# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Launch retrieval-augmented clinical summary generation.
# Customize paths via environment variables or command-line flags.

set -euo pipefail

PUBMED_DIR="${PUBMED_DIR:-../../data/Pubmed_RAG}"
INDEX_DIR="${INDEX_DIR:-../../data/Pubmed_RAG_bge_embedding}"
LLM_DIR="${LLM_DIR:-../pretrain/save/deepseek_bft}"
DENSE_MODEL="${DENSE_MODEL:-BAAI/bge-large-en-v1.5}"
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-large}"
CASE_ID="${1:-T136}"

python rag_generate_summary.py \
  --pubmed_dir "${PUBMED_DIR}" \
  --query_model_path "${LLM_DIR}" \
  --index_cache_dir "${INDEX_DIR}" \
  --dense_model_path "${DENSE_MODEL}" \
  --reranker_model_path "${RERANKER_MODEL}" \
  --query_model_device auto \
  --use_multi_gpu \
  --gpu_ids 0 1 2 3 \
  --stream_answer \
  --show_retrieved_docs \
  --disable_self_critique \
  --case "${CASE_ID}"
