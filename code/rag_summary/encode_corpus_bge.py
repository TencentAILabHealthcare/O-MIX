#!/usr/bin/env python3
# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Retrieval-augmented clinical summary generation pipeline using PubMed abstracts,
# BGE-large dense retrieval, BGE cross-encoder reranking, and BFT-post-trained LLM.

"""
Standalone PubMed corpus embedding script.

Features:
1) Load jsonl / part jsonl corpus files from a specified directory
2) Extract and concatenate title and content fields
3) Encode texts on single or multiple GPUs using a dense encoder (e.g., bge-large-en-v1.5)
4) Apply L2 normalization
5) Save embeddings as a FAISS index along with aligned records and metadata for debugging or direct loading
"""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import re
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. Text processing and data loading (reuses original pipeline logic)
# ==========================================

def ends_with_ending_punctuation(s: str) -> bool:
    return s.endswith(".") or s.endswith("?") or s.endswith("!")


def join_title_content(title: str, content: str) -> str:
    title = (title or "").strip()
    content = (content or "").strip()
    if not title:
        return content
    if not content:
        return title
    if ends_with_ending_punctuation(title):
        return f"{title} {content}"
    return f"{title}. {content}"


def get_record_text(item: Dict[str, Any]) -> str:
    title = str(item.get("title", ""))
    content = str(item.get("contents") or item.get("content") or item.get("text") or "")
    return join_title_content(title, content)


def load_pubmed_records(
    pubmed_dir: str, 
    start_part: int = 0, 
    end_part: int = 9999, 
    max_docs: Optional[int] = None
) -> List[Dict[str, Any]]:
    base = Path(pubmed_dir)
    if not base.exists():
        raise FileNotFoundError(f"Directory does not exist: {pubmed_dir}")

    # Collect all jsonl files
    all_files = sorted(glob.glob(str(base / "*.jsonl")))
    if not all_files:
        raise FileNotFoundError(f"No jsonl files found in directory: {pubmed_dir}")

    target_files = []
    for fpath in all_files:
        fname = os.path.basename(fpath)
        # Match filenames such as: pubmed_articles...part0.jsonl
        match = re.search(r'\.part(\d+)\.jsonl', fname)
        if match:
            part_num = int(match.group(1))
            # Keep only parts within the specified range
            if start_part <= part_num <= end_part:
                target_files.append(fpath)
        else:
            # Skip files without a part number by default (adjust as needed)
            pass

    target_files = sorted(target_files)
    print(f"Found {len(target_files)} matching part files (from part {start_part} to part {end_part}).")

    records: List[Dict[str, Any]] = []
    running_id = 0
    for fpath in target_files:
        source_name = os.path.basename(fpath)
        print(f"Reading: {source_name}")
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "id" not in item:
                    item["id"] = running_id
                item["__source_file"] = source_name
                records.append(item)
                running_id += 1
                if max_docs is not None and len(records) >= max_docs:
                    return records
    return records


def records_fingerprint(records: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    h.update(str(len(records)).encode("utf-8"))
    for i, item in enumerate(records[:1000]):
        h.update(str(item.get("id", i)).encode("utf-8"))
        h.update(get_record_text(item)[:512].encode("utf-8", errors="ignore"))
    return h.hexdigest()


def normalize_l2(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


# ==========================================
# 2. Core encoder (standalone)
# ==========================================

class CorpusEncoder:
    """Standalone corpus encoder and index writer."""

    def __init__(
        self,
        model_path: str,
        output_dir: str,
        device: Optional[str] = None,
        use_multi_gpu: bool = False,
        gpu_ids: Optional[List[int]] = None,
    ):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_multi_gpu = use_multi_gpu and torch.cuda.device_count() > 1
        self.gpu_ids = gpu_ids
        
        print(f"Loading embedding model from: {model_path}")
        self.encoder = SentenceTransformer(model_path, device=self.device)
        self.encoder.eval()

    @property
    def faiss_path(self) -> Path:
        return self.output_dir / "pubmed.index"

    @property
    def meta_path(self) -> Path:
        return self.output_dir / "meta.json"

    @property
    def records_path(self) -> Path:
        return self.output_dir / "records.jsonl"
        
    @property
    def numpy_path(self) -> Path:
        return self.output_dir / "embeddings.npy"

    def encode_and_save(self, records: List[Dict[str, Any]], batch_size: int = 64, save_numpy: bool = False) -> None:
        fp = records_fingerprint(records)
        texts = [get_record_text(x) for x in records]
        
        print(f"Start encoding {len(texts)} documents...")
        
        # Multi-GPU encoding
        if self.use_multi_gpu:
            if self.gpu_ids:
                target_devices = [f"cuda:{gpu}" for gpu in self.gpu_ids]
            else:
                target_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
            print(f"Multi-GPU encoding enabled: {target_devices}")
            pool = self.encoder.start_multi_process_pool(target_devices=target_devices)
            try:
                emb = self.encoder.encode_multi_process(
                    texts, pool=pool, batch_size=batch_size
                ).astype("float32")
            finally:
                self.encoder.stop_multi_process_pool(pool)
        # Single-GPU / CPU encoding
        else:
            print(f"Single-device encoding enabled: {self.device}")
            emb = self.encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=False,
            ).astype("float32")

        print("Applying L2 normalization...")
        emb = normalize_l2(emb)
        dim = emb.shape[1]

        # 1. Build and save FAISS index
        print(f"Building FAISS index (dim: {dim})...")
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        faiss.write_index(index, str(self.faiss_path))
        print(f"FAISS index saved to: {self.faiss_path}")

        # 2. Save records (aligned by ID)
        print("Saving records...")
        with open(self.records_path, "w", encoding="utf-8") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        # 3. Save metadata
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {"fingerprint": fp, "model_path": self.model_path, "count": len(records), "dim": dim},
                f,
                ensure_ascii=False,
                indent=2,
            )
            
        # 4. (Optional) Save raw NumPy array for numerical debugging
        if save_numpy:
            np.save(self.numpy_path, emb)
            print(f"Raw NumPy embeddings saved to: {self.numpy_path}")

        print("Encoding and saving complete!")


# ==========================================
# 3. Command-line entry point
# ==========================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract and save corpus embeddings independently")
    parser.add_argument(
        "--pubmed_dir",
        type=str,
        default="../../data/Pubmed_RAG",
        help="Directory containing PubMed jsonl files",
    )
    parser.add_argument(
        "--dense_model_path", 
        type=str, 
        default="./bge-large-en-v1.5",
        required=False, 
        help="Local dense retrieval model path (e.g., bge-large-en-v1.5)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="../../data/Pubmed_RAG_bge_embedding", 
        help="Output directory for extracted embeddings and index data"
    )
    parser.add_argument("--max_docs", type=int, default=None, help="Maximum number of documents to process (for quick validation/debugging)")
    parser.add_argument("--batch_size", type=int, default=64, help="Encoding batch size")
    parser.add_argument("--use_multi_gpu", action="store_true", default=True, help="Enable multi-GPU encoding")
    # parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0, 1, 2], help="GPU IDs to use, e.g.: --gpu_ids 0 1 2 3")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7], help="GPU IDs to use, e.g.: --gpu_ids 0 1 2 3")
    # parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0], help="GPU IDs to use, e.g.: --gpu_ids 0 1 2 3")
    parser.add_argument("--start_part", type=int, default=375, help="Starting part number")
    parser.add_argument("--end_part", type=int, default=500, help="Ending part number")

    parser.add_argument("--save_numpy", action="store_true", default=False, help="Also save raw .npy embedding array for debugging")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    print("=== 1. Loading corpus ===")
    records = load_pubmed_records(
        args.pubmed_dir, 
        start_part=args.start_part, 
        end_part=args.end_part, 
        max_docs=args.max_docs
    )
    print(f"Successfully loaded {len(records)} records.")
    # Dynamically create a separate output directory per batch to avoid overwriting
    part_suffix = f"part_{args.start_part}_to_{args.end_part}"
    specific_output_dir = os.path.join(args.output_dir, part_suffix)
    print(f"Outputs for this batch will be saved to: {specific_output_dir}")

    print("\n=== 2. Initializing encoder ===")
    encoder = CorpusEncoder(
        model_path=args.dense_model_path,
        output_dir=specific_output_dir,
        use_multi_gpu=args.use_multi_gpu,
        gpu_ids=args.gpu_ids,
    )

    print("\n=== 3. Starting encoding and saving ===")
    encoder.encode_and_save(records, batch_size=args.batch_size, save_numpy=args.save_numpy)


if __name__ == "__main__":
    main()