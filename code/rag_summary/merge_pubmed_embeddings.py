#!/usr/bin/env python3
# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Retrieval-augmented clinical summary generation pipeline using PubMed abstracts,
# BGE-large dense retrieval, BGE cross-encoder reranking, and BFT-post-trained LLM.

"""
PubMed corpus embedding and FAISS index merging script.

Features:
1) Sequentially read records.jsonl from sharded subdirectories, reassign global IDs, and write a merged file.
2) Sequentially read corresponding pubmed.index (FAISS) files, extract vectors, and append them to a unified FAISS index to save memory.
3) Merge and update meta.json.
"""

import argparse
import json
import os
from pathlib import Path
import faiss
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge multiple independently extracted PubMed embedding batches")
    parser.add_argument(
        "--base_dir",
        type=str,
        default="../../data/Pubmed_RAG_bge_embedding",
        help="Base directory containing all sharded subdirectories"
    )
    parser.add_argument(
        "--parts",
        type=str,
        nargs="+",
        default=[
            "part_0_to_124",
            "part_125_to_249",
            "part_250_to_374",
            "part_375_to_500"
        ],
        help="List of shard subdirectory names to merge (must be provided in strict order)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../../data/Pubmed_RAG_bge_embedding/part_0_to_500",
        help="Output directory for the merged dataset and index"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    base_dir = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    
    # Ensure output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)
    out_faiss_path = out_dir / "pubmed.index"
    out_records_path = out_dir / "records.jsonl"
    out_meta_path = out_dir / "meta.json"

    # Initialize global state
    global_id = 0
    total_count = 0
    dim = None
    model_path = None
    master_index = None

    print(f"=== Starting merge job ===")
    print(f"Base directory: {base_dir}")
    print(f"Output directory: {out_dir}\n")

    # Open global output records file handle
    with open(out_records_path, "w", encoding="utf-8") as f_out:
        
        for part_name in args.parts:
            part_dir = base_dir / part_name
            if not part_dir.exists():
                raise FileNotFoundError(f"Shard directory not found: {part_dir}")
                
            print(f"▶ Processing shard: {part_name}")
            
            # --- 1. Read and process metadata ---
            meta_path = part_dir / "meta.json"
            with open(meta_path, "r", encoding="utf-8") as f_meta:
                part_meta = json.load(f_meta)
                
            # Initialize or validate global embedding dimension and model info
            if dim is None:
                dim = part_meta["dim"]
                model_path = part_meta.get("model_path", "unknown")
                print(f"  [Meta] Initialized global parameters - dim: {dim}, model: {model_path}")
                # Initialize global FAISS index (inner product)
                master_index = faiss.IndexFlatIP(dim)
            else:
                assert dim == part_meta["dim"], f"Dimension mismatch in {part_name}: {part_meta['dim']} != global dim {dim}!"

            # --- 2. Read and append FAISS vectors ---
            faiss_path = part_dir / "pubmed.index"
            print(f"  [FAISS] Loading index: {faiss_path}")
            part_index = faiss.read_index(str(faiss_path))
            
            # For IndexFlat, reconstruct_n extracts all vectors directly (more memory-efficient than loading everything at once)
            num_vectors = part_index.ntotal
            print(f"  [FAISS] Extracting {num_vectors} vectors and appending to global index...")
            
            # Extract per shard in one batch (typically ~1M vectors fits in memory)
            vectors = part_index.reconstruct_n(0, num_vectors)
            master_index.add(vectors)
            
            # Release shard index and vector buffer promptly
            del part_index
            del vectors

            # --- 3. Read and rewrite records ---
            records_path = part_dir / "records.jsonl"
            print(f"  [Records] Merging JSONL and reassigning global IDs...")
            current_part_count = 0
            with open(records_path, "r", encoding="utf-8") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue
                        
                    item = json.loads(line)
                    # Critical step: reassign global monotonically increasing ID to stay strictly aligned with FAISS index
                    item["id"] = global_id 
                    
                    f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    global_id += 1
                    current_part_count += 1
                    
            print(f"  [Done] Finished {part_name}. Appended {current_part_count} records.\n")
            total_count += current_part_count

    # --- 4. Save final FAISS index ---
    print(f"=== Saving global output files ===")
    print(f"  Writing global FAISS index ({master_index.ntotal} vectors total) to: {out_faiss_path}")
    faiss.write_index(master_index, str(out_faiss_path))

    # --- 5. Write merged metadata ---
    final_meta = {
        "fingerprint": "merged_from_parts",
        "model_path": model_path,
        "count": total_count,
        "dim": dim,
        "merged_parts": args.parts
    }
    with open(out_meta_path, "w", encoding="utf-8") as f_meta_out:
        json.dump(final_meta, f_meta_out, ensure_ascii=False, indent=2)

    print("Merge complete!")
    print(f"Total global documents: {total_count}")
    print(f"Global output directory: {out_dir}")


if __name__ == "__main__":
    main()