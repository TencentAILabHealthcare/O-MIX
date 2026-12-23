# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Retrieval-augmented clinical summary generation pipeline using PubMed abstracts,
# BGE-large dense retrieval, BGE cross-encoder reranking, and BFT-post-trained LLM.

"""Optimized document chunking script with parallel processing support.

Key optimizations:
1. Multiprocess parallel file processing
2. Batch processing optimization
3. Improved memory management
4. Enhanced progress reporting
"""

import argparse
import json
from tqdm import tqdm
from datasets import load_dataset
import chonkie
import os
import tiktoken
from multiprocessing import Pool, cpu_count
from functools import partial
import time
import warnings
warnings.filterwarnings("ignore")


def remove_brackets(text):
    """Remove square brackets from a string."""
    return text.replace('[', '').replace(']', '')


def load_jsonl(file_path, parquet=True, split_into=None, split_index=None):
    """
    Load a JSONL or Parquet file, optionally splitting it into multiple shards.
    """
    if parquet:
        dataset = load_dataset('parquet', data_files=file_path)
    else:
        dataset = load_dataset('json', data_files=file_path)
    
    full_dataset = dataset['train']
    
    if split_into is None or split_index is None:
        print(f"Loading {file_path}...")
        return full_dataset
    
    # Compute shard range
    total_docs = full_dataset.num_rows
    docs_per_split = total_docs // split_into
    remainder = total_docs % split_into
    
    # Compute start and end indices for the current shard
    start_idx = split_index * docs_per_split
    if split_index < remainder:
        start_idx += split_index
        end_idx = start_idx + docs_per_split + 1
    else:
        start_idx += remainder
        end_idx = start_idx + docs_per_split
    
    # Slice dataset
    split_dataset = full_dataset.select(range(start_idx, end_idx))
    print(f"Split {split_index + 1}/{split_into}: processing documents {start_idx} to {end_idx-1} (total: {split_dataset.num_rows} docs)")
    
    return split_dataset


def process_document_batch_pubmed(doc_batch, chunker):
    """Process PubMed documents in batches."""
    results = []
    for doc in doc_batch:
        text = doc["Abstract"]
        title = remove_brackets(doc['Title'])
        chunks = chunker.chunk(text)
        pmid = doc.get("PMID", "")
        
        for chunk in chunks:
            chunked_doc = {
                "title": title,
                "contents": chunk.text,
                "PMID": pmid,
            }
            results.append(chunked_doc)
    
    return results


def process_and_stream_write(input_path, output_path, chunker, split_into=None, split_index=None, parquet=True, batch_size=100):
    """Stream-process documents and write chunks to output file (optimized)."""
    print(f"Loading documents from {input_path}...")
    documents = load_jsonl(input_path, parquet=parquet, split_into=split_into, split_index=split_index)
    doc_count = int(documents.num_rows)
    
    print(f"Starting to process {doc_count} documents...")
    current_chunk_id = 0
    chunk_count = 0
    
    # Use buffered writing
    buffer = []
    buffer_size = 1000  # Flush every 1000 chunks
    
    with open(output_path, "w", encoding="utf-8") as out_file, tqdm(total=doc_count, desc="Processing") as pbar:
        # Process documents in batches
        for i in range(0, doc_count, batch_size):
            batch = documents.select(range(i, min(i + batch_size, doc_count)))
            batch_docs = [doc for doc in batch]
            
            # Process batch
            chunked_docs = process_document_batch_pubmed(batch_docs, chunker)
            
            # Append to buffer
            for chunked_doc in chunked_docs:
                chunked_doc["id"] = current_chunk_id
                buffer.append(json.dumps(chunked_doc, ensure_ascii=False))
                current_chunk_id += 1
                chunk_count += 1
                
                # Flush when buffer is full
                if len(buffer) >= buffer_size:
                    out_file.write("\n".join(buffer) + "\n")
                    buffer = []
            
            pbar.update(len(batch_docs))
        
        # Flush remaining records
        if buffer:
            out_file.write("\n".join(buffer) + "\n")
    
    return doc_count, chunk_count


def get_tokenizer_with_special_tokens_handling(tokenizer_name):
    """Create a tokenizer wrapper that handles special tokens safely."""
    try:
        enc = tiktoken.get_encoding(tokenizer_name)
        
        # Preserve original encode method
        original_encode = enc.encode
        
        # Wrap encode to treat all special tokens as normal text
        def safe_encode(text, **kwargs):
            # Set disallowed_special to empty tuple if not specified in kwargs
            if 'disallowed_special' not in kwargs:
                kwargs['disallowed_special'] = ()
            return original_encode(text, **kwargs)
        
        # Replace encode method
        enc.encode = safe_encode
        
        return enc
    except Exception as e:
        # If initialization fails, return the raw name and let chonkie handle it
        return tokenizer_name


def process_single_file(args_tuple):
    """Process a single file (worker function for multiprocessing)."""
    file_name, input_path, output_path, chunk_by, chunk_size, tokenizer, parquet = args_tuple
    
    try:
        # Initialize tokenizer (handle special tokens when using tiktoken)
        if chunk_by in ["token", "sentence", "recursive"] and tokenizer != "word":
            tokenizer_obj = get_tokenizer_with_special_tokens_handling(tokenizer)
        else:
            tokenizer_obj = tokenizer
        
        # Initialize chunker
        if chunk_by == "token":
            chunker = chonkie.TokenChunker(tokenizer=tokenizer_obj, chunk_size=chunk_size,chunk_overlap=64)
        elif chunk_by == "word":
            chunker = chonkie.TokenChunker(tokenizer="word", chunk_size=chunk_size)
        elif chunk_by == "sentence":
            chunker = chonkie.SentenceChunker(tokenizer_or_token_counter=tokenizer_obj, chunk_size=chunk_size)
        elif chunk_by == "recursive":
            chunker = chonkie.RecursiveChunker(
                tokenizer_or_token_counter=tokenizer_obj, chunk_size=chunk_size, min_characters_per_chunk=1
            )
        else:
            raise ValueError(f"Invalid chunking method: {chunk_by}")
        
        # Process file
        doc_count, chunk_count = process_and_stream_write(
            input_path, output_path, chunker, parquet=parquet, batch_size=256
        )
        
        return (file_name, True, doc_count, chunk_count, None)
    except Exception as e:
        return (file_name, False, 0, 0, str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized parallel document chunking")
    parser.add_argument("--input_path", type=str, required=True, help="Input file or directory path")
    parser.add_argument("--output_path", type=str, required=True, help="Output directory path")
    parser.add_argument(
        "--chunk_by", default="token", choices=["token", "word", "sentence", "recursive"], 
        help="Chunking method"
    )
    parser.add_argument("--chunk_size", default=256, type=int, help="Chunk size")
    parser.add_argument("--tokenizer_name_or_path", default="o200k_base", type=str)
    parser.add_argument("--split_into", type=int, default=None, help="Split input into N shards")
    parser.add_argument("--split_index", type=int, default=None, help="Shard index to process (0-based)")
    parser.add_argument("--parquet", action="store_true", default=False, help="Input files are in Parquet format")
    parser.add_argument("--num_workers", type=int, default=None, help="Number of parallel worker processes (default: CPU core count)")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size")

    args = parser.parse_args()

    # Determine number of workers
    if args.num_workers is None:
        num_workers = min(cpu_count(), 8)  # Up to 8 processes
    else:
        num_workers = args.num_workers

    # Collect all input files
    if os.path.isfile(args.input_path):
        files = [(os.path.basename(args.input_path), args.input_path)]
    elif os.path.isdir(args.input_path):
        files = []
        for file_name in os.listdir(args.input_path):
            file_path = os.path.join(args.input_path, file_name)
            if os.path.isfile(file_path):
                files.append((file_name, file_path))
        files.sort()
    else:
        raise ValueError(f"Input path does not exist: {args.input_path}")

    if not files:
        print("No input files found")
        exit(1)

    print(f"Found {len(files)} files")
    print(f"Using {num_workers} parallel workers")

    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)

    # Prepare processing
    if len(files) == 1 or num_workers == 1:
        # Single-file or single-process mode
        print("Running in single-process mode")
        for file_name, input_path in files:
            # Initialize tokenizer (handle special tokens when using tiktoken)
            if args.chunk_by in ["token", "sentence", "recursive"] and args.tokenizer_name_or_path != "word":
                tokenizer_obj = get_tokenizer_with_special_tokens_handling(args.tokenizer_name_or_path)
            else:
                tokenizer_obj = args.tokenizer_name_or_path
            
            # Initialize chunker
            if args.chunk_by == "token":
                chunker = chonkie.TokenChunker(tokenizer=tokenizer_obj, chunk_size=args.chunk_size, chunk_overlap=32)
            elif args.chunk_by == "word":
                chunker = chonkie.TokenChunker(tokenizer="word", chunk_size=args.chunk_size)
            elif args.chunk_by == "sentence":
                chunker = chonkie.SentenceChunker(tokenizer_or_token_counter=tokenizer_obj, chunk_size=args.chunk_size)
            elif args.chunk_by == "recursive":
                chunker = chonkie.RecursiveChunker(
                    tokenizer_or_token_counter=tokenizer_obj, chunk_size=args.chunk_size, min_characters_per_chunk=1
                )

            # If split_into is specified without split_index, process all shards sequentially
            if args.split_into is not None and args.split_index is None:
                total_docs = 0
                total_chunks = 0
                for idx in range(args.split_into):
                    # Write each shard to its own output file to avoid overwriting
                    output_path = os.path.join(
                        args.output_path, f"{file_name}.part{idx}.jsonl"
                    )
                    doc_count, chunk_count = process_and_stream_write(
                        input_path,
                        output_path,
                        chunker,
                        split_into=args.split_into,
                        split_index=idx,
                        parquet=args.parquet,
                        batch_size=args.batch_size,
                    )
                    total_docs += doc_count
                    total_chunks += chunk_count
                print(f"Completed all shards for {file_name}: {total_docs} docs -> {total_chunks} chunks")
            else:
                # Backward-compatible behavior: no sharding, or process only the specified shard
                output_path = os.path.join(args.output_path, file_name + ".jsonl")
                doc_count, chunk_count = process_and_stream_write(
                    input_path,
                    output_path,
                    chunker,
                    split_into=args.split_into,
                    split_index=args.split_index,
                    parquet=args.parquet,
                    batch_size=args.batch_size,
                )
                print(f"Completed {file_name}: {doc_count} docs -> {chunk_count} chunks")
    else:
        # Multiprocessing mode
        print("Running in multiprocess parallel mode")
        start_time = time.time()
        
        # Prepare task arguments
        tasks = []
        for file_name, input_path in files:
            output_path = os.path.join(args.output_path, file_name + '.jsonl')
            tasks.append((
                file_name, input_path, output_path, args.chunk_by, 
                args.chunk_size, args.tokenizer_name_or_path, args.parquet
            ))
        
        # Run in parallel
        with Pool(processes=num_workers) as pool:
            results = pool.map(process_single_file, tasks)
        
        # Summarize results
        total_docs = 0
        total_chunks = 0
        success_count = 0
        failed_count = 0
        
        for file_name, success, doc_count, chunk_count, error in results:
            if success:
                print(f"✓ {file_name}: {doc_count} docs -> {chunk_count} chunks")
                total_docs += doc_count
                total_chunks += chunk_count
                success_count += 1
            else:
                print(f"✗ {file_name}: failed - {error}")
                failed_count += 1
        
        elapsed = time.time() - start_time
        print(f"\nProcessing complete!")
        print(f"  Succeeded: {success_count}/{len(files)} files")
        print(f"  Failed: {failed_count}/{len(files)} files")
        print(f"  Total documents: {total_docs}")
        print(f"  Total chunks: {total_chunks}")
        print(f"  Total elapsed: {elapsed:.2f} s ({elapsed/60:.2f} min)")

