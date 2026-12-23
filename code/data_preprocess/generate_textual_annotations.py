import argparse
import json
import os
import re
import sys
from typing import Dict, Tuple, Union

from openai import OpenAI

# ================= Configuration =================
os.environ["no_proxy"] = "localhost,127.0.0.1,0.0.0.0"
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0"

BASE_URL = "http://127.0.0.1:8000/v1"
MODEL = "bft"

INPUT_JSON = "../../data/example_input/preprocessed_metadata.json"
OUTPUT_JSON_BASE  = "../../data/example_input/textual_annotations.json"

SAVE_INTERVAL = 1  # Recommended: 10 or 20; setting to 1 causes frequent disk I/O

# ================= PROMPTS =================

SYSTEM_PROMPT = """You are an expert biological data extraction assistant.
Your task is to synthesize clinical metadata and gene mutation data into a concise, professional natural language summary.

# Constraints
- Do NOT fabricate information. If a specific data point (e.g., age, survival, treatment) is not present in the input, DO NOT mention it.
- The final output should be a single, well-structured paragraph.
- Your entire response must be strictly under 1000 characters.
"""

USER_TEMPLATE = """
Synthesize the biological information from the provided metadata (listed in <<<>>>) and gene mutations (listed in ||||||).

# Instructions

## Final Output Requirements
Construct a **single, cohesive natural language paragraph**. Integrate the following elements **only when valid data is present**:

1.  **Important clinical features (including but not limited to)**: 
    1.1 Age, Sex, Tissue, race, Disease or Normal/Control, disease Subtype, disease Stage, tumor Size, treatments (Surgery/Drugs), and Prognosis (Survival).
    **Constraint**: 
    a. Skip missing fields entirely. ** Do NOT write "Stage was not reported" or "Treatment details are unknown."
    b. Do not invent any clinical details not present in the provided text (e.g., the survival not included, please do not mention like "Prognosis is poor, with survival expected to be less than 6 months").
2.  **Gene Mutations (may be not available)**: 
    2.1 IF valid mutations exist: Append the sentence "The sample harbors mutations in [Genes]." followed by the functional descriptions (e.g., the genes function and/or the relationship between them and diseases).
    **Constraint**: If the mutation genes provided, the details of these genes (including the functions and/or relationships between them and disease) should be included in your response! Otherwise you will be punished.
    2.2 IF Gene mutations are empty/null or not provided:
     **Constraint**: say "no gene mutations were reported." 
3. Other critical information relevant to the sample (phenotype, genes, etc.).
4. Ignore Non-Biological Information. Ignore information that is not relevant to the sample. Specifically, exclude all IDs and details about technical and methodological processes such as sequencing type, 
read length, platform, or any other laboratory technique-related information, or any other non-biological details (e.g., obtained sources).

# Input Data
Clinical Metadata:
<<<
{clinical_text}
>>>

Gene Mutations:
|||
{gene_mutation}
|||
"""


# ## 1. Internal Reasoning (Inside <think>)
# - Identify the patient's demographics (Age, Sex) and Diagnosis (Histology, Grade, Stage).
# - Identify treatments (Chemo, Radiation, Surgery).
# - Identify survival outcomes (OS status, OS months).
# - If Gene mutations provided, identify gene mutations and recall their biological function.
# - **Filter out**: Technical keys (e.g., `_STROMAL_SCORE_`), IDs, and empty values. Ignore information that is not relevant to the sample. Specifically, exclude all IDs and details about technical and methodological processes such as sequencing type, read length, platform, or any other laboratory technique-related information, or any other non-biological details (e.g., obtained sources).
# - **Important!!!!**: Do not invent any clinical details not present in the provided text. All your response should follow the metadata and gene mutations.
# - **Check for Mutations**: Determine if valid gene mutations exist. If the input is "None", "null", "[]", or empty, flag to skip the genetics section.


# ## 2. Final Output Requirements
# Produce a **single natural language paragraph** covering available important information, including age, sex, disease or normal, disease subtypes, tissue, stage, tumor size, treatment, prognosis, mutation genes, etc:
# 1.  **Origin**: "This sample originates from a [Age]-year-old [Sex] diagnosed with [Disease/Subtype]..."
# 2.  **Clinical Course (ONLY IF AVAILABLE)**: Treatments received (or lack thereof) and surgery details.
# 3.  **Prognosis (ONLY IF AVAILABLE)**: Survival time and status.
# 4.  **Genetics (If provided)**: 
#     - **IF mutations are provided**: "The sample harbors mutations in [Genes]. [Gene Name] encodes [Function]..."
#     - **IF NO mutations gene are provided**: **JUST STOP.** DO NOT write "No mutations were identified". DO NOT mention genetics at all.

def parse_entry(text: str) -> Tuple[str, str]:
    low = text.lower()
    ct_key = "clinical text:"
    gm_key = "gene mutations:"
    clinical_text = text
    gene_mutation = ""
    try:
        if ct_key in low and gm_key in low:
            ct_start = low.index(ct_key) + len(ct_key)
            gm_start = low.index(gm_key)
            clinical_text = text[ct_start:gm_start].strip()
            gene_mutation = text[gm_start + len(gm_key):].strip()

        elif ct_key in low:
            ct_start = low.index(ct_key) + len(ct_key)
            clinical_text = text[ct_start:].strip()
    except Exception:
        pass
    return clinical_text, gene_mutation

def load_existing_results(path: str) -> Dict[str, str]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_file_atomic(path: str, tmp_path: str, data: Dict):
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"[ERROR] Failed to write {path}: {e}")

def extract_final_response(ori_text: str) -> str:
    if not ori_text: 
        return "ERROR_EMPTY_INPUT"
    
    try:
        # 1. Strip Markdown code fences first to avoid interference
        text = ori_text.replace("```json", "").replace("```", "").strip()

        # 2. Handle outputs containing </think>
        if "</think>" in text:
            parts = text.split("</think>")
            
            # Strategy A: Standard case, take the content after the closing tag
            candidate = parts[-1].strip()
            
            if len(candidate) > 0:
                clean_text = candidate
            else:
                # Strategy B: Content after the closing tag is empty (wrapped inside or tags reversed)
                # Take the content before the closing tag and strip the leading <think>
                clean_text = parts[0].replace("<think>", "").strip()
        
        # 3. Handle outputs without </think>
        else:
            # Avoid greedy regex removal of "<think>.*", which would erase everything if <think> is at the start
            # Fix: remove only the literal "<think>" tag and keep the remaining text
            clean_text = text.replace("<think>", "").strip()

        # 4. Final validation
        if not clean_text: 
            # If still empty, print the first 100 characters of the raw text for debugging
            print(f"[DEBUG] Empty result. Original start: {ori_text[:100]}...")
            return f"ERROR_EMPTY_AFTER_CLEAN \n {ori_text}"
        if " No gene mutations were identified." in clean_text:
            clean_text = clean_text.replace(" No gene mutations were identified", "")
        if " No genetic mutation data is available for this specimen." in clean_text:
            clean_text = clean_text.replace(" No genetic mutation data is available for this specimen.", "")
        if " No gene mutations are reported." in clean_text:
            clean_text = clean_text.replace("No gene mutations are reported.", "")
        if "No mutation data are available for this sample." in clean_text:
            clean_text = clean_text.replace("No mutation data are available for this sample.", "")
        if " No gene mutation data were provided." in clean_text:
            clean_text = clean_text.replace("No gene mutation data were provided.", "")
        if " No gene mutations were identified in this case." in clean_text:
            clean_text = clean_text.replace("No gene mutations were identified in this case.", "")
        if " No gene mutations are reported for this sample." in clean_text:
            clean_text = clean_text.replace("No gene mutations are reported for this sample.", "")
        if " no gene mutations are reported." in clean_text:
            clean_text = clean_text.replace("no gene mutations are reported.", "")
        if "No gene mutations were reported." in clean_text:
            clean_text = clean_text.replace("No gene mutations were reported.", "")
        if " no gene mutations were reported." in clean_text:
            clean_text = clean_text.replace("no gene mutations were reported.", "")
        if " No gene mutations were reported for this sample." in clean_text:
            clean_text = clean_text.replace("No gene mutations were reported for this sample.", "")
        clean_text = clean_text.replace("\u2011"," ")
        clean_text = clean_text.replace("\u202f","-")
        return clean_text.strip()

    except Exception as e:
        return f"ERROR_PROCESSING: {str(e)}"


def is_valid_result(res: str) -> bool:
    """Check whether an existing result is valid (non-empty and not an error message)."""
    if not res:
        return False
    # Treat results starting with ERROR as failed so they will be reprocessed
    if isinstance(res, str) and res.strip().startswith("ERROR"):
        return False
    return True

# ================= Main =================
# 155055
def main():
    # 1. CLI argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force re-process all IDs in range")
    parser.add_argument("--start", type=int, default=80000, required=False, help="Start index (inclusive)")
    parser.add_argument("--end", type=int, default=120000, required=False, help="End index (exclusive)")
    parser.add_argument("--part", type=str, default="part3", required=False, help="Suffix for output file (e.g., 'part1')")

    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    if not os.path.exists(INPUT_JSON):
        print(f"[ERROR] Input file not found: {INPUT_JSON}")
        return

    # 2. Load and sort raw data (ensures consistent ID ordering across workers)
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    all_items = sorted(raw_data.items())
    
    # 3. Determine current shard range
    start_idx = args.start
    end_idx = min(args.end, len(all_items)) if args.end else len(all_items)
    batch_items = all_items[start_idx:end_idx]

    # 4. Determine output path
    if args.part:
        current_output_json = OUTPUT_JSON_BASE.replace(".json", f"_{args.part}.json")
    else:
        current_output_json = OUTPUT_JSON_BASE
    current_tmp_json = current_output_json + ".tmp"

    # 5. Load existing results and identify remaining samples
    print(f"\n[SCAN] Checking existing progress in: {current_output_json}")
    full_results = load_existing_results(current_output_json)
    
    todo_list = []
    already_done_count = 0
    
    for sample_id, combined_text in batch_items:
        # Reprocess if missing, invalid/error, or --force is set
        if args.force or sample_id not in full_results or not is_valid_result(full_results[sample_id]):
            todo_list.append((sample_id, combined_text))
        else:
            already_done_count += 1

    print(f"==========================================")
    print(f"[INFO] Range: {start_idx} to {end_idx}")
    print(f"[INFO] Total IDs in this range: {len(batch_items)}")
    print(f"[INFO] Already processed (valid): {already_done_count}")
    print(f"[INFO] Remaining to process: {len(todo_list)}")
    print(f"==========================================\n")

    if not todo_list:
        print("[FINISH] All IDs in this range are already processed. Nothing to do.")
        return

    newly_processed_count = 0

    try:
        # 6. Process only pending samples
        for i, (sample_id, combined_text) in enumerate(todo_list):
            
            # 1-based progress counter for logging
            current_idx_display = i + 1

            clinical_text, gene_mutation = parse_entry(combined_text)
            user_prompt = USER_TEMPLATE.format(clinical_text=clinical_text, gene_mutation=gene_mutation)

            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    stop=[">>>>"], 
                    temperature=0.2,
                    max_tokens=8196,
                    frequency_penalty=1.2,
                )
                raw_content = resp.choices[0].message.content
                answer_full = extract_final_response(raw_content)
                
            except Exception as e:
                print(f"[WARN] {sample_id}: {e}")
                answer_full = f"ERROR: {e}"

            # Update in-memory results
            full_results[sample_id] = answer_full
            newly_processed_count += 1
            
            print(f"[{current_idx_display}/{len(todo_list)}] ID: {sample_id} done.")

            # Periodic checkpoint save
            if newly_processed_count % SAVE_INTERVAL == 0:
                save_file_atomic(current_output_json, current_tmp_json, full_results)
                print(f"--- Progress Saved ({newly_processed_count} new) ---")

    except KeyboardInterrupt:
        print("\n[STOP] User interrupted. Saving progress...")
    except Exception as e:
        print(f"\n[CRITICAL] Error: {e}")
    finally:
        if newly_processed_count > 0:
            save_file_atomic(current_output_json, current_tmp_json, full_results)
            print(f"[FINALIZE] Saved {newly_processed_count} items. Total count in file: {len(full_results)}")
        else:
            print("No new data was processed.")

if __name__ == "__main__":
    main()
