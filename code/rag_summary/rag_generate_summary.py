#!/usr/bin/env python3
# Copyright 2026 Tencent AI for Life Sciences Lab (The O-MIX Authors).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Retrieval-augmented clinical summary generation pipeline using PubMed abstracts,
# BGE-large dense retrieval, BGE cross-encoder reranking, and DeepSeek-BFT LLM.

"""
Local LLM query expansion + PubMed retrieval + reranking (standalone script).

Features:
1) Load jsonl / part jsonl corpus files under data/Pubmed_RAG
2) Expand the user question into 3-4 retrieval-friendly queries using a local generative LLM
3) Run multi-query dense retrieval with a local embedding model, merging and deduplicating results
4) Rerank candidates using a local cross-encoder reranker and take top-k
5) Provide the reranked context to the local LLM to generate the final answer

Example:
python rag_generate_summary.py \
  --pubmed_dir ../../data/Pubmed_RAG \
  --query_model_path ../pretrain/save/deepseek_bft \
  --dense_model_path BAAI/bge-large-en-v1.5 \
  --reranker_model_path BAAI/bge-reranker-large \
  --case T136
"""

from __future__ import annotations
from tqdm import tqdm
import argparse
import glob
import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TextIteratorStreamer,
)

def parse_patient_input(text: str) -> Dict[str, str]:
    """Regex-based parser extracting five structured dimensions (profile / treatment / score / pathways / rank+outcome)."""
    data = {
        "profile": "",
        "treatment": "",
        "score": "",
        "score_val": 0.0,
        "pathways": "",
        "rank": "",          # Model prediction rank, e.g. "25/29"
        "lymph_rank": "",    # Lymphocyte density (TIL) rank, e.g. "19/28"
        "outcome": "",       # e.g. "pCR" or "RD"
        "case_id": "",       # e.g. "T136"
    }
    
    # Match each section via regex
    import re
    profile_match = re.search(r'Patient profile information:(.*?)(?=Treatment:|$)', text, re.IGNORECASE | re.DOTALL)
    treatment_match = re.search(r'Treatment:(.*?)(?=Model prediction score|Model prediction rank|Important pathway|$)', text, re.IGNORECASE | re.DOTALL)
    score_match = re.search(r'Model prediction score.*?:\s*([\d\.]+)', text, re.IGNORECASE)
    pathway_match = re.search(r'Important pathway and genes:(.*?)(?=$)', text, re.IGNORECASE | re.DOTALL)

    # Parse rank / outcome / case_id.
    # Note: inputs may contain both "Model prediction rank: 1/29" and "Lymphocyte density rank: 19/28";
    # `rank` specifically refers to the model prediction rank, so require the "Model prediction" prefix
    # to prevent accidentally matching the TIL rank.
    rank_match = re.search(r'Model\s+prediction\s+rank\s*[:=]\s*(\d+\s*/\s*\d+)', text, re.IGNORECASE)
    # Lymphocyte density rank (TIL rank), parsed separately for independent reference.
    lymph_rank_match = re.search(r'Lymphocyte\s+density\s+rank\s*[:=]\s*(\d+\s*/\s*\d+)', text, re.IGNORECASE)
    outcome_match = re.search(r'(?:predicted\s+)?outcome\s*[:=]\s*([A-Za-z\-]+)', text, re.IGNORECASE)
    case_match = re.search(r'\b(case\s*id|patient\s*id)\s*[:=]\s*([A-Za-z0-9_\-]+)', text, re.IGNORECASE)

    if profile_match: data["profile"] = profile_match.group(1).strip()
    if treatment_match: data["treatment"] = treatment_match.group(1).strip()
    if score_match: 
        data["score"] = score_match.group(1).strip()
        try:
            data["score_val"] = float(data["score"])
        except ValueError:
            pass
    if pathway_match: data["pathways"] = pathway_match.group(1).strip()
    if rank_match: data["rank"] = rank_match.group(1).replace(" ", "")
    if lymph_rank_match: data["lymph_rank"] = lymph_rank_match.group(1).replace(" ", "")
    if outcome_match: data["outcome"] = outcome_match.group(1).strip()
    if case_match: data["case_id"] = case_match.group(2).strip()
    
    return data


# ============================================================================
# Knowledge facts: generic + conditionally triggered
# Kept here instead of inline in prompt strings so that:
#   - prompt templates remain case-agnostic
#   - each case injects only input-relevant facts (triggered by keywords)
#   - adding/updating facts only edits this table, not the prompts
# Triggers: case-insensitive regexes; activates if any matches
# ============================================================================
GENERIC_KEY_FACTS: List[str] = [
    "Direction (up/down, Th1 vs Th2, activated vs suppressed) is NOT given in the input. Use neutral wording ('dysregulation', 'altered signaling'). Do NOT invent a direction.",
    "Do NOT swap one gene's biology for another (e.g., do not write CCL5 effects under CCL28). Describe only the SPECIFIC gene that is in the input.",
    "Do NOT fabricate a citation. If no retrieved paper directly supports a claim, either state the claim as canonical knowledge WITHOUT a [N] marker, or drop the claim. Never paste an unrelated [N] just because the paper appears in the list.",
    "KEGG umbrella terms (e.g., 'Pathways in cancer', 'Staphylococcus aureus infection', 'Cornified envelope formation') are NOT literal. Translate them into cancer-relevant biology (immune signaling, EMT, etc.) using the gene list, not the pathway name.",
]

CONDITIONAL_KEY_FACTS: List[Dict[str, Any]] = [
    {
        "triggers": [r'\bMAP3K1\b'],
        "text": "MAP3K1 in breast cancer is predominantly loss-of-function (frameshift/nonsense/splice). Do NOT describe MAP3K1 as 'overexpressed', 'activated', 'amplified', or as 'activates MAPK/ERK signaling' — those framings contradict the input. If a retrieved paper discusses MAP3K1 expression/activation (e.g., in HR+/HER2- tumors), do NOT transfer that biology to this LOF case.",
    },
    {
        "triggers": [r'\bTP53\b', r'\bp53\b'],
        "text": "TP53 in TNBC is a paradox: aggressive tumor biology, but often MORE chemo-sensitive (lost G1/S checkpoint → mitotic catastrophe under DNA-damaging agents). Don't write 'TP53 mutation = resistance' without qualifying for subtype.",
    },
    {
        "triggers": [r'\bKRT18\b', r'cornified\s+envelope'],
        "text": "KRT18 = luminal epithelial marker. In breast tumors, cornified-envelope dysregulation means EMT / loss of luminal phenotype, NOT skin keratinization.",
    },
    {
        "triggers": [r'\bEZH2\b', r'\bpolycomb\b', r'\bPRC2\b'],
        "text": "EZH2 paradox: EZH2-mediated silencing of DNA-repair genes (e.g., BRCA1) makes the tumor MORE sensitive to anthracyclines, NOT more resistant. EZH2-driven chemoresistance acts via BTIC / stemness, not via 'loss of DNA repair'.",
    },
    {
        "triggers": [r'\bWnt\b'],
        "text": "Wnt signaling in breast cancer: stem-cell / EMT-associated. Direction (active vs blocked) is not given — use neutral wording.",
    },
    {
        "triggers": [r'\bcAMP\b'],
        "text": "cAMP signaling: highly context-dependent in breast cancer (can be pro- or anti-tumor depending on receptor/cell state). Stay neutral.",
    },
    {
        "triggers": [r'\bTh1\b', r'\bTh2\b', r'Th1\s*and\s*Th2'],
        "text": "Th1/Th2 differentiation: the input does NOT tell you which side dominates. Do NOT write 'Th2-dominant' or 'Th1-skewed' without evidence. Use neutral 'dysregulated T-helper differentiation'.",
    },
    {
        "triggers": [r'\bchemokine\b', r'\bCCL\d+\b', r'\bCXCL\d+\b'],
        "text": "Chemokine signaling: effects on tumor depend on which exact ligand (CXCL12 vs CCL5 vs CCL28 do different things). Describe ONLY the specific ligand listed in the input.",
    },
    {
        "triggers": [r'lymphocyte\s+density', r'\bTIL\b', r'lymph[_\s-]*KDE'],
        "text": "TIL / lymphocyte density in TNBC: high TIL → predicts pCR, low TIL → predicts RD. This is canonical biology and may be stated WITHOUT a literature citation. Only attach [N] if a retrieved paper specifically studies TIL/lymphocyte density. If the input gives a numerical density value WITHOUT a rank or cohort anchor, do NOT call it 'low' or 'high' on your own — say 'value = X, cohort context not provided'.",
    },
    {
        "triggers": [r'lysine\s+degradation'],
        "text": "Lysine degradation (KEGG) in cancer is mostly histone H3K methylation/demethylation (EZH2 / KMT2 / KDM family) — NOT amino acid metabolism. Attribute H3K function to EZH2 (PRC2), not to BBOX1 / DHTKD1 / PLOD1.",
    },
    {
        "triggers": [r'\bErbB\b', r'\bHER2\b'],
        "text": "ErbB family signaling: drives proliferation/survival; in HER2-negative tumors this pathway is usually less dominant. Do NOT assume HER2-driven biology when the receptor status is HER2-negative.",
    },
    {
        "triggers": [r'staphylococcus\s+aureus'],
        "text": "KEGG 'Staphylococcus aureus infection' on tumor data is NOT an actual infection — the genes listed (C1Q, FCGR, HLA-DQ) represent complement / Fcγ / antigen-presentation immune signaling. Interpret as innate/adaptive immune activity, not bacterial disease.",
    },
    {
        "triggers": [r'grade[\s-]*1\b', r'grade[\s-]*I\b'],
        "text": "Histological grade 1 = low proliferation; in breast cancer this generally predicts LOWER pCR (less chemo-sensitivity). Don't claim 'grade 1 favors pCR'.",
    },
    {
        "triggers": [r'grade[\s-]*2\b', r'grade[\s-]*II\b'],
        "text": "Histological grade 2 = intermediate proliferation; it is a NEUTRAL signal for pCR. Do NOT claim 'grade 2 strongly favors pCR' — that requires grade 3.",
    },
    {
        "triggers": [r'grade[\s-]*3\b', r'grade[\s-]*III\b'],
        "text": "Histological grade 3 = high proliferation; in TNBC this generally predicts HIGHER pCR under standard chemotherapy.",
    },
]


def build_relevant_facts(patient_text: str) -> str:
    """Select relevant facts from patient input and format them as a bulleted block for prompts.

    The returned string already prefixes each item with '- ' and can be placed directly under [Key facts].
    """
    facts: List[str] = list(GENERIC_KEY_FACTS)
    for entry in CONDITIONAL_KEY_FACTS:
        for pat in entry["triggers"]:
            if re.search(pat, patient_text, flags=re.IGNORECASE):
                facts.append(entry["text"])
                break
    return "\n                - ".join([""] + facts).lstrip("\n")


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


def normalize_l2(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def get_record_text(item: Dict[str, Any]) -> str:
    title = str(item.get("title", ""))
    content = str(item.get("contents") or item.get("content") or item.get("text") or "")
    return join_title_content(title, content)


def load_pubmed_records(pubmed_dir: str, max_docs: Optional[int] = None) -> List[Dict[str, Any]]:
    base = Path(pubmed_dir)
    if not base.exists():
        raise FileNotFoundError(f"Directory does not exist: {pubmed_dir}")

    part_files = sorted(glob.glob(str(base / "*.part*.jsonl")))
    files = part_files if part_files else sorted(glob.glob(str(base / "*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No jsonl files found in directory: {pubmed_dir}")

    records: List[Dict[str, Any]] = []
    running_id = 0
    for fpath in tqdm(files):
        source_name = os.path.basename(fpath)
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


class LocalQueryExpander:
    """Generates 3-4 retrieval queries using a local causal language model."""

    def __init__(self, model_path: str, device: str = "auto", max_new_tokens: int = 4096):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if device == "cpu":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, trust_remote_code=True, torch_dtype=torch.float32
            )
            self.model.to("cpu")
            self.model_device = "cpu"
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self.model_device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model.eval()

    def _generate_text(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.15,
        top_p: float = 0.9,
    ) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.model_device != "cpu":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                repetition_penalty=1.05,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def expand(self, question: str, n: int = 4) -> List[str]:
        n = max(3, min(4, int(n)))
        prompt = (
            "You are a biomedical literature retrieval assistant.\n"
            "Given the user question, generate exactly "
            f"{n} diverse retrieval-friendly search queries.\n"
            "Output ONLY a JSON array of strings.\n\n"
            f"Question: {question}\n"
        )
        text = self._generate_text(prompt, max_new_tokens=self.max_new_tokens, temperature=0.35, top_p=0.9)

        # Prefer parsing as a JSON array
        try:
            left = text.find("[")
            right = text.rfind("]")
            if left != -1 and right != -1 and right > left:
                arr = json.loads(text[left:right + 1])
                if isinstance(arr, list):
                    items = [str(x).strip() for x in arr if str(x).strip()]
                    if items:
                        return items[:n]
        except Exception:
            pass

        # Fallback: split by newlines or semicolons
        candidates: List[str] = []
        for line in re.split(r"\n+|;\s*", text):
            line = re.sub(r"^\s*[-*\d\.\)]\s*", "", line).strip().strip('"')
            if len(line) >= 10:
                candidates.append(line)
        candidates = list(dict.fromkeys(candidates))
        return candidates[:n] if candidates else [question]

    def expand_custom(self, prompt: str, n: int = 2) -> List[str]:
        n = max(1, min(4, int(n)))
        strict_prompt = prompt + "\n\nCRITICAL INSTRUCTION: Do NOT output JSON. Skip lengthy explanations. You MUST wrap each of your final PubMed search queries exactly within <query> and </query> tags. \nExample:\n<query>TP53 mutation breast cancer prognosis</query>\n<query>taxane resistance mechanisms</query>" 
        
        actual_max_tokens = max(self.max_new_tokens, 1536) 
        text = self._generate_text(strict_prompt, max_new_tokens=actual_max_tokens, temperature=0.35, top_p=0.9)

        import re
        
        # --- Core fix: upfront cleanup of raw reasoning tags ---
        # 1. Remove complete <think>...</think> blocks
        text_clean = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
        # 2. If truncated mid-thought (unclosed <think>), strip everything from <think> onward
        text_clean = re.sub(r'<think>.*', '', text_clean, flags=re.DOTALL | re.IGNORECASE).strip()
        # 3. If the model emits an orphan </think>, keep only the content after it
        if "</think>" in text_clean:
            text_clean = text_clean.split("</think>")[-1].strip()

        # --- Extract queries from the cleaned text ---
        matches = re.findall(r'<query>(.*?)</query>', text_clean, flags=re.IGNORECASE | re.DOTALL)
        candidates = [m.strip().strip('"\'') for m in matches if len(m.strip()) > 5]
        
        # Fallback extraction
        if not candidates:
            for line in re.split(r"\n+", text_clean):
                line = re.sub(r"^\s*[-*\d\.\)]\s*", "", line).strip().strip('"\'')
                if len(line) >= 10 and not line.lower().startswith(("okay", "alright", "first", "step", "the patient", "understand", "i need", "i should", "wait", "let me", "here")):
                    candidates.append(line)
                    
        candidates = list(dict.fromkeys(candidates))
        return candidates[:n] if candidates else []

class LocalAnswerGenerator:
    """Answers questions using a local generative LLM grounded in retrieved context."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        max_new_tokens: int = 4096,
        shared_expander: Optional[LocalQueryExpander] = None,
    ):
        self.max_new_tokens = max_new_tokens
        if shared_expander is not None:
            self.tokenizer = shared_expander.tokenizer
            self.model = shared_expander.model
            self.model_device = shared_expander.model_device
        else:
            if model_path is None:
                raise ValueError("model_path and shared_expander cannot both be None")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if device == "cpu":
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path, trust_remote_code=True, torch_dtype=torch.float32
                )
                self.model.to("cpu")
                self.model_device = "cpu"
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto",
                )
                self.model_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.eval()

    def _build_context(self, docs: List[Dict[str, Any]], max_context_chars: int = 9000) -> str:
        blocks: List[str] = []
        total = 0
        for i, d in enumerate(docs, 1):
            # Prefer globally assigned document index; fall back to loop index
            idx = d.get("global_idx", i)
            title = str(d.get("title", "")).strip()
            text = str(d.get("contents") or d.get("content") or d.get("text") or "").strip()
            source = str(d.get("__source_file", "N/A"))
            
            # Use uniform [1], [2] format
            block = f"[{idx}] title: {title}\nsource: {source}\ncontent: {text}\n"
            
            if total + len(block) > max_context_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n".join(blocks)

    def answer(self, question: str, docs: List[Dict[str, Any]], stream: bool = False) -> str:
        context = self._build_context(docs)
        prompt = (
            "You are a biomedical QA assistant. Answer the user question based ONLY on the provided retrieved evidence.\n"
            "Context format: [Doc ID] Title ... Content ...\n"
            "Instructions:\n"
            "1. Cite the source ID (e.g., [1], [2]) at the end of the sentence when you use information from that document.\n"
            "2. If multiple sources support a statement, use [1, 2, 3].\n"
            "3. Do not generate a 'References' section yourself; just generate the main text with inline citations.\n"
            "4. Keep the answer concise, professional, and factual.\n\n"
            f"Question:\n{question}\n\n"
            f"Retrieved Evidence:\n{context}\n\n"
            "Answer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.model_device != "cpu":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        generate_kwargs = dict(
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=1.05,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        if stream:
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            generation_inputs = dict(inputs)
            generation_inputs.update(generate_kwargs)
            generation_inputs["streamer"] = streamer

            worker = threading.Thread(
                target=self.model.generate,
                kwargs=generation_inputs,
                daemon=True,
            )
            worker.start()

            print("\n========== Final Answer (streaming) ==========")
            pieces = []
            for token_text in streamer:
                print(token_text, end="", flush=True)
                pieces.append(token_text)
            print("")  # newline
            worker.join()
            generated_text = "".join(pieces).strip()
        else:
            with torch.no_grad():
                output_ids = self.model.generate(**inputs, **generate_kwargs)
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # --- Modification 2: programmatically append the formatted reference list ---
        # More accurate than letting the LLM generate titles verbatim
        ref_section = "\n\nReferences:\n"
        for i, d in enumerate(docs, 1):
            title = d.get("title", "No Title").replace("\n", " ")
            pmid = d.get("PMID", "N/A")  # Extract PMID, defaulting to N/A if absent
            source = d.get("__source_file", "Unknown Source")
            # Format example: [1] Current concepts... (PMID: 205131)
            ref_section += f"[{i}] {title} (PMID: {pmid}) (Source: {source})\n"
        
        final_answer = generated_text + ref_section
        
        final_answer = generated_text + ref_section
        
        # When streaming, print the References section after the streamed body completes
        if stream:
            print(ref_section)

        return final_answer
    
    def answer_subtask(self, task_instruction: str, docs: List[Dict[str, Any]], stream: bool = False) -> str:
        """Generate a domain sub-summary anchored to the patient's facts, extracting general mechanisms without misattribution."""
        context = self._build_context(docs)
        prompt = (
            "You are a rigorous biological data extractor. Analyze the retrieved scientific documents against the provided PATIENT FACTS.\n\n"
            f"{task_instruction}\n\n"
            "CRITICAL RULES:\n"
            "1. NO FICTION: Do not invent patient characteristics (age, mutations, drugs) beyond what is in PATIENT FACTS.\n"
            "2. CITATIONS: Cite the exact source ID (e.g., [1], [2]) immediately after using its information. Never write '[citation needed]'.\n"
            "3. NO REFERENCES LIST at the bottom.\n"
            "4. NO disclaimer fluff: do not write 'evidence does not directly link', 'remains unclear', 'more research needed'. Just describe biology + cite + state concordance with the prediction in one phrase.\n\n"
            f"[Retrieved Evidence]\n{context}\n\n"
            "Analysis:"
        )
        raw_output = self._generate_wrapper(prompt, stream)
        
        import re
        clean_output = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL | re.IGNORECASE).strip()
        clean_output = re.sub(r'<think>.*', '', clean_output, flags=re.DOTALL | re.IGNORECASE).strip()
        if "</think>" in clean_output:
            clean_output = clean_output.split("</think>")[-1].strip()

        # Trim verbalized thinking preamble: slice from the first bold heading line (**...**)
        heading_match = re.search(r'^\s*\*\*[^*]+\*\*\s*:?\s*$', clean_output, flags=re.MULTILINE)
        if heading_match:
            clean_output = clean_output[heading_match.start():]

        # Soft-remove placeholders like [citation needed]
        clean_output = re.sub(r'\s*\[citation needed\]\s*', ' ', clean_output, flags=re.IGNORECASE)
        clean_output = re.sub(r'\s*\(no citation\)\s*', ' ', clean_output, flags=re.IGNORECASE)

        return clean_output.strip()

    def generate_final(self, synthesis_prompt: str, stream: bool = False) -> str:
        """Plain text generation without attaching raw docs (knowledge is already integrated in sub-summaries)."""
        return self._generate_wrapper(synthesis_prompt, stream)

    def critique_report(
        self,
        raw_input: str,
        sub_summaries_text: str,
        draft: str,
        relevant_facts: str = "",
        stream: bool = False,
    ) -> str:
        """Run a single self-critique and rewrite pass on the generated final report.
        Keeps the critique prompt concise, checking only the most common errors and citation-claim alignment."""
        facts_block = ""
        if relevant_facts:
            facts_block = f"""
[Canonical facts to enforce]
- {relevant_facts}
"""

        critique_prompt = f"""You wrote a draft clinical report. Check it once and produce the corrected final version.

[Patient Input]
{raw_input}

[Sub-Reports (the source of citations)]
{sub_summaries_text}
{facts_block}
[Your Draft Report]
{draft}

[Check these items and fix them]
1. CITATIONS: KEEP every [N] marker from the draft AS-IS. Do NOT remove, add, or renumber any [N]. The draft's citations are final.
2. NO PLACEHOLDERS: Strip every literal "[citation needed]" / "(no citation)" string. Rephrase or drop the claim.
3. REVERSE-LOGIC: If the draft says "impaired DNA repair causes resistance" or similar, FLIP IT — impaired DNA repair makes tumors MORE sensitive to anthracyclines. EZH2-driven chemoresistance is via stemness / BTIC, not via "loss of DNA repair".
4. WRONG GENE: If the draft uses one gene's biology under another's name (e.g., CCL5 effects under CCL28), rewrite using only the gene that appears in the input.

[Output rules — strict]
- If you need to think, put EVERY thought inside a single <think>...</think> block at the very top. Anything outside <think>...</think> must be the report itself.
- The first VISIBLE line of your output (i.e. the first line OUTSIDE any <think> block) MUST be the literal string `### 1. Patient & Prediction Summary`. Do NOT prefix with "Here is the corrected report", "Alright", "Let me start", instruction echoes, bullet lists, or any other prose.
- Output the full corrected report EXACTLY ONCE. Do not echo the draft. Do not output two versions.
- Use exactly these four headings: `### 1. Patient & Prediction Summary`, `### 2. Genetic & Biological Basis`, `### 3. Pathway & Microenvironment Basis`, `### 4. Interpretive Conclusion`. After Section 4 ends, STOP generating.
"""
        corrected = self._generate_wrapper(critique_prompt, stream)
        return corrected


    def _generate_wrapper(self, prompt: str, stream: bool) -> str:
        """Supports streaming output while suppressing <think> reasoning blocks in real time."""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.model_device != "cpu":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        generate_kwargs = dict(
            do_sample=True, temperature=0.2, top_p=0.9, max_new_tokens=self.max_new_tokens,
            repetition_penalty=1.05, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
        )

        if stream:
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation_inputs = dict(inputs, **generate_kwargs, streamer=streamer)
            worker = threading.Thread(target=self.model.generate, kwargs=generation_inputs, daemon=True)
            worker.start()
            
            pieces = []
            in_think_block = False
            buffer = ""

            for token_text in streamer:
                pieces.append(token_text)
                buffer += token_text
                
                # Detect entry into reasoning block
                if "<think>" in buffer and not in_think_block:
                    in_think_block = True
                    # Print any text preceding <think>
                    pre_text = buffer.split("<think>")[0]
                    if pre_text: print(pre_text, end="", flush=True)
                    # Retain unprocessed portion
                    buffer = buffer[buffer.find("<think>"):] 
                    
                # Detect exit from reasoning block
                elif "</think>" in buffer and in_think_block:
                    in_think_block = False
                    # Discard reasoning text and keep content after </think>
                    buffer = buffer.split("</think>")[-1]
                    if buffer:
                        print(buffer, end="", flush=True)
                        buffer = ""  # Clear buffer after printing
                        
                # Normal printing state
                elif not in_think_block:
                    # Buffer briefly to avoid splitting partial tags like "<th" + "ink>"
                    if "<" not in buffer:
                        print(buffer, end="", flush=True)
                        buffer = ""
                        
            # Flush any trailing buffered text
            if not in_think_block and buffer:
                # Filter out any stray tags
                clean_buf = buffer.replace("<think>", "").replace("</think>", "")
                print(clean_buf, end="", flush=True)
                
            print("")
            worker.join()
            return "".join(pieces).strip()
        else:
            with torch.no_grad():
                output_ids = self.model.generate(**inputs, **generate_kwargs)
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ============================================================================
# ContextFilter: post-rerank LLM-based subtype / disease / direction guard.
# Problem solved: reranking only evaluates semantic similarity and does not check
# whether a paper's subtype/treatment context matches the patient, which can cause
# HR+/HER2- papers to be cited for TNBC patients or hypopharyngeal cancer papers
# for breast cancer patients.
# Usage: runs a lightweight binary check (KEEP/DROP + one-line reason) per candidate.
# Short input and output (~30 tokens), keeping latency manageable (~15 candidates x 2 domains = ~30 calls/case).
# ============================================================================
class ContextFilter:
    """Post-rerank context guard. Drops papers whose subtype/disease/treatment/
    mechanism direction does NOT match the patient context.

    Implemented as N independent binary LLM judgements (one per candidate paper).
    Designed for weak LLMs: each call is a tiny prompt with a STRICT 2-line output
    format ("VERDICT: KEEP|DROP\\nREASON: ...").
    """

    def __init__(
        self,
        generator: "LocalAnswerGenerator",
        max_abstract_chars: int = 8192,
    ):
        self.gen = generator
        self.max_abstract_chars = max_abstract_chars

    @staticmethod
    def build_patient_context(parsed_data: Dict[str, Any]) -> str:
        """Compact patient context string for the filter prompt.

        Strategy:
          1) Run a deterministic regex extractor over the raw profile/treatment
             text to surface the EXPLICIT facts (mutations / receptors / subtype /
             treatment classes / TIL).  These go at the TOP of the patient
             context as a fixed-format "EXPLICIT FACTS" block.  Reason: the
             downstream LLM tends to skim the long PROFILE paragraph and
             occasionally misses an inline gene name (e.g. "harbors a mutation
             in TP53"), then writes a wrong DROP reason like "TP53 status not
             provided".  By placing the extracted facts at the top in a
             skimmable bullet form, that failure mode goes away — without us
             overriding the LLM's own KEEP/DROP judgement.
          2) Then keep the original PROFILE / TREATMENT text verbatim below,
             so the LLM still has the full narrative for nuanced calls.
        """
        profile = (parsed_data.get("profile") or "").strip()
        treatment = (parsed_data.get("treatment") or "").strip()
        full_text = f"{profile}\n{treatment}"

        # --- Deterministic fact extraction (regex over verbatim input) ---
        import re as _re
        # Strategy: split text by sentence, scan each sentence; if the
        # sentence contains BOTH a mutation context word (mutation/harbors/LOF/
        # deletion/...) AND one or more whitelisted gene symbols, mark all
        # those genes as mutated. Avoids regex-greedy bugs of single-pass
        # adjacency matching.
        mut_gene_whitelist = (
            "TP53|BRCA1|BRCA2|MAP3K1|PIK3CA|PTEN|AKT1|CDH1|GATA3|MAP2K4|"
            "MYC|MDM2|CCND1|RB1|ESR1|NOTCH1|NOTCH2|JAK1|JAK2|STAT3|"
            "MLL3|KMT2C|KMT2D|EZH2|ARID1A|ARID1B|RUNX1|FOXA1|SPOP|"
            "MAP3K13|NF1|CHEK2|ATM|PALB2|RAD51|FGFR1|FGFR2|FGFR3|FGFR4"
        )
        mut_ctx_pat = _re.compile(
            r"\b(mutation[s]?|mutated|harbors|harboring|loss[-\s]of[-\s]function|"
            r"LOF|deletion[s]?|deleted|amplification[s]?|amplified|"
            r"inactivation[s]?|inactivated|truncation[s]?|truncated|"
            r"missense|nonsense|frameshift)\b",
            _re.IGNORECASE,
        )
        gene_pat = _re.compile(rf"\b({mut_gene_whitelist})\b", _re.IGNORECASE)
        mutation_hits = set()
        # Split into sentences (rough: by . ! ? \n). Keep semicolons intact.
        sentences = _re.split(r"[.!?\n]", full_text)
        for sent in sentences:
            if not mut_ctx_pat.search(sent):
                continue
            for m in gene_pat.finditer(sent):
                mutation_hits.add(m.group(1).upper())
        mutation_hits = sorted(mutation_hits)

        # Receptors / subtype — handle BOTH orders ("ER-negative" and "negative ER")
        receptors = []
        # ER
        if _re.search(r"\b(?:ER|estrogen[-\s]*receptor)[\s\-/]*(?:negative|\-)\b",
                      full_text, _re.IGNORECASE) or \
           _re.search(r"\bnegative\s+ER\b", full_text, _re.IGNORECASE) or \
           _re.search(r"negative\s+ER\s*/\s*HER2\s+status", full_text, _re.IGNORECASE) or \
           _re.search(r"ER[\s\-/]*HER2[\s\-/]*negative", full_text, _re.IGNORECASE):
            receptors.append("ER-negative")
        elif _re.search(r"\b(?:ER|estrogen[-\s]*receptor)[\s\-/]*(?:positive|\+)\b",
                        full_text, _re.IGNORECASE):
            receptors.append("ER-positive")
        # PR
        if _re.search(r"\b(?:PR|progesterone[-\s]*receptor)[\s\-/]*(?:negative|\-)\b",
                      full_text, _re.IGNORECASE) or \
           _re.search(r"\bnegative\s+PR\b", full_text, _re.IGNORECASE):
            receptors.append("PR-negative")
        elif _re.search(r"\b(?:PR|progesterone[-\s]*receptor)[\s\-/]*(?:positive|\+)\b",
                        full_text, _re.IGNORECASE):
            receptors.append("PR-positive")
        # HER2
        if _re.search(r"\bHER2[\s\-/]*(?:negative|\-)\b",
                      full_text, _re.IGNORECASE) or \
           _re.search(r"negative\s+(?:ER\s*/\s*)?HER2\s+status",
                      full_text, _re.IGNORECASE) or \
           _re.search(r"ER[\s\-/]*HER2[\s\-/]*negative",
                      full_text, _re.IGNORECASE):
            receptors.append("HER2-negative")
        elif _re.search(r"\bHER2[\s\-/]*(?:positive|\+)\b",
                        full_text, _re.IGNORECASE):
            receptors.append("HER2-positive")

        subtype_hits = []
        for sub in ["basal-like", "basal", "luminal A", "luminal B", "luminal",
                    "triple-negative", "TNBC", "HER2-enriched"]:
            if _re.search(rf"\b{_re.escape(sub)}\b", full_text, _re.IGNORECASE):
                subtype_hits.append(sub)
                break  # only need one strongest match

        # Treatment classes
        tx_hits = []
        for tx, label in [
            (r"\banthracycline", "anthracycline"),
            (r"\btaxane", "taxane"),
            (r"\bplatinum|\bcarboplatin|\bcisplatin", "platinum"),
            (r"\bcyclophosphamide", "cyclophosphamide"),
            (r"\btrastuzumab|\banti[-\s]*HER2", "anti-HER2"),
            (r"\bpembrolizumab|\bpd[-\s]*1|\bpd-l1|\bimmunotherapy|\bcheckpoint inhibitor", "immunotherapy"),
            (r"\btamoxifen|\baromatase inhibitor|\bendocrine", "endocrine"),
        ]:
            if _re.search(tx, full_text, _re.IGNORECASE):
                tx_hits.append(label)
        # Negative anti-HER2 mention overrides positive
        if _re.search(r"excluding anti[-\s]*HER2|no anti[-\s]*HER2|without anti[-\s]*HER2",
                      full_text, _re.IGNORECASE):
            tx_hits = [t for t in tx_hits if t != "anti-HER2"]
            tx_hits.append("NO anti-HER2 (excluded)")

        # TIL mention
        til_note = ""
        m_til = _re.search(
            r"(lymphocyte density|TIL[s]?|tumor[\-\s]*infiltrating lymphocyte[s]?)",
            full_text, _re.IGNORECASE,
        )
        if m_til:
            til_note = "TIL/lymphocyte density value provided in patient input"

        # Build EXPLICIT FACTS block
        facts_lines = []
        facts_lines.append(
            "EXPLICIT MUTATIONS: " + (", ".join(mutation_hits) if mutation_hits else "(none parsed)")
        )
        facts_lines.append(
            "EXPLICIT RECEPTORS: " + (", ".join(receptors) if receptors else "(none parsed)")
        )
        facts_lines.append(
            "EXPLICIT SUBTYPE: " + (subtype_hits[0] if subtype_hits else "(not stated)")
        )
        facts_lines.append(
            "EXPLICIT TREATMENT CLASSES: " + (", ".join(tx_hits) if tx_hits else "(none parsed)")
        )
        if til_note:
            facts_lines.append(f"EXPLICIT TIL: {til_note}")
        facts_block = "\n".join(facts_lines)

        return (
            f"[EXPLICIT FACTS — extracted verbatim from patient input; "
            f"do NOT claim these are 'not provided']\n"
            f"{facts_block}\n\n"
            f"[FULL PATIENT INPUT]\n"
            f"PROFILE: {profile[:800]}\n"
            f"TREATMENT: {treatment[:200]}"
        )

    def filter(
        self,
        candidates: List[Dict[str, Any]],
        patient_ctx: str,
        domain_focus: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run the filter on a list of candidate docs.

        Returns:
            kept:      candidates with verdict == "KEEP" (order preserved)
            decisions: list of {global_idx, pmid, title, verdict, reason}
                       in the same order as the input candidates — for auditing.
        """
        kept: List[Dict[str, Any]] = []
        decisions: List[Dict[str, Any]] = []
        for doc in candidates:
            verdict, reason = self._judge_one(doc, patient_ctx, domain_focus)
            decisions.append({
                "pmid": doc.get("PMID"),
                "title": (doc.get("title") or "")[:160],
                "verdict": verdict,
                "reason": reason,
                "rerank_score": float(doc.get("rerank_score", 0.0)),
            })
            if verdict == "KEEP":
                kept.append(doc)
        return kept, decisions

    def _judge_one(
        self,
        doc: Dict[str, Any],
        patient_ctx: str,
        domain_focus: str,
    ) -> Tuple[str, str]:
        title = (doc.get("title") or "").strip()
        abstract = (
            doc.get("contents") or doc.get("content") or doc.get("text") or ""
        ).strip()
        abstract = abstract[: self.max_abstract_chars]

        prompt = f"""You are a strict context-matcher for clinical RAG. Decide whether the candidate paper is contextually relevant to the patient described below.

[Patient Context]
{patient_ctx}

[Domain Focus]
{domain_focus}

[Candidate Paper]
Title: {title}
Abstract: {abstract}

Decide KEEP or DROP using these rules. When in doubt, prefer DROP — a wrong inclusion is more harmful than a missed paper.

============ READ EXPLICIT FACTS BLOCK FIRST ============
Before writing any DROP reason, read the [EXPLICIT FACTS] block above. It lists
mutations / receptors / subtype / treatment that ARE explicitly written in the
patient input (extracted verbatim by a regex pre-parser). You must NOT write
DROP reasons like "X status not provided" / "X is not mentioned" if X appears
in EXPLICIT MUTATIONS, EXPLICIT RECEPTORS, EXPLICIT SUBTYPE, or EXPLICIT
TREATMENT CLASSES. If a paper's relevance hinges on a feature that IS in the
explicit facts, the correct verdict is KEEP (or DROP for a different reason).

============ DROP RULES ============
DROP if ANY of these apply:
- DIFFERENT CANCER: paper is about a different cancer (e.g., hypopharyngeal, lung, colorectal, head-and-neck, prostate) while the patient has breast cancer.
- WRONG SUBTYPE: paper's tumor subtype clearly mismatches the patient (e.g., HR+/HER2-, luminal, or HR+ paper for a TNBC / ER-negative / basal patient; or TNBC paper for HR+/HER2+ patient). Cross-check against EXPLICIT RECEPTORS / EXPLICIT SUBTYPE — do NOT assume mismatch when the explicit facts already align.
- REVERSED DIRECTION: paper studies the OPPOSITE mechanism direction (e.g., paper is about gene OVEREXPRESSION / activation, but the patient input clearly says loss-of-function / inactivation, or vice versa).
- UNTRANSFERABLE TREATMENT: paper studies a treatment context that cannot be transferred to this patient (e.g., endocrine/tamoxifen resistance for an ER-NEGATIVE patient who receives only chemotherapy; or anti-HER2 therapy for a HER2-negative patient). Use EXPLICIT TREATMENT CLASSES to cross-check.

KEEP if the paper is generic enough to apply, OR if it directly matches the patient's cancer + subtype + treatment + mechanism direction. Specifically, if the paper's central topic is a gene / receptor / treatment class that IS in EXPLICIT FACTS, default to KEEP unless one of the DROP rules above clearly fires.

Output EXACTLY two lines and nothing else (no preamble, no <think>, no extra text):
VERDICT: KEEP
REASON: <one short sentence, max 25 words>

(or)

VERDICT: DROP
REASON: <one short sentence, max 25 words>
"""
        raw = self.gen._generate_wrapper(prompt, stream=False).strip()
        # Fallback: strip <think>...</think> blocks to prevent reasoning leaks
        raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

        verdict_match = re.search(
            r'VERDICT\s*[:=]\s*(KEEP|DROP)', raw, re.IGNORECASE
        )
        reason_match = re.search(
            r'REASON\s*[:=]\s*(.+?)(?:\n|$)', raw, re.IGNORECASE
        )
        # Default to KEEP on parse failure (conservative so parsing issues do not drop valid candidates)
        verdict = (
            verdict_match.group(1).upper() if verdict_match else "KEEP"
        )
        reason = (
            reason_match.group(1).strip() if reason_match else "(parse failed)"
        )
        reason = reason[:240]
        return verdict, reason


# ============================================================================
# ClaimVerifier: post-generation per-citation verification.
# Problem solved: even after ContextFilter cleans retrieval candidates, the LLM
# may still attach a contextually related paper with a different claim direction
# (e.g., a prognosis-only paper) to a specific claim (e.g., "TP53 mut -> pCR"),
# creating an inverted or mismatched citation.
#
# Mechanism:
#   - For each (sentence with [N], paper referenced by [N]) pair in the final report,
#     run a 2-line LLM check returning SUPPORTED / UNSUPPORTED.
#   - Strip unsupported [N] markers while preserving the sentence itself (avoiding
#     new hallucinations from rewriting).
#   - Multi-citation markers like [1,2,3] are verified individually, retaining only supported IDs.
#   - If all IDs in a marker are stripped, remove the marker and clean up extra spaces/punctuation.
#   - If all [N] markers in a sentence are stripped: keep the sentence in the
#     main body (as an uncited canonical statement) and record the claim text in
#     `dropped_sentences` so the caller can disclose it transparently in the Caveats section.
#
# Failure modes:
#   - False positive (verdict=SUPPORTED when unsupported): no worse than disabling the verifier
#   - False negative (verdict=UNSUPPORTED when supported): sentence remains without the citation,
#     preserving factuality with only minor presentation impact
#   - Net expected effect is therefore positive.
# ============================================================================
class ClaimVerifier:
    """Per-citation post-hoc verifier.

    For each (sentence-claim, single [N]) pair in the final report, ask the LLM
    to decide whether paper [N]'s abstract actually supports the claim.
    Unsupported [N] markers are STRIPPED; the claim text itself is preserved.
    """

    def __init__(
        self,
        generator: "LocalAnswerGenerator",
        max_abstract_chars: int = 8192,
    ):
        self.gen = generator
        self.max_abstract_chars = max_abstract_chars

    def verify_and_strip(
        self,
        report_text: str,
        global_docs: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        """Run verifier on report_text. Returns (modified_text, decisions_log, dropped_sentences).

        - global_docs: items must have `global_idx` (int) and `contents` (abstract);
                       used to look up the abstract for each [N].
        - dropped_sentences: sentence-level claims where all original [N] citations were judged
          UNSUPPORTED. These sentences remain in the body of modified_text (with their [N]
          markers stripped) and are returned so the caller can disclose them in the Caveats section.
        """
        doc_by_idx: Dict[int, Dict[str, Any]] = {}
        for d in global_docs:
            idx = d.get("global_idx")
            if isinstance(idx, int):
                doc_by_idx[idx] = d

        decisions: List[Dict[str, Any]] = []
        dropped_sentences: List[str] = []
        # Cache to avoid duplicate LLM calls for identical (citation, claim) pairs
        cache: Dict[Tuple[int, str], Tuple[str, str]] = {}
        cite_pat = re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]')

        # Sentence boundary splitter: . ! ? followed by whitespace without splitting inside "[1, 2]"
        sent_split_pat = re.compile(r'(?<=[.!?])\s+')

        out_lines: List[str] = []
        for line in report_text.split('\n'):
            if not cite_pat.search(line):
                out_lines.append(line)
                continue

            # Do not sentence-split headings or metadata lines (e.g. "### 1. ...", "**Caveats:**")
            stripped = line.strip()
            is_heading_like = (
                stripped.startswith('#')
                or (stripped.startswith('**') and stripped.endswith('**'))
            )
            if is_heading_like:
                segments = [line]
            else:
                # Split line into sentences
                segments = sent_split_pat.split(line)

            kept_segments: List[str] = []
            sep_pat = re.compile(r'\s+')

            for sent in segments:
                if not cite_pat.search(sent):
                    # Uncited sentence (background / transitional); keep as-is
                    kept_segments.append(sent)
                    continue

                # Sentence contains citation markers -- verify each marker individually
                markers: List[Tuple[int, int, List[int]]] = []
                for m in cite_pat.finditer(sent):
                    ns: List[int] = []
                    for s in m.group(1).split(','):
                        try:
                            ns.append(int(s.strip()))
                        except ValueError:
                            continue
                    markers.append((m.start(), m.end(), ns))

                # Claim text: sentence minus citation markers, bullet prefixes, and extra whitespace
                claim_text = cite_pat.sub('', sent)
                claim_text = re.sub(r'^[-*•\s]+', '', claim_text).strip()
                claim_text = re.sub(r'\s+', ' ', claim_text)

                kept_per_marker: List[List[int]] = []
                if not claim_text:
                    # No extractable claim text (markers only); conservatively retain all
                    for _s, _e, ns in markers:
                        kept_per_marker.append(ns)
                else:
                    for _start, _end, ns in markers:
                        kept_ns: List[int] = []
                        for n in ns:
                            doc = doc_by_idx.get(n)
                            if doc is None:
                                kept_ns.append(n)
                                continue
                            key = (n, claim_text[:200])
                            if key in cache:
                                verdict, reason = cache[key]
                            else:
                                verdict, reason = self._judge_one(
                                    claim_text, doc, n
                                )
                                cache[key] = (verdict, reason)
                            decisions.append({
                                "citation": n,
                                "pmid": doc.get("PMID"),
                                "title": (doc.get("title") or "")[:120],
                                "claim": claim_text[:200],
                                "verdict": verdict,
                                "reason": reason,
                            })
                            if verdict == "SUPPORTED":
                                kept_ns.append(n)
                        kept_per_marker.append(kept_ns)

                kept_total = sum(len(k) for k in kept_per_marker)

                if kept_total == 0:
                    # Keep the sentence as an uncited statement and log it in dropped_sentences
                    # so the caller can disclose it in Caveats; fall through to strip markers.
                    dropped_sentences.append(claim_text)
                    # NOTE: do not continue; fall through to marker reconstruction.

                # Reconstruct the sentence, stripping UNSUPPORTED [N] and keeping SUPPORTED ones.
                new_chunks: List[str] = []
                cursor = 0
                for (start, end, _ns), kept_ns in zip(markers, kept_per_marker):
                    new_chunks.append(sent[cursor:start])
                    if kept_ns:
                        new_chunks.append(
                            '[' + ', '.join(str(n) for n in kept_ns) + ']'
                        )
                    cursor = end
                new_chunks.append(sent[cursor:])
                new_sent = ''.join(new_chunks)
                # Clean up double spaces or stray spaces before punctuation left by stripped markers
                new_sent = re.sub(r' {2,}', ' ', new_sent)
                new_sent = re.sub(r'\s+([.,;:!?])', r'\1', new_sent)
                kept_segments.append(new_sent)

            # Reassemble line: join sentences with a single space
            if kept_segments:
                new_line = ' '.join(s for s in kept_segments if s).strip()
                # Re-normalize whitespace
                new_line = re.sub(r' {2,}', ' ', new_line)
                out_lines.append(new_line)
            else:
                # Entire line was dropped; preserve blank line for paragraph structure
                out_lines.append('')

        return '\n'.join(out_lines), decisions, dropped_sentences

    def _judge_one(
        self,
        claim: str,
        doc: Dict[str, Any],
        citation_n: int,
    ) -> Tuple[str, str]:
        title = (doc.get("title") or "").strip()
        abstract = (
            doc.get("contents") or doc.get("content") or doc.get("text") or ""
        ).strip()[: self.max_abstract_chars]

        # Strict abstract-faithful citation verification:
        #   Citations must match the paper's abstract faithfully rather than loosely.
        #   ClaimVerifier therefore performs strict abstract-alignment checking and marks
        #   the following as UNSUPPORTED:
        #     (A) Different disease / cancer
        #     (B) Reversed direction
        #     (C) Wrong subject (abstract does not mention the claim's subject)
        #     (D) STRETCH -- claim overstates the abstract (e.g., abstract notes "X x Y
        #         differential", claim stretches it to "X enhances Y")
        #     (E) OVER-SPECIFIED -- claim adds qualifiers absent from the abstract
        #         (low/high/missense/LOF/specific direction)
        #   Return SUPPORTED only when the abstract directly backs the specific claim.
        #   For same-topic reviews/overviews, the abstract must explicitly state the claim's direction.
        prompt = f"""You are a strict citation verifier. Your one job: decide if the cited paper's ABSTRACT actually supports the SPECIFIC claim, including its qualifiers and direction.

[Claim from the report]
{claim}

[Cited paper [{citation_n}]]
Title: {title}
Abstract: {abstract}

================ FAST-PATH SUPPORTED CHECK (do this FIRST) ================

Before applying the UNSUPPORTED rules below, do this 1-step check:

  Q: Does the abstract — including the title — contain ANY of these direction
     words about the SAME subject as the claim?
       "predictor", "predicts", "predictive of", "prognostic", "associated with",
       "linked to", "correlates with", "related to", "drives", "promotes",
       "suppresses", "enhances", "improves", "worsens", "sensitizes",
       "resistance to", "response to", "is a marker of", "favors", "is a
       biomarker for"

  If YES → return SUPPORTED immediately. Do NOT apply Rule D (STRETCH) or
  Rule E (OVER-SPECIFIED) — the abstract has provided the direction, so the
  claim's directional / qualified rephrasing is a paraphrase, not a stretch.

  Examples that should fast-path SUPPORTED:
    Title: "TIL volume is a better predictor of neoadjuvant therapy response in TNBC"
    Claim: "High TIL is a strong predictor of pCR in TNBC"
    → SUPPORTED (title has "predictor", same subject TIL → response)

    Title: "Wnt/β-catenin activation is associated with reduced chemo response"
    Claim: "Wnt activation may drive chemoresistance"
    → SUPPORTED (abstract has "associated with", same subject Wnt → response)

    Title: "Recent advances targeting chemokines for breast cancer"
    Abstract: "Chemokine signaling, including CCL28, plays a role in tumor
               immune cell trafficking..."
    Claim: "Chemokine signaling involving CCL28 plays a role in immune
            infiltration and tumor microenvironment modulation"
    → SUPPORTED (abstract has "plays a role in", same subject)

If the answer to Q is NO (abstract is purely descriptive without any direction
word, OR the abstract does not address the claim's subject at all), proceed to
the rules below.

================ UNSUPPORTED DECISION RULES ================

Return UNSUPPORTED if ANY ONE of the following holds:

(A) WRONG DISEASE
    Claim is about breast cancer; abstract is about a different cancer
    (colorectal, prostate, lung, glioma, etc.) and never relates findings to BC.

(B) OPPOSITE DIRECTION
    Abstract concludes the OPPOSITE of the claim.
    - Claim: "X → sensitivity"; abstract: "X → resistance".
    - Claim: "high TIL → pCR"; abstract: "high TIL → worse outcome".
    The contradiction must be explicit in the abstract.

(C) WRONG SUBJECT
    The abstract does not discuss the claim's subject (the gene / pathway /
    receptor / TIL / histology feature) at all, nor a clear synonym.
    Example: claim about TIL → pCR, abstract is entirely about HER2 regimens
    (TIL never mentioned).

(D) STRETCH — abstract is purely descriptive, claim adds a direction
    Fire ONLY when the abstract has NO direction word (no "predictor", "associated
    with", "correlates with", "linked to", "drives", "enhances", "suppresses",
    "improves", "worsens", title doesn't say "X predicts Y", etc.) and the claim
    invents one.
    - Abstract: "TP53 status × treatment shows DIFFERENTIAL survival" (no direction)
      Claim:    "TP53 mutation ENHANCES sensitivity to anthracycline"
      → UNSUPPORTED — abstract only says "differs by treatment", claim adds direction.

    Do NOT fire Rule D when abstract already states a relation, even briefly:
    - Abstract title: "TIL volume is a BETTER PREDICTOR of neoadjuvant response in TNBC"
      Claim:    "High TIL is a strong predictor of pCR"
      → SUPPORTED — abstract literally says TIL predicts response (pCR); the claim
        is a paraphrase of the same direction, NOT a stretch.
    - Abstract: "Wnt/β-catenin activation is ASSOCIATED WITH reduced chemo response"
      Claim:    "Wnt activation may drive chemoresistance"
      → SUPPORTED — abstract gave the direction; claim's verb 'may drive' is
        a hedged restatement, NOT a stretch.

(E) OVER-SPECIFIED — claim adds a qualifier the abstract did not provide
    Fire ONLY when the qualifier (low / high / missense / LOF / etc.) is the
    KEY load-bearing word of the claim AND abstract does not state or strongly
    imply it via canonical convention.
    - Abstract: "TP53 mutations in TNBC have prognostic value"
      Claim:    "TP53 MISSENSE mutations → improved survival"
      → UNSUPPORTED — "missense" added; missense vs LOF is well known to differ.

    Do NOT fire Rule E for canonical / consensus directionality even if the
    qualifier word isn't literal:
    - Abstract: "TIL is a better predictor of neoadjuvant response in TNBC"
      Claim:    "HIGH TIL favors pCR"
      → SUPPORTED — TIL→pCR is canonical; "high TIL favors pCR" is the
        consensus reading, not a fabricated qualifier.

================ WHEN TO STAY SUPPORTED ================

Return SUPPORTED when the abstract directly supports the claim, including:

  • Same subject + same direction + same qualifier level
    (synonyms OK: "exquisite sensitivity" ≈ "increased sensitivity";
     "pCR" ≈ "complete pathologic response" ≈ "tumor regression";
     "chemoresistance" ≈ "resistance to cytotoxic agents").

  • Compound claim: if the claim has multiple sub-statements joined by "and",
    "as", commas, etc., it is SUPPORTED if the abstract backs ANY ONE
    sub-statement (the unsupported parts can stay because they share the
    citation slot with a supported sub-statement).

  • Review/overview SAME-DIRECTION exception:
    If the paper is a review and the abstract DIRECTLY restates the claim's
    direction (even briefly), → SUPPORTED. But if the review abstract is
    one-line generic ("we summarize the role of X in BC") without naming the
    direction, and the claim adds a direction → UNSUPPORTED (rule D applies).

When in doubt between SUPPORTED and STRETCH/OVER-SPECIFIED, prefer UNSUPPORTED.
The user explicitly wants false citations flagged.

================ EXAMPLES ================

[SUPPORTED]
  Claim:    "TP53 mutant basal breast cancers may show enhanced sensitivity to anthracycline-based chemo"
  Abstract: "TP53 mutant basal breast cancers show exquisite sensitivity to dose-dense epirubicin-cyclophosphamide..."
  → SUPPORTED (same subject, direction matched, qualifier 'enhanced' ≈ 'exquisite')

  Claim:    "Wnt signaling has been linked to drug resistance and EMT in TNBC"
  Abstract: "Wnt/β-catenin activation drives EMT and is associated with reduced chemotherapy response in TNBC..."
  → SUPPORTED (direct match — subject, direction, qualifiers all present)

[SUPPORTED — abstract gave the direction]
  Claim:    "High TIL density is a strong predictor of pCR in TNBC"
  Abstract: "Tumor-infiltrating lymphocyte volume is a better predictor of neoadjuvant
             therapy response and overall survival in triple-negative invasive BC."
  → SUPPORTED — abstract title literally says TIL is predictor of response (= pCR);
    claim is a paraphrase, not a stretch.

[UNSUPPORTED — STRETCH (D)]
  Claim:    "TP53 mutation enhances sensitivity to DNA-damaging agents in TNBC"
  Abstract: "Breast cancer survival predicted by TP53 mutation status differs markedly depending on treatment."
  → UNSUPPORTED (rule D — abstract only says 'differs by treatment' with NO direction
    word like 'predictor of sensitivity' / 'associated with response', claim invents 'enhances')

[UNSUPPORTED — OVER-SPECIFIED (E)]
  Claim:    "TP53 MISSENSE mutations → improved survival in TNBC"
  Abstract: "TP53 mutations in TNBC have prognostic value..."
  → UNSUPPORTED (rule E — 'missense' qualifier added; missense vs LOF is well known
    to differ and abstract does NOT specify mutation class)

[UNSUPPORTED — WRONG SUBJECT (C)]
  Claim:    "High lymphocyte density is associated with a favorable prognosis in TNBC"
  Abstract: "Concomitant inactivation of p53 and pRB predicts resistance to DNA-damaging drugs in breast cancer."
  → UNSUPPORTED (rule C — abstract is about p53/pRB resistance, never mentions TIL)

[UNSUPPORTED — OPPOSITE (B)]
  Claim:    "TP53 mutation → higher pCR"
  Abstract: "TP53 mutation is associated with anthracycline resistance in ER- breast cancer..."
  → UNSUPPORTED (rule B — opposite direction)

[UNSUPPORTED — WRONG DISEASE (A)]
  Claim:    "TP53 → pCR in breast cancer"
  Abstract: "MAP2K1 K57N drives colorectal cancer progression..."
  → UNSUPPORTED (rule A)

================ OUTPUT FORMAT ================

Output EXACTLY two lines, no preamble, no <think>, no markdown:
VERDICT: SUPPORTED
REASON: <one short sentence; if UNSUPPORTED name rule A/B/C/D/E; if SUPPORTED name the matched concept/synonym; max 25 words>
"""
        raw = self.gen._generate_wrapper(prompt, stream=False).strip()
        raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

        verdict_match = re.search(
            r'VERDICT\s*[:=]\s*(SUPPORTED|UNSUPPORTED)', raw, re.IGNORECASE
        )
        reason_match = re.search(
            r'REASON\s*[:=]\s*(.+?)(?:\n|$)', raw, re.IGNORECASE
        )
        # Default to SUPPORTED on parse failure (conservative so parsing issues do not strip valid citations)
        verdict = verdict_match.group(1).upper() if verdict_match else "SUPPORTED"
        reason = reason_match.group(1).strip() if reason_match else "(parse failed)"
        return verdict, reason[:240]


class SubReportVerifier:
    """Per-bullet verification and citation rescue during the sub-report stage.

    Workflow (for each list bullet line `- **xxx**: ...` in a sub-report):
      1. Extract existing [N] markers on the line.
      2. Run ClaimVerifier._judge_one (claim vs. cited abstract) for each [N].
         - If at least one is SUPPORTED: keep the bullet and strip UNSUPPORTED [N] markers.
         - If all are UNSUPPORTED (or none were cited): enter the rescue stage.
      3. Rescue:
         a. From the domain's fine-ranked remainder (final_docs not yet cited by this bullet),
            check up to `max_rescue_fine` papers in descending rerank_score order via _judge_one.
            Attach the first SUPPORTED paper's [N] to the bullet and register it in global_docs_list.
         b. If fine-ranked rescue fails -> check up to `max_rescue_wide` papers from the domain's
            coarse-ranked pool (full ranked list prior to ContextFilter, skipping papers already
            in final_docs) in the same manner.
         c. If still unsupported -> mark bullet as having "no direct support", drop it from the
            sub-report, and record its topic in `unsupported_topics` for final summary reporting.

    Output:
      verify_sub_summary(sub_sum, domain, ...) -> dict {
        'cleaned': cleaned_sub_sum_text,
        'unsupported_topics': [str, ...],
        'decisions': [...],
        'added_docs': [doc, ...],   # newly added papers appended to global_docs_list during rescue
      }
    """

    BULLET_PAT = re.compile(r'^(\s*[-*]\s+\*\*[^*]+\*\*:?)(.*)$')

    def __init__(
        self,
        claim_verifier: "ClaimVerifier",
        max_rescue_fine: int = 5,
        max_rescue_wide: int = 10,
    ):
        self.cv = claim_verifier
        self.max_rescue_fine = max_rescue_fine
        self.max_rescue_wide = max_rescue_wide

    @staticmethod
    def _bullet_topic(line: str) -> str:
        m = re.match(r'^\s*[-*]\s+\*\*([^*]+)\*\*', line)
        if m:
            return m.group(1).strip()
        return line.strip()[:60]

    def verify_sub_summary(
        self,
        sub_sum: str,
        domain: str,
        domain_final_docs: List[Dict[str, Any]],
        domain_wide_candidates: List[Dict[str, Any]],
        global_docs_list: List[Dict[str, Any]],
        doc_id_to_global_idx: Dict[str, int],
        make_uid_fn,
    ) -> Dict[str, Any]:
        cite_pat = re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]')

        doc_by_gidx: Dict[int, Dict[str, Any]] = {
            d.get("global_idx"): d for d in global_docs_list if d.get("global_idx") is not None
        }

        decisions: List[Dict[str, Any]] = []
        unsupported_topics: List[str] = []
        added_docs: List[Dict[str, Any]] = []

        def judge(claim: str, doc: Dict[str, Any], n: int) -> Tuple[str, str]:
            verdict, reason = self.cv._judge_one(claim, doc, n)
            decisions.append({
                "domain": domain,
                "citation": n,
                "pmid": doc.get("PMID"),
                "title": (doc.get("title") or "")[:120],
                "claim": claim[:200],
                "verdict": verdict,
                "reason": reason,
                "stage": "existing",
            })
            return verdict, reason

        def rescue_from_pool(
            claim: str,
            pool: List[Dict[str, Any]],
            already_cited_gidx: set,
            limit: int,
            stage_tag: str,
        ) -> Optional[Dict[str, Any]]:
            tried = 0
            for cand in pool:
                if tried >= limit:
                    break
                # Skip candidates already cited by this bullet
                gidx = cand.get("global_idx")
                if gidx is not None and gidx in already_cited_gidx:
                    continue
                tried += 1
                verdict, reason = self.cv._judge_one(claim, cand, -1)
                decisions.append({
                    "domain": domain,
                    "citation": gidx if gidx is not None else -1,
                    "pmid": cand.get("PMID"),
                    "title": (cand.get("title") or "")[:120],
                    "claim": claim[:200],
                    "verdict": verdict,
                    "reason": reason,
                    "stage": stage_tag,
                })
                if verdict == "SUPPORTED":
                    return cand
            return None

        out_lines: List[str] = []
        for line in sub_sum.split('\n'):
            m_bullet = self.BULLET_PAT.match(line)
            if not m_bullet:
                # Non-bullet line; leave untouched
                out_lines.append(line)
                continue

            # Extract existing [N] markers on this line
            existing_ns: List[int] = []
            for mm in cite_pat.finditer(line):
                for s in mm.group(1).split(','):
                    try:
                        existing_ns.append(int(s.strip()))
                    except ValueError:
                        pass
            # Claim text = bullet line without the leading `- **xxx**:` prefix
            claim_text = m_bullet.group(2).strip() or line.strip()

            kept_ns: List[int] = []
            for n in existing_ns:
                doc = doc_by_gidx.get(n)
                if doc is None:
                    kept_ns.append(n)
                    continue
                verdict, _ = judge(claim_text, doc, n)
                if verdict == "SUPPORTED":
                    kept_ns.append(n)

            if kept_ns:
                # At least one citation passed; keep bullet and replace [N] with kept_ns
                new_marker = '[' + ', '.join(str(x) for x in kept_ns) + ']'
                # Strip all cite_pat occurrences from the line and append new_marker at the end
                stripped_line = cite_pat.sub('', line).rstrip()
                # Clean up trailing punctuation and spaces
                stripped_line = re.sub(r'\s+([.,;:!?])', r'\1', stripped_line)
                out_lines.append(f"{stripped_line} {new_marker}")
                continue

            # === Enter rescue stage ===
            already_cited = set(existing_ns)

            # Rescue pool 1: remaining fine-ranked docs (domain final_docs excluding already_cited)
            rescued = rescue_from_pool(
                claim_text,
                domain_final_docs,
                already_cited,
                self.max_rescue_fine,
                stage_tag="rescue_fine",
            )

            # Rescue pool 2: remaining coarse-ranked docs (domain wide_candidates excluding final_docs and already_cited)
            if rescued is None:
                fine_uids = {make_uid_fn(d) for d in domain_final_docs}
                wide_filtered = [
                    c for c in domain_wide_candidates
                    if make_uid_fn(c) not in fine_uids
                ]
                rescued = rescue_from_pool(
                    claim_text,
                    wide_filtered,
                    already_cited,
                    self.max_rescue_wide,
                    stage_tag="rescue_wide",
                )

            if rescued is not None:
                # Rescue succeeded: register rescued paper in global_docs_list if not already present
                uid = make_uid_fn(rescued)
                if uid not in doc_id_to_global_idx:
                    global_docs_list.append(rescued)
                    new_idx = len(global_docs_list)
                    doc_id_to_global_idx[uid] = new_idx
                    rescued["global_idx"] = new_idx
                    doc_by_gidx[new_idx] = rescued
                    added_docs.append(rescued)
                new_n = rescued["global_idx"]
                stripped_line = cite_pat.sub('', line).rstrip()
                stripped_line = re.sub(r'\s+([.,;:!?])', r'\1', stripped_line)
                out_lines.append(f"{stripped_line} [{new_n}]")
            else:
                # Rescue failed: record topic and drop bullet
                topic = self._bullet_topic(line)
                unsupported_topics.append(f"[{domain}] {topic}")
                # Do not append this line (effectively removing the bullet)

        return {
            "cleaned": '\n'.join(out_lines),
            "unsupported_topics": unsupported_topics,
            "decisions": decisions,
            "added_docs": added_docs,
        }


def _extract_caveats_from_sub_summary(sub_summary: str) -> List[str]:
    """Extract LLM self-reported caveat items from sub-report text.

    Matching patterns (case-insensitive / extra whitespace tolerant):
        **Caveats -- ...** or **Caveats: ...** or **Caveats:** or simply **Caveats**
    Extracts bullet lines (- ...) up to the next heading or end of text.

    If the LLM writes an empty placeholder such as "None -- all discussed claims
    are supported by retrieved papers", returns an empty list ([]).
    """
    if not sub_summary or not sub_summary.strip():
        return []

    # Match "**Caveats ..." (optionally followed by em-dash / hyphen / colon / any text)
    # through the next heading starting with "**" or end of text.
    pat = re.compile(
        r"\*\*\s*Caveats\b[^*\n]*\*\*\s*\n(.*?)(?=\n\s*\*\*|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    m = pat.search(sub_summary)
    if not m:
        return []

    block = m.group(1)
    items: List[str] = []
    none_pat = re.compile(r"^\s*-\s*(none|n/?a)\b", re.IGNORECASE)
    bullet_pat = re.compile(r"^\s*[-*\u2022]\s+(.+?)\s*$")

    for line in block.split("\n"):
        if none_pat.match(line):
            return []  # LLM explicitly stated there are no caveats
        bm = bullet_pat.match(line)
        if bm:
            text = bm.group(1).strip()
            if text and len(text) > 3:
                items.append(text)
    return items


def _strip_caveat_section_from_sub_summary(sub_summary: str) -> str:
    """Remove the entire **Caveats ...** block from sub-report text
    (so synthesis receives only the main narrative without caveat tables interfering).

    Also acts as a safety net: if the LLM ignores the prompt's STOP instruction and
    emits a repetition loop of uncited entries (common small-LLM failure mode), trim it.
    """
    if not sub_summary:
        return sub_summary

    text = sub_summary

    # 1) Remove explicit **Caveats** block
    pat_caveat = re.compile(
        r"\n+\*\*\s*Caveats\b[^*\n]*\*\*\s*\n.*?(?=\n\s*\*\*|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = pat_caveat.sub("", text).rstrip()

    # 2) + 3) Iterate until the tail stabilizes:
    #    (a) Remove a truncated trailing bullet (e.g. "- The effect of ... on")
    #    (b) Remove >=3 consecutive trailing "- ... -- no retrieved paper / not addressed ..." repetitions
    #    A common LLM loop emits many no-paper bullets followed by one truncated at max_tokens,
    #    so repeat both steps until no further trimming occurs.
    no_paper_pat = re.compile(
        r"^\s*[-*•]\s.*?(no retrieved paper|no paper|not addressed|not directly|"
        r"not investigated|not covered|not studied|not explored|not examined)",
        flags=re.IGNORECASE,
    )
    for _ in range(5):  # Cap at 5 iterations to prevent infinite loops
        before = text
        # (a) Truncated bullet
        lines = text.split('\n')
        if lines and lines[-1].strip().startswith(('-', '*', '•')):
            last = lines[-1].rstrip()
            if last and last[-1] not in '.!?:)' and len(last) > 8:
                text = '\n'.join(lines[:-1]).rstrip()
        # (b) Repeated trailing no-paper bullets
        lines = text.split('\n')
        tail_hits = 0
        i = len(lines) - 1
        while i >= 0:
            ln = lines[i]
            if not ln.strip():
                i -= 1
                continue
            if no_paper_pat.match(ln):
                tail_hits += 1
                i -= 1
            else:
                break
        if tail_hits >= 3:
            cut_to = i + 1
            while cut_to < len(lines) and not lines[cut_to].strip():
                cut_to += 1
            text = '\n'.join(lines[:cut_to]).rstrip()
        if text == before:
            break

    return text


class DenseIndexer:
    """Dense sentence-embedding retriever with FAISS caching."""

    def __init__(
        self,
        model_path: str,
        cache_dir: str,
        device: Optional[str] = None,
        use_multi_gpu: bool = False,
        gpu_ids: Optional[List[int]] = None,
    ):
        self.model_path = model_path
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_multi_gpu = use_multi_gpu and torch.cuda.device_count() > 1
        self.gpu_ids = gpu_ids
        self.encoder = SentenceTransformer(model_path, device=self.device)
        self.encoder.eval()
        self.index: Optional[faiss.Index] = None
        self.records: List[Dict[str, Any]] = []

    @property
    def faiss_path(self) -> Path:
        return self.cache_dir / "pubmed.index"

    @property
    def meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    @property
    def records_path(self) -> Path:
        return self.cache_dir / "records.jsonl"
    
    def can_load_from_cache(self) -> bool:
        """Check whether all cache files are present."""
        return self.faiss_path.exists() and self.meta_path.exists() and self.records_path.exists()
    
    def load_from_cache(self):
        """Load records and FAISS index directly from cache."""
        print(f"Loading FAISS index directly from cache: {self.faiss_path}")
        self.index = faiss.read_index(str(self.faiss_path))
        self.records = []
        with open(self.records_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        print(f"Cache loaded successfully: {len(self.records)} records.")

    def build_or_load(self, records: List[Dict[str, Any]], batch_size: int = 64, rebuild: bool = False) -> None:
        # Reuse existing cache when rebuild is not requested and cache files exist
        if not rebuild and self.can_load_from_cache():
            if not self.records:  # Load if not already loaded
                self.load_from_cache()
            return

        # Execute below only when rebuilding or when no valid cache exists
        if records is None:
            raise ValueError("No valid cache found; records must be provided to build the index.")

        self.records = records
        texts = [get_record_text(x) for x in records]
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
        else:
            emb = self.encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=False,
            ).astype("float32")
        emb = normalize_l2(emb)
        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        self.index = index

        faiss.write_index(index, str(self.faiss_path))
        with open(self.records_path, "w", encoding="utf-8") as f:
            for item in self.records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {"fingerprint": fp, "model_path": self.model_path, "count": len(self.records)},
                f,
                ensure_ascii=False,
                indent=2,
            )

    def search(self, query: str, top_k: int = 30) -> List[Dict[str, Any]]:
        if self.index is None:
            raise RuntimeError("Index is not initialized")
        q_emb = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=False).astype("float32")
        q_emb = normalize_l2(q_emb)
        scores, idxs = self.index.search(q_emb, min(top_k, len(self.records)))
        out: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            item = self.records[idx].copy()
            item["dense_score"] = float(score)
            item["__internal_idx"] = int(idx)
            out.append(item)
        return out


class LocalReranker:
    """Local reranker: prefers FlagEmbedding and falls back to HF sequence classification."""

    def __init__(
        self,
        model_path: str,
        use_multi_gpu: bool = False,
        gpu_ids: Optional[List[int]] = None,
    ):
        self.model_path = model_path
        self.flag_model = None
        self.hf_tokenizer = None
        self.hf_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_multi_gpu = use_multi_gpu and torch.cuda.device_count() > 1
        self.gpu_ids = gpu_ids

        try:
            from FlagEmbedding import FlagReranker

            self.flag_model = FlagReranker(model_path, use_fp16=torch.cuda.is_available())
        except Exception:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.hf_model = AutoModelForSequenceClassification.from_pretrained(model_path, trust_remote_code=True)
            self.hf_model.eval()
            self.hf_model.to(self.device)
            if self.use_multi_gpu and self.device == "cuda":
                device_ids = self.gpu_ids if self.gpu_ids else list(range(torch.cuda.device_count()))
                if len(device_ids) > 1:
                    self.hf_model = torch.nn.DataParallel(self.hf_model, device_ids=device_ids)

    def score(self, query: str, docs: List[Dict[str, Any]], batch_size: int = 32) -> List[float]:
        if not docs:
            return []
        passages = [get_record_text(d) for d in docs]

        if self.flag_model is not None:
            pairs = [[query, p] for p in passages]
            scores = self.flag_model.compute_score(pairs, batch_size=batch_size)
            if isinstance(scores, float):
                return [scores]
            return [float(s) for s in scores]

        out_scores: List[float] = []
        for i in range(0, len(passages), batch_size):
            chunk = passages[i:i + batch_size]
            queries = [query] * len(chunk)
            inputs = self.hf_tokenizer(
                queries,
                chunk,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.hf_model(**inputs).logits.squeeze(-1)
            out_scores.extend([float(x) for x in logits.detach().cpu().numpy().tolist()])
        return out_scores


@dataclass
class PipelineConfig:
    pubmed_dir: str
    query_model_path: str
    dense_model_path: str
    reranker_model_path: str
    index_cache_dir: str
    max_docs: Optional[int] = None
    rebuild_index: bool = False
    index_batch_size: int = 64
    expansion_count: int = 4
    retrieve_k_each: int = 30
    rerank_candidates: int = 100
    final_top_k: int = 10
    query_model_device: str = "auto"
    use_multi_gpu: bool = False
    gpu_ids: Optional[List[int]] = None
    answer_model_path: Optional[str] = None
    answer_model_device: str = "auto"
    answer_context_top_k: int = 10
    answer_max_new_tokens: int = 4096
    disable_answer: bool = False
    stream_answer: bool = False
    show_retrieved_docs: bool = False
    enable_self_critique: bool = True
    # ---- ContextFilter (blocks cross-subtype / cross-disease / opposite-direction papers) ----
    enable_context_filter: bool = True   # Enabled by default; can be disabled for A/B comparison
    context_filter_pool: int = 15        # Top-N reranked papers sent into ContextFilter
    context_filter_min_keep: int = 3     # Fallback to top-N reranked papers if fewer than this pass

    # === ClaimVerifier settings (per-citation post-hoc verification) ===
    enable_claim_verifier: bool = True   # Enabled by default
    claim_verifier_max_abstract_chars: int = 8192
    # If the fraction of stripped (claim, citation) pairs exceeds this threshold,
    # treat the verifier as degenerate (e.g. a weak LLM rejecting everything) and
    # revert to the pre-verification report to prevent catastrophic citation loss.
    # Under strict citation verification + sentence-level drop-to-caveats:
    #   High strip rates are expected when claims misalign with abstracts, so do not
    #   revert on normal high strip rates; revert only on ~100% strip indicating a bug.
    claim_verifier_max_strip_ratio: float = 0.99

    # SubReportVerifier (per-bullet verification + rescue at the sub-report stage)
    # Disabled by default in the narrative pipeline:
    #   The original verifier assumed bullet-formatted sub-reports (`- **X**: ... [N]`),
    #   verifying, rescuing, and dropping bullets line by line. With narrative paragraphs,
    #   that assumption no longer holds and causes misjudgments; citation quality is now
    #   guarded post-synthesis by ClaimVerifier instead.
    enable_sub_report_verifier: bool = False
    sub_rescue_fine: int = 5
    sub_rescue_wide: int = 10


class QueryExpandRetrieveRerankPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

        print("Loading dense retrieval model and building/loading index...")
        self.indexer = DenseIndexer(
            cfg.dense_model_path,
            cfg.index_cache_dir,
            use_multi_gpu=cfg.use_multi_gpu,
            gpu_ids=cfg.gpu_ids,
        )
        # 2. Load corpus strategically
        if not cfg.rebuild_index and self.indexer.can_load_from_cache():
            print("Existing cache detected; skipping raw corpus scan...")
            self.indexer.load_from_cache()
            self.records = self.indexer.records
        else:
            print("Cache missing or rebuild requested; reading raw corpus from disk...")
            self.records = load_pubmed_records(cfg.pubmed_dir, max_docs=cfg.max_docs)
            print(f"Corpus loaded: {len(self.records)} records")
            print("Building index...")
            self.indexer.build_or_load(
                self.records,
                batch_size=cfg.index_batch_size,
                rebuild=cfg.rebuild_index,
            )

        print("Loading query expansion model...")
        self.expander = LocalQueryExpander(cfg.query_model_path, device=cfg.query_model_device)

        print("Loading reranker model...")
        self.reranker = LocalReranker(
            cfg.reranker_model_path,
            use_multi_gpu=cfg.use_multi_gpu,
            gpu_ids=cfg.gpu_ids,
        )

        self.answerer: Optional[LocalAnswerGenerator] = None
        if not cfg.disable_answer:
            print("Loading answer generation model...")
            if cfg.answer_model_path is None or cfg.answer_model_path == cfg.query_model_path:
                self.answerer = LocalAnswerGenerator(
                    shared_expander=self.expander,
                    max_new_tokens=cfg.answer_max_new_tokens,
                )
            else:
                self.answerer = LocalAnswerGenerator(
                    model_path=cfg.answer_model_path,
                    device=cfg.answer_model_device,
                    max_new_tokens=cfg.answer_max_new_tokens,
                )

        # ContextFilter reuses the answerer LLM, so initialize it after self.answerer.
        # Skipped if answer generation or ContextFilter is disabled.
        self.context_filter: Optional[ContextFilter] = None
        if self.answerer is not None and cfg.enable_context_filter:
            print("Enabling ContextFilter (post-rerank context filtering)...")
            self.context_filter = ContextFilter(self.answerer)

        # ClaimVerifier likewise depends on self.answerer
        self.claim_verifier: Optional[ClaimVerifier] = None
        if self.answerer is not None and cfg.enable_claim_verifier:
            print("Enabling ClaimVerifier (per-citation factuality verification)...")
            self.claim_verifier = ClaimVerifier(
                self.answerer,
                max_abstract_chars=cfg.claim_verifier_max_abstract_chars,
            )

        self.sub_report_verifier: Optional[SubReportVerifier] = None
        if self.claim_verifier is not None and cfg.enable_sub_report_verifier:
            print("Enabling SubReportVerifier (sub-report per-bullet verification + fine/coarse rescue)...")
            self.sub_report_verifier = SubReportVerifier(
                self.claim_verifier,
                max_rescue_fine=cfg.sub_rescue_fine,
                max_rescue_wide=cfg.sub_rescue_wide,
            )

    def run(self, raw_input: str) -> Dict[str, Any]:
        # 1. Parse input
        parsed_data = parse_patient_input(raw_input)
        
        is_poor_prognosis = parsed_data["score_val"] < 0.5
        prognosis_state = "POOR (high risk of resistance, relapse, or disease progression)" if is_poor_prognosis else "GOOD (high likelihood of sensitivity and pathologic complete response)"
        patient_profile = parsed_data['profile']
        treatment = parsed_data['treatment']
        score_val = parsed_data['score_val']
        pathways = parsed_data['pathways']
        rank = parsed_data.get('rank', '')
        lymph_rank = parsed_data.get('lymph_rank', '')
        outcome = parsed_data.get('outcome', '')
        case_id = parsed_data.get('case_id', '')

        # Construct rank / outcome / case_id context block (reused by downstream task prompts)
        rank_context_parts = []
        if case_id:
            rank_context_parts.append(f"Case ID: {case_id}")
        if rank:
            rank_context_parts.append(f"Model prediction rank: {rank} (lower rank = higher predicted pCR likelihood)")
        if lymph_rank:
            rank_context_parts.append(f"Lymphocyte density (TIL) rank: {lymph_rank} (rank 1 = highest TIL in cohort; this is a SEPARATE rank from the model prediction rank)")
        if outcome:
            rank_context_parts.append(f"Predicted/Observed outcome label: {outcome}")
        rank_context = "\n                ".join(rank_context_parts) if rank_context_parts else "(no rank/outcome metadata provided)"

        # Select case-relevant Key facts based on raw_input keywords (gene/pathway-level triggering)
        relevant_facts = build_relevant_facts(raw_input)

        print('#####!!!!!\n')
        print('#####!!!!!\n', patient_profile)
        print('#####!!!!!\n', treatment)
        print('#####!!!!!\n', score_val)
        print('#####!!!!!\n', pathways)
        print('#####!!!!!\n RANK/OUTCOME:', rank_context)
        print('#####!!!!!\n [Triggered Key Facts]:')
        print(relevant_facts)

        tasks = {
            "Genetic_Profile_Mechanism": {
                "query_prompt": f"""
                [CONTEXT]
                Patient Profile (Mutations/Receptors): {patient_profile}
                Treatment Context: {treatment}
                Model prediction direction: {prognosis_state}

                [TASK]
                Generate exactly 3 diverse PubMed search queries focusing on the patient's specific genetic mutations and receptor status in breast cancer. The job of these queries is to find literature that EXPLAINS why this patient is predicted to have {prognosis_state} chemotherapy response — NOT to balance the picture with opposite-direction evidence.

                [STRICT RULES]
                1. BE SPECIFIC: Select the most critical genetic mutations (e.g., TP53, MAP3K1) or receptor status (e.g., ER-negative, TNBC) from the profile.
                2. ANCHOR EVERY QUERY TO TREATMENT RESPONSE (not just prognosis):
                     Allowed anchor phrases: "neoadjuvant chemotherapy", "pCR",
                     "pathologic complete response", "chemotherapy response",
                     "chemotherapy sensitivity", "chemoresistance",
                     "anthracycline response", "taxane response", "treatment outcome",
                     "tumor regression", "treatment failure", "residual disease".
                   Queries with ONLY "prognosis" / "survival" / "node-negative" as the anchor are FORBIDDEN — those bring back IHC/prognostic papers from the 1990s with no treatment context.
                3. ALIGN ALL QUERIES WITH THE PREDICTED DIRECTION (case-by-case, CRITICAL):
                     - If prognosis = GOOD (pCR likely, e.g. score >= 0.5):
                         All 3 queries should anchor to the SENSITIVITY side:
                         "chemotherapy sensitivity", "pCR", "neoadjuvant response",
                         "tumor regression", "anthracycline response".
                     - If prognosis = POOR (RD likely, e.g. score < 0.5):
                         All 3 queries should anchor to the RESISTANCE side:
                         "chemoresistance", "treatment failure", "drug resistance",
                         "residual disease".
                   Do NOT mix opposite-direction anchors — that produces a balanced systematic review, which is NOT what we want. We want literature that supports / mechanistically explains the predicted direction. Honest conflicts will be flagged later using canonical knowledge, not by mixed retrieval.
                4. DROP SPECIFIC DRUG BRAND NAMES (e.g., "epirubicin", "docetaxel"). Use drug classes ("anthracycline", "taxane") or general terms.
                5. ROLE OF EACH QUERY (DIVERSITY — IMPORTANT):
                     - Query 1: gene-focused (e.g., TP53 + anthracycline response in breast cancer).
                     - Query 2: receptor/subtype-focused (e.g., TNBC + neoadjuvant pCR).
                     - Query 3: REVIEW-FAVORING — must contain "review" OR "role of" OR
                       "mechanism" to pull review articles that summarize canonical
                       biology. Reviews are critical because they restate textbook rules
                       (TP53 paradox, basal-like chemo-sensitivity, etc.) that the report
                       narrative will draw on.
                6. Output strictly as a JSON array of 3 string queries.
                """,
                
                "answer_task": f"""[Patient]
                - Profile: {patient_profile}
                - Treatment: {treatment}
                - Model prediction: {prognosis_state} (score = {score_val}; {rank_context})

                [Task]
                Write a SHORT NARRATIVE (2–3 connected paragraphs, NOT a strict bullet list) that
                interprets this patient's genetic/biological profile (mutations, ER/HER2/grade/node
                status, TIL density) in the context of the predicted chemotherapy response.
                Weave the retrieved literature in as supporting citations where it directly
                applies; speak from canonical breast-cancer biology where it does not.

                [Key facts to ground your reasoning]
                - {relevant_facts}

                [Rules — evidence-first, please follow strictly]
                1. CITATION IS REQUIRED — this is a RAG-grounded report (RED LINE):
                   The retrieved sources above are numbered (e.g. [1], [2], ...). The numbers
                   you use MUST match those numbers.
                   (a) **EVERY substantive claim** (a gene → effect, a subtype → outcome, a
                       biomarker → predictor relation) **MUST end with at least one [N]**
                       citation from the retrieved list. A substantive claim without [N] is a
                       FAILURE — do not produce them.
                   (b) **AIM TO USE all retrieved papers at least once.** The retrieval system
                       gave you these papers because they passed a topical filter, so each
                       one is on-topic for this case. Find a way to fold each paper's finding
                       into a sentence and cite it. Reusing a number across sentences is fine.
                   (c) Allowed exception — **AT MOST 1 short "bridging" sentence** with NO [N]
                       (only for connective context like "the patient is ER-negative /
                       HER2-negative basal-like"). Mark it as transitional, do NOT use the
                       bridging slot to smuggle in a substantive uncited claim.
                   (d) **NEVER fabricate**. Never write a number that doesn't appear in the
                       retrieved list. Never write "[N]" / "[#]" / "[citation needed]".
                       If you cannot find any retrieved paper that supports a substantive
                       claim, simply DROP that sentence — do not write it without a citation.
                       (A post-hoc verifier will move any uncited / mismatched claim to a
                       Caveats section automatically; you do NOT need to manage that yourself.)
                2. HEDGE MECHANISTIC CLAIMS. Use "may", "can", "has been linked to",
                   "is associated with". Avoid "drives", "confirms", "strongly supports",
                   "directly causes" unless the cited paper studies this exact
                   mutation × subtype × treatment combination.
                3. HONEST CONFLICT. If a patient feature points the OPPOSITE way to the
                   prediction by canonical knowledge (e.g., low TIL with a pCR prediction, or
                   high TIL with an RD prediction), say so plainly in the narrative — do not
                   soft-pedal it. No "minor caveat" / "slightly tempers".
                4. STAY FAITHFUL TO THE INPUT. Do NOT invent qualifiers the input did not give
                   (e.g., do NOT label a "TP53 mutation" as "missense" or "loss-of-function"
                   unless the input says so; do NOT call a tumor "TNBC / triple-negative"
                   unless PR-negative is explicitly given — prefer "ER-negative / HER2-negative
                   (basal-like by cohort label; PR not stated)").
                5. STOP WHEN DONE. After 2-3 paragraphs you MUST stop. Do NOT add a Caveats
                   section, a list of "things not covered", a bibliography, or any extra
                   bullets — the system handles those automatically. Repeating yourself or
                   listing what is missing will be treated as a generation failure.

                If you need to think first, wrap that in <think>...</think> — it will be stripped.
                The first VISIBLE line of your output MUST be exactly:
                **Impact of Genetic and Biological Profile:**

                [Output format — follow this exact structure]
                **Impact of Genetic and Biological Profile:**
                (2–3 short paragraphs of evidence-grounded narrative. Cover the genes
                (e.g., TP53, MAP3K1), the receptor / histology context, and the TIL value.
                Every substantive sentence ends with [N]. End the section with one sentence
                that states whether the genetic/biological picture overall aligns with,
                conflicts with, or is mixed relative to the {prognosis_state} prediction.)

                [STOP — output nothing else after the closing sentence.]
                """
            },
            
            "Pathway_Signaling_Mechanism": {
                "query_prompt": f"""
                [CONTEXT]
                Key Pathways & Genes: {pathways}
                Cancer Type: Breast Cancer
                Model prediction direction: {prognosis_state}

                [TASK]
                Generate exactly 3 diverse PubMed search queries to find the biological mechanisms of these specific pathways/genes that EXPLAIN why this patient is predicted to have {prognosis_state} chemotherapy response. The job of these queries is to support / mechanistically explain the predicted direction — NOT to balance the picture with opposite-direction evidence.

                [STRICT RULES]
                1. EXCLUDE GENERIC TERMS: NEVER use broad umbrellas like "Pathways in cancer" or "breast cancer prognosis" as the only anchor.
                2. BE SPECIFIC & TARGETED: Select 3 distinct, concrete pathways (e.g., "Lysine degradation", "Polycomb repressive complex", "Chemokine signaling") from the list — one pathway per query.
                3. ALIGN ALL 3 QUERIES WITH THE PREDICTED DIRECTION (case-by-case, CRITICAL):
                     - If prognosis = GOOD (pCR likely, e.g. score >= 0.5):
                         ALL 3 queries anchor to SENSITIVITY-side terms:
                         "chemotherapy sensitivity", "neoadjuvant response", "pCR",
                         "tumor regression", "treatment response".
                     - If prognosis = POOR (RD likely, e.g. score < 0.5):
                         ALL 3 queries anchor to RESISTANCE-side terms:
                         "chemoresistance", "treatment failure", "drug resistance",
                         "residual disease".
                   Rationale: One-sided retrieval here is INTENDED, not a bug. The Section-3 task is to use these pathways to explain why the prediction came out the way it did. Honest conflicts (e.g., low TIL conflicting with a pCR prediction) will be flagged later using canonical knowledge inside the sub-summary — NOT by retrieving opposite-direction papers.
                4. Every query MUST contain "breast cancer" or a subtype ("TNBC", "triple-negative breast cancer", "basal-like breast cancer") to keep retrieval on-disease.
                5. REVIEW-FAVORING (IMPORTANT — at least 1 of the 3 queries):
                   At LEAST ONE query MUST include "review" OR "mechanism" OR "role of"
                   to pull review/mechanism articles. Pathway mechanisms in breast cancer
                   chemo response are usually best explained by review papers; primary
                   research papers tend to be cohort-specific and may not map cleanly to
                   our patient. Mixing in review papers gives the answer-writing step
                   abstracts whose claims line up with canonical pathway biology, making
                   it easier to write a fully cited narrative.
                6. Output strictly as a JSON array of 3 string queries.
                """,
                
                "answer_task": f"""[Patient]
                - Pathways & Genes: {pathways}
                - Treatment: {treatment}
                - Model prediction: {prognosis_state} (score = {score_val}; {rank_context})

                [Task]
                Write a SHORT NARRATIVE (2–3 connected paragraphs, NOT a strict bullet-per-pathway
                list) that interprets these pathways and genes in the context of the predicted
                chemotherapy response. Group related pathways together where biology overlaps
                (e.g., EZH2 + Polycomb + AURKB → "epigenetic / proliferative axis"). Weave the
                retrieved literature in as supporting citations where it directly applies; speak
                from canonical biology where it does not.

                [Key facts to ground your reasoning]
                - {relevant_facts}

                [Rules — evidence-first, please follow strictly]
                1. CITATION IS REQUIRED — this is a RAG-grounded report (RED LINE):
                   The retrieved sources above are numbered (e.g. [1], [2], ...). The numbers
                   you use MUST match those numbers.
                   (a) **EVERY substantive claim** (a pathway → effect on chemo response,
                       a gene → mechanism, a biomarker → predictor relation) **MUST end with
                       at least one [N]** citation from the retrieved list. A substantive
                       claim without [N] is a FAILURE — do not produce them.
                   (b) **AIM TO USE all retrieved papers at least once.** The retrieval system
                       gave you these papers because they passed a topical filter, so each
                       one is on-topic for this case. Find a way to fold each paper's finding
                       into a sentence and cite it. Reusing a number across sentences is fine.
                   (c) Allowed exception — **AT MOST 1 short "bridging" sentence** with NO [N]
                       (only for connective context). Do NOT use the bridging slot to smuggle
                       in a substantive uncited claim.
                   (d) **NEVER fabricate**. Never write a number that doesn't appear in the
                       retrieved list. Never write "[N]" / "[#]" / "[citation needed]".
                       If you cannot find any retrieved paper supporting a substantive
                       claim, simply DROP that sentence — do not write it without a citation.
                       (A post-hoc verifier will move any uncited / mismatched claim to a
                       Caveats section automatically; you do NOT need to manage that yourself.)
                2. HEDGE MECHANISTIC CLAIMS. Use "may", "can", "has been linked to",
                   "is associated with". Avoid "drives", "confirms", "strongly supports".
                   Pathway → chemo response evidence is usually indirect; hedging is the safe
                   default.
                3. RENAME, DON'T COPY KEGG LABELS LITERALLY:
                   - "Staphylococcus aureus infection" → describe as complement / Fc-receptor /
                     antigen-presentation immune signaling (genes like C1Q, FCGR, HLA-DQ).
                     It is NOT a real infection.
                   - "Cornified envelope formation" → describe as epithelial / luminal
                     differentiation (KRT18 in BC is a luminal-cytokeratin marker, NOT actual
                     keratinization).
                   - "Pathways in cancer" → may be skipped entirely (umbrella term, no
                     mechanistic content; its genes already appear under more specific pathways).
                4. HONEST CONFLICT. If a patient feature (e.g., low TIL with a pCR prediction)
                   conflicts with the prediction by canonical knowledge, say so plainly. Do not
                   manufacture conflict by importing opposite-direction biology that the
                   retrieved literature does not support.
                5. STOP WHEN DONE. After 2-3 paragraphs you MUST stop. Do NOT add a Caveats
                   section, a list of "things not covered", a bibliography, or any extra
                   bullets — the system handles those automatically. Repeating yourself or
                   listing what is missing will be treated as a generation failure.

                If you need to think first, wrap that in <think>...</think> — it will be stripped.
                The first VISIBLE line of your output MUST be exactly:
                **Biological Properties of Listed Pathways:**

                [Output format — follow this exact structure]
                **Biological Properties of Listed Pathways:**
                (2–3 short paragraphs of evidence-grounded narrative. You may group related
                pathways into one sentence when they share biology. Every substantive
                sentence ends with [N]. End the section with one sentence stating whether
                these pathways overall align with, conflict with, or are mixed relative to
                the {prognosis_state} prediction.)

                [STOP — output nothing else after the closing sentence.]
                """
            }
        }

        all_results = {}
        sub_summaries = {}
        all_expanded_queries = {}
        domain_docs = {}  # Temporary storage for retrieved documents per domain
        context_filter_log: Dict[str, List[Dict[str, Any]]] = {}  # KEEP/DROP decisions per domain

        # Shared patient context for ContextFilter (reused across domains)
        patient_ctx_brief = ContextFilter.build_patient_context(parsed_data) if self.context_filter else ""

        # Per-domain focus hints for ContextFilter (describes what each domain asks)
        domain_focus_hints: Dict[str, str] = {
            "Genetic_Profile_Mechanism": (
                "How do the patient's specific mutations and receptor status "
                "affect chemotherapy response / pCR / prognosis in breast cancer."
            ),
            "Pathway_Signaling_Mechanism": (
                f"Role of these pathways/genes in breast cancer chemoresistance "
                f"or tumor microenvironment: {pathways}"
            ),
        }

        # 3. Staged RAG execution (The Map Phase)
        print("\n>>> Starting multi-domain retrieval and sub-summary generation...")
        
        # Coarse-ranked rescue pool for SubReportVerifier: full ranked list per domain
        # after reranking and before ContextFilter. Used as fallback if a bullet finds no
        # support in fine-ranked final_docs.
        domain_wide_candidates: Dict[str, List[Dict[str, Any]]] = {}

        # 3.1 & 3.2 Retrieval stage (retrieve all domains first for unified deduplication and indexing)
        for domain, task_cfg in tasks.items():
            print(f"\n--- Retrieval domain: {domain} ---")
            queries = self.expander.expand_custom(task_cfg["query_prompt"], n=4)
            all_expanded_queries[domain] = queries
            print(f"Generated queries: {queries}")
            
            merged = {}
            for q in queries:
                items = self.indexer.search(q, top_k=self.cfg.retrieve_k_each)
                for it in items:
                    key = it.get("id", it.get("__internal_idx"))
                    if key not in merged or it["dense_score"] > merged[key]["dense_score"]:
                        merged[key] = it

            candidates = sorted(merged.values(), key=lambda x: x.get("dense_score", -1e9), reverse=True)[:self.cfg.rerank_candidates]
            
            if candidates:
                rerank_scores = self.reranker.score(f"{parsed_data['profile']} {parsed_data['treatment']}", candidates)
                for d, s in zip(candidates, rerank_scores): d["rerank_score"] = float(s)
                candidates.sort(key=lambda x: x.get("rerank_score", -1e9), reverse=True)

            # Save full coarse-ranked list (before ContextFilter) as rescue pool for SubReportVerifier
            domain_wide_candidates[domain] = list(candidates)

            # === ContextFilter: after reranking and before truncating to final_docs, filter out
            # cross-subtype / cross-disease / opposite-direction papers. Falls back if too few pass.
            if self.context_filter is not None and candidates:
                pool_size = min(self.cfg.context_filter_pool, len(candidates))
                pool = candidates[:pool_size]
                domain_focus = domain_focus_hints.get(domain, "")
                print(f"  >>> ContextFilter: evaluating context match on rerank top-{pool_size} ...")
                kept, decisions = self.context_filter.filter(
                    pool, patient_ctx_brief, domain_focus
                )
                # Print each decision for live inspection
                for d in decisions:
                    flag = "KEEP " if d["verdict"] == "KEEP" else "DROP "
                    print(f"    {flag} PMID={d['pmid']} | {d['title'][:90]} -- {d['reason']}")
                kept_n = len(kept)
                print(f"  >>> ContextFilter result: {kept_n}/{pool_size} kept")
                context_filter_log[domain] = decisions
                # Fallback (revised): if too few pass, prioritize KEEP items first, then backfill
                # up to min_keep from DROP items by rerank_score. Taking raw rerank top-N directly
                # would bypass filter decisions completely.
                if kept_n < self.cfg.context_filter_min_keep:
                    needed = self.cfg.context_filter_min_keep - kept_n
                    kept_ids = {id(d) for d in kept}
                    remaining = [d for d in candidates if id(d) not in kept_ids]
                    fillers = remaining[:needed]
                    print(
                        f"  [WARN] Only {kept_n} passed < min_keep={self.cfg.context_filter_min_keep}; "
                        f"fallback: keeping {kept_n} KEEP + backfilling {len(fillers)} by rerank order "
                        f"(still tagged DROP, handled downstream by SubReportVerifier rescue/filtering)"
                    )
                    candidates = list(kept) + fillers
                else:
                    candidates = kept

            final_docs = candidates[:self.cfg.answer_context_top_k]
            domain_docs[domain] = final_docs
            all_results[domain] = final_docs

        # 3.2.5 Build a unified global document registry (prevents citation conflicts across domains/shards)
        # Deduplication key priority: PMID > normalized title > id > __internal_idx
        global_docs_list = []
        doc_id_to_global_idx = {}
        def _make_uid(doc: Dict[str, Any]) -> str:
            pmid = str(doc.get("PMID", "")).strip()
            if pmid and pmid.lower() not in {"", "n/a", "none", "null"}:
                return f"pmid::{pmid}"
            title = str(doc.get("title", "")).strip().lower()
            # Normalize title: collapse extra whitespace and remove punctuation
            title = re.sub(r'\s+', ' ', title)
            title = re.sub(r'[^\w\s]', '', title)
            if title:
                return f"title::{title[:200]}"
            fallback = doc.get("id") or doc.get("__internal_idx")
            return f"fallback::{fallback}"

        for domain, docs in domain_docs.items():
            for d in docs:
                uid = _make_uid(d)
                if uid not in doc_id_to_global_idx:
                    global_docs_list.append(d)
                    doc_id_to_global_idx[uid] = len(global_docs_list)  # Assign 1, 2, 3...
                d["global_idx"] = doc_id_to_global_idx[uid]

        # 3.3 Generate domain sub-summaries + optional SubReportVerifier per-bullet verification / rescue
        # Global accumulators: failed rescue topics, verification logs, and newly rescued papers
        sub_report_unsupported_topics: List[str] = []
        sub_report_decisions: List[Dict[str, Any]] = []
        sub_report_added_docs_count: int = 0
        # Evidence-first mode: collect self-reported **Caveats** topics per domain
        # (topics discussed without direct RAG paper support).
        sub_report_self_caveats: Dict[str, List[str]] = {}

        for domain, task_cfg in tasks.items():
            docs = domain_docs[domain]
            if self.answerer and docs:
                print(f"Generating sub-summary for domain: {domain}...")
                sub_sum = self.answerer.answer_subtask(task_cfg["answer_task"], docs, stream=False)

                # === SubReportVerifier: per-bullet verification + rescue ===
                if self.sub_report_verifier is not None:
                    print(f"  >>> SubReportVerifier: verifying / rescuing bullets for {domain} ...")
                    result = self.sub_report_verifier.verify_sub_summary(
                        sub_sum=sub_sum,
                        domain=domain,
                        domain_final_docs=domain_docs[domain],
                        domain_wide_candidates=domain_wide_candidates.get(domain, []),
                        global_docs_list=global_docs_list,
                        doc_id_to_global_idx=doc_id_to_global_idx,
                        make_uid_fn=_make_uid,
                    )
                    sub_sum = result["cleaned"]
                    sub_report_unsupported_topics.extend(result["unsupported_topics"])
                    sub_report_decisions.extend(result["decisions"])
                    sub_report_added_docs_count += len(result["added_docs"])

                    n_existing = sum(1 for d in result["decisions"] if d["stage"] == "existing")
                    n_rescued = sum(1 for d in result["decisions"] if d["stage"].startswith("rescue") and d["verdict"] == "SUPPORTED")
                    n_failed = len(result["unsupported_topics"])
                    print(
                        f"  >>> SubReportVerifier result [{domain}]: "
                        f"existing {n_existing} judged, rescued {n_rescued}, "
                        f"unsupported (dropped) {n_failed}; "
                        f"new papers added to global_docs: {len(result['added_docs'])}"
                    )
                    for d in result["decisions"]:
                        if d["stage"].startswith("rescue") and d["verdict"] == "SUPPORTED":
                            print(f"    [RESCUED-{d['stage']}] PMID={d.get('pmid')} | {d.get('title','')[:80]}")
                    for t in result["unsupported_topics"]:
                        print(f"    [NO-SUPPORT] {t}")

                # === Evidence-first: extract LLM self-reported Caveats and strip them from sub-report ===
                # 1) Print raw version (with Caveats) to console so the user sees the complete sub-report.
                # 2) Store extracted caveats in sub_report_self_caveats[domain].
                # 3) Strip the Caveats block from sub_sum so sub_summaries[domain] retains only the main
                #    narrative (keeping synthesis input clean and free of caveat lists).
                self_caveats = _extract_caveats_from_sub_summary(sub_sum)
                if self_caveats:
                    sub_report_self_caveats[domain] = self_caveats
                    print(f"  >>> [Caveats from {domain}] LLM self-reported {len(self_caveats)} uncited topics:")
                    for c in self_caveats:
                        print(f"      - {c[:160]}")
                sub_sum_clean = _strip_caveat_section_from_sub_summary(sub_sum)
                sub_summaries[domain] = sub_sum_clean

                # Display corresponding references alongside the subtask output
                # (print raw sub_sum including caveats for manual review)
                print(sub_sum)
                print("\n[References for current domain]:")
                for d in docs:
                    idx = d.get('global_idx')
                    title = str(d.get("title", "No Title")).replace("\n", " ")
                    pmid = str(d.get("PMID", "N/A"))
                    print(f"[{idx}] {title} (PMID: {pmid})")
            else:
                sub_summaries[domain] = "No relevant evidence found."
                print(f"Generating sub-summary for domain: {domain}...\n{sub_summaries[domain]}")

        # 4. Final synthesis (The Reduce Phase)
        print("\n>>> Starting final report synthesis...")
        final_answer = None
        if self.answerer:
            score_val = parsed_data.get('score_val', 'N/A')
            is_poor_prognosis = float(score_val) < 0.5 if isinstance(score_val, (int, float)) else False
            prognosis_state = "POOR" if is_poor_prognosis else "GOOD"

            synthesis_prompt = f"""
            You are a clinical oncologist interpreting an ML model's prognosis prediction for this breast cancer patient.

            [Patient Input]
            {raw_input}
            Model prediction: score = {score_val} ({prognosis_state}); {rank_context}

            [Expert Sub-Reports]
            1. Genetic & Biological Profile: {sub_summaries.get('Genetic_Profile_Mechanism', 'No data.')}
            2. Pathway & Microenvironment: {sub_summaries.get('Pathway_Signaling_Mechanism', 'No data.')}

            [Task]
            Write a final report using the four headings below. All four sections are SHORT
            NARRATIVE paragraphs (1–3 paragraphs each). NO bullet lists.

            [CITATION POLICY — read carefully]
            The sub-reports already contain bracketed reference numbers (e.g. [3], [5, 7]) at
            sentences that are directly supported by the retrieved literature. When you fold a
            sub-report sentence into your final narrative:
            - If the sub-report sentence had a bracketed reference number, COPY THE SAME
              NUMBERS verbatim at the end of the corresponding sentence in your output.
              Do not drop them. Do not rename them.
            - If the sub-report sentence had no bracketed reference number (i.e., the
              sub-report stated it as canonical biology), write the corresponding sentence in
              your output WITHOUT a reference number too. Do NOT invent a number.
            - Section 1 (patient summary) and Section 4 (interpretive conclusion) generally do
              not need citations; cite only if folding in a directly-sourced fact from a
              sub-report.
            - NEVER write the literal placeholder strings "[N]", "[citation needed]",
              or "no citation". If you ever feel you want to write a generic "[N]" or "[#]"
              — STOP and either copy the actual number from the sub-report, or leave the
              sentence uncited.

            EXAMPLE of correct citation handling:
              Sub-report sentence with a citation:
                "TP53 loss-of-function in basal-like BC has been linked to increased
                 sensitivity to DNA-damaging chemo [1, 4]."
              ✅ GOOD final: "TP53 loss-of-function in basal-like BC has been linked to
                 increased sensitivity to DNA-damaging chemotherapy [1, 4]."
              ❌ BAD final:  "...DNA-damaging chemotherapy [N]."  (placeholder leaked)
              ❌ BAD final:  "...DNA-damaging chemotherapy."     (number dropped)

              Sub-report sentence WITHOUT a citation (canonical):
                "ER-negative / HER2-negative basal-like BC is generally chemo-sensitive."
              ✅ GOOD final: "ER-negative / HER2-negative basal-like BC is generally
                 chemo-sensitive."  (no citation — sub-report did not supply one)

            [Key facts — only what applies to this case]
            - {relevant_facts}

            [Rules]
            - Interpret, don't defend. If a feature points opposite to the prediction, say so plainly.
            - Group related biology (e.g., EZH2 + Polycomb + AURKB as one "epigenetic/proliferative
              axis"). Do NOT enumerate every pathway as a separate bullet.
            - Skip "Pathways in cancer" entirely (umbrella term, no mechanistic content).
            - In Section 4, name the most likely driver(s) of the prediction
              (e.g., "the model's confidence is likely driven by TP53 + basal-like + grade 2;
               the TIL biomarker pulls the other way").
            - No treatment advice. No AI-chatter, no "more research needed" apologies.

            [Output rules]
            - If you need to think through the problem first, wrap your reasoning in <think>...</think> tags. Everything inside <think>...</think> will be discarded.
            - After thinking (or without), the first VISIBLE line of your output (i.e., the first line OUTSIDE any <think> block) must be "### 1. Patient & Prediction Summary".
            - Output the report EXACTLY ONCE. After Section 4 ends, STOP generating. Do not output the report again.
            - Do not narrate what you are about to do or summarize what you wrote. Just produce the report.

            [Output — use exactly these four headings]
            ### 1. Patient & Prediction Summary
            (One short paragraph. Patient features + score + rank + predicted outcome.)

            ### 2. Genetic & Biological Basis
            (1–2 short paragraphs of narrative. Mutations + receptor + TIL: do they support,
             conflict with, or look mixed relative to the prediction?)

            ### 3. Pathway & Microenvironment Basis
            (1–2 short paragraphs of narrative. Group related pathways. Hedge mechanistic claims.
             End with one sentence on overall support / conflict.)

            ### 4. Interpretive Conclusion
            (One short paragraph. Does the integrated evidence lean toward, against, or sit
             mixed relative to the {prognosis_state} prediction? Name the dominant drivers.
             Mention rank {rank} and outcome {outcome}.)
            """
            
            # --- Internal cleaner: shared by both draft and critique outputs ---
            def _clean_synthesis_output(text: str) -> str:
                t = text
                # 1. Remove complete <think>...</think> blocks (including multiline)
                t = re.sub(r'<think>.*?</think>', '', t, flags=re.DOTALL | re.IGNORECASE)
                # 2. Handle malformed tag: orphan closing </think>
                if "</think>" in t:
                    t = t.split("</think>")[-1]
                # 3. Handle malformed tag: unclosed opening <think>
                t = re.sub(r'<think>.*', '', t, flags=re.DOTALL | re.IGNORECASE)

                # 4. Slice to the report starting at "### 1. Patient & Prediction Summary".
                #    Strict regex (requires literal "Patient & Prediction Summary"):
                strict_heading_re = (
                    r'^\s*#{1,6}\s*1\.\s*Patient\s*&\s*Prediction\s*Summary'
                )
                strict_matches = list(re.finditer(
                    strict_heading_re, t, flags=re.MULTILINE | re.IGNORECASE
                ))
                if strict_matches:
                    if len(strict_matches) == 1:
                        t = t[strict_matches[0].start():]
                    else:
                        # Multiple reports present (common when the model outputs both draft and critique).
                        # Heuristic: select the copy with the most [N] citations; break ties by taking the last copy.
                        starts = [m.start() for m in strict_matches] + [len(t)]
                        candidates = []
                        for i in range(len(strict_matches)):
                            chunk = t[starts[i]:starts[i + 1]]
                            cite_count = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', chunk))
                            candidates.append((cite_count, i, chunk))
                        # Sort: more citations first, ties broken by later occurrence (higher idx)
                        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
                        t = candidates[0][2]
                else:
                    # 4b. Loose fallback: match any heading starting with "### 1." in case the title changed
                    loose_heading_re = r'^\s*#{1,6}\s*1\.\s'
                    loose_matches = list(re.finditer(
                        loose_heading_re, t, flags=re.MULTILINE
                    ))
                    if loose_matches:
                        t = t[loose_matches[-1].start():]
                    else:
                        # 4c. Still no match -> strip common preamble prose
                        #     (models occasionally emit "Alright, I need to..." / "Here is the corrected..." etc.)
                        preamble_pat = re.compile(
                            r'^(?:'
                            r'alright[, ]'
                            r'|okay[, ]'
                            r'|ok[, ]'
                            r'|first[, ]'
                            r'|let me '
                            r'|let\'s '
                            r'|i (?:need|will|\'ll|am going) to '
                            r'|here(?:\s+is|\'s)\s+the\s+(?:corrected|final|updated|revised)'
                            r'|now[, ]\s*'
                            r').*$',
                            flags=re.MULTILINE | re.IGNORECASE,
                        )
                        t = preamble_pat.sub('', t)
                        # Strip echoed "- " bullet prompt instructions (e.g. "- Use the exact section headers")
                        t = re.sub(r'^\s*-\s+Use the .*$', '', t,
                                   flags=re.MULTILINE | re.IGNORECASE)
                        t = re.sub(r'^\s*-\s+Keep the .*$', '', t,
                                   flags=re.MULTILINE | re.IGNORECASE)

                # 5. Soft-remove [citation needed] / (no citation) / [N] / [#] placeholders
                t = re.sub(r'\s*\[citation needed\]\s*', ' ', t, flags=re.IGNORECASE)
                t = re.sub(r'\s*\(no citation\)\s*', ' ', t, flags=re.IGNORECASE)
                # LLMs occasionally copy descriptive "[N]" placeholders from the prompt verbatim;
                # remove such pseudo-markers ([N] / [n] / [#] / [?]) since they cannot be verified.
                t = re.sub(r'\s*\[\s*[Nn#?]\s*\]\s*', ' ', t)

                # 5b. Strip occasional spurious typo-correction lines from the critique pass:
                #     "Replace all instances of 'X' with 'Y' (typo correction)" -- hallucinated edits.
                t = re.sub(
                    r'^\s*[-*]?\s*Replace\s+all\s+instances\s+of\s+["\u201c\u2018\'].*?["\u201d\u2019\']'
                    r'\s+with\s+["\u201c\u2018\'].*?["\u201d\u2019\'].*$',
                    '', t, flags=re.MULTILINE | re.IGNORECASE,
                )
                t = re.sub(r'^\s*[-*]?\s*\(typo correction\)\s*$', '', t,
                           flags=re.MULTILINE | re.IGNORECASE)

                # 6. Collapse consecutive blank lines (avoid large gaps left by regex removals)
                t = re.sub(r'\n{3,}', '\n\n', t)

                return t.strip()

            # ---------- Pass 1: generate draft ----------
            print("\n>>> [Pass 1/2] Generating draft report...")
            raw_draft = self.answerer.generate_final(synthesis_prompt, stream=self.cfg.stream_answer)
            draft_clean = _clean_synthesis_output(raw_draft)

            # ---------- Pass 2: self-critique rewrite ----------
            if self.cfg.enable_self_critique:
                print("\n>>> [Pass 2/2] Running self-critique pass...")
                sub_summaries_text = (
                    "1. Genetic & Biological Profile:\n"
                    + sub_summaries.get('Genetic_Profile_Mechanism', 'No data.')
                    + "\n\n2. Pathway & Microenvironment:\n"
                    + sub_summaries.get('Pathway_Signaling_Mechanism', 'No data.')
                )
                raw_corrected = self.answerer.critique_report(
                    raw_input=raw_input,
                    sub_summaries_text=sub_summaries_text,
                    draft=draft_clean,
                    relevant_facts=relevant_facts,
                    stream=self.cfg.stream_answer,
                )
                corrected_clean = _clean_synthesis_output(raw_corrected)

                # ===== Critique degeneration guard =====
                # Weak LLMs exhibit 4 known failure modes during critique:
                #   (a) Truncation: output length < 40% of draft
                #   (b) Repetition loop: a line >= 30 chars repeated 8+ times
                #   (c) Structural collapse: missing `### 1. Patient` heading
                #   (d) Citation cliff: draft has >=3 [N] citations but critique outputs 0
                # If any fires, revert directly to the Pass 1 draft.
                def _is_degenerate_critique(crit_text: str, draft_text: str):
                    # (a) Too short
                    if len(crit_text) < max(200, int(0.4 * len(draft_text))):
                        return True, f"output too short ({len(crit_text)} vs {len(draft_text)} chars in draft)"
                    # (c) Missing section 1 heading = lost report structure
                    if not re.search(
                        r'^\s*#{1,6}\s*1\.\s*Patient', crit_text,
                        flags=re.MULTILINE | re.IGNORECASE
                    ):
                        return True, "missing '### 1. Patient' heading (output has no report structure)"
                    # (b) Line-level repetition detection
                    long_lines = [
                        ln.strip() for ln in crit_text.split('\n')
                        if len(ln.strip()) >= 30
                    ]
                    if long_lines:
                        from collections import Counter
                        top_line, top_count = Counter(long_lines).most_common(1)[0]
                        if top_count >= 8:
                            return True, (
                                f"line repeated {top_count} times: "
                                f"'{top_line[:80]}{'...' if len(top_line) > 80 else ''}'"
                            )
                    # (d) Citation drop-off
                    draft_cites = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', draft_text))
                    crit_cites = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', crit_text))
                    if draft_cites >= 3 and crit_cites == 0:
                        return True, f"all citations dropped ({draft_cites} → 0)"
                    return False, ""

                is_degen, degen_reason = _is_degenerate_critique(corrected_clean, draft_clean)
                if is_degen:
                    print(
                        f"[WARN] Critique output is degenerate ({degen_reason}). "
                        f"Falling back to Pass 1 draft."
                    )
                    final_answer = draft_clean
                else:
                    final_answer = corrected_clean
            else:
                final_answer = draft_clean

            # Citation drop check: warn if sub-reports had citations but the final report retained almost none.
            # Kept even after critique to monitor whether self-critique preserved citations.
            sub_text_concat = " ".join(sub_summaries.values())
            sub_cite_count = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', sub_text_concat))
            final_cite_count = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', final_answer))
            if sub_cite_count >= 4 and final_cite_count <= 1:
                warning_msg = (
                    f"\n\n[WARN] Citation drop detected: sub-reports had ~{sub_cite_count} "
                    f"citation markers but final report only has {final_cite_count}. "
                    f"Even after self-critique, the synthesis model is dropping citations. "
                    f"Consider strengthening the critique prompt or running another pass.\n"
                )
                print(warning_msg)
                final_answer += warning_msg

            # === ClaimVerifier: per-citation factuality verification ===
            # For every [N] marker in the final report, verify whether the cited paper's
            # abstract actually supports the sentence claim. Unsupported markers are stripped
            # while sentences are preserved. Runs before appending References.
            #
            # Safeguard: if strip ratio > max_strip_ratio, treat the verifier as degenerate
            # (e.g. a weak LLM rejecting everything) and revert to the pre-verification report.
            claim_verifier_log: List[Dict[str, Any]] = []
            claim_verifier_reverted: bool = False
            if self.claim_verifier is not None and global_docs_list:
                pre_cites = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', final_answer))
                print(f"  >>> ClaimVerifier: verifying {pre_cites} citation markers in final report ...")
                answer_before_verify = final_answer
                verified_answer, claim_verifier_log, verifier_dropped_sentences = self.claim_verifier.verify_and_strip(
                    final_answer, global_docs_list
                )
                strip_count = sum(1 for d in claim_verifier_log if d.get("verdict") == "UNSUPPORTED")
                kept_count = sum(1 for d in claim_verifier_log if d.get("verdict") == "SUPPORTED")
                total_pairs = len(claim_verifier_log)
                strip_ratio = (strip_count / total_pairs) if total_pairs > 0 else 0.0
                post_cites = len(re.findall(r'\[\d+(?:\s*,\s*\d+)*\]', verified_answer))
                print(
                    f"  >>> ClaimVerifier done: judged {total_pairs} (claim, citation) pairs -- "
                    f"SUPPORTED {kept_count}, UNSUPPORTED {strip_count} ({strip_ratio:.0%}); "
                    f"total markers {pre_cites} -> {post_cites}"
                )
                # Print each UNSUPPORTED decision for auditing
                for d in claim_verifier_log:
                    if d.get("verdict") == "UNSUPPORTED":
                        print(
                            f"     [STRIP] [{d['citation']}] PMID {d.get('pmid')} :: "
                            f"{d.get('reason','')[:120]}"
                        )
                # Safeguard fallback
                if (
                    total_pairs >= 3
                    and strip_ratio > self.cfg.claim_verifier_max_strip_ratio
                ):
                    print(
                        f"  >>> [WARN] ClaimVerifier strip ratio {strip_ratio:.0%} > "
                        f"limit {self.cfg.claim_verifier_max_strip_ratio:.0%}, "
                        f"detected verifier degeneration (over-aggressive). Reverting to pre-verification report."
                    )
                    final_answer = answer_before_verify
                    claim_verifier_reverted = True
                else:
                    # Keep sentences in the body when [N] markers are stripped, and disclose
                    # uncited claims in the Caveats section below.
                    final_answer = verified_answer

            # --- Caveats section (uncited topics flagged in sub-reports or by ClaimVerifier) ---
            # Placed before References so clinicians transparently see which claims lack direct RAG support.
            domain_label_map = {
                "Genetic_Profile_Mechanism": "Genetic & Biological",
                "Pathway_Signaling_Mechanism": "Pathway & Microenvironment",
            }
            all_caveats: List[Tuple[str, str]] = []
            # 1) Self-reported caveats from sub-reports (topics discussed without supporting papers)
            for dom, caveats in sub_report_self_caveats.items():
                label = domain_label_map.get(dom, dom)
                for c in caveats:
                    all_caveats.append((label, c))
            # 2) Sentences whose citations were all judged UNSUPPORTED by ClaimVerifier:
            #    Kept in the main body as uncited canonical statements and listed here for audit
            #    transparency so clinicians know their original [N] markers did not verify.
            if 'verifier_dropped_sentences' in locals() and verifier_dropped_sentences:
                for s in verifier_dropped_sentences:
                    all_caveats.append(("Citation removed by verifier", s))

            if all_caveats:
                cav_section = (
                    "\n\n### Caveats — claims without verified retrieval support\n"
                    "The items below were either (a) flagged by the sub-report itself as "
                    "canonical biology with no retrieved paper supporting them, or (b) "
                    "still kept in the main body but had their [N] citation stripped by "
                    "the post-hoc verifier because the originally attached reference's "
                    "abstract did not in fact support the specific claim. "
                    "Listed for transparency; clinicians should consult primary sources.\n"
                )
                for label, c in all_caveats:
                    cav_section += f"- [{label}] {c}\n"
                final_answer += cav_section
                if self.cfg.stream_answer:
                    print(cav_section)

            # --- Automatically append formatted References list at the end of final output ---
            if global_docs_list:
                ref_section = "\n\n### References\n"
                for i, d in enumerate(global_docs_list, 1):
                    title = str(d.get("title", "No Title")).replace("\n", " ")
                    pmid = str(d.get("PMID", "N/A"))
                    source = str(d.get("__source_file", "Unknown Source"))
                    ref_section += f"[{i}] {title} (PMID: {pmid}) (Source: {source})\n"
                
                final_answer += ref_section
                
                if self.cfg.stream_answer:
                    # Print References after streaming completes
                    print(ref_section)

        structured_refs = []
        if 'global_docs_list' in locals():
            for d in global_docs_list:
                structured_refs.append({
                    "global_idx": d.get("global_idx"),
                    "title": str(d.get("title", "No Title")).strip(),
                    "pmid": str(d.get("PMID", "N/A")),
                    "source_file": str(d.get("__source_file", "Unknown Source"))
                })

        return {
            "question": raw_input,
            "parsed_data": parsed_data,
            "case_id": case_id,
            "rank": rank,
            "outcome": outcome,
            "expanded_queries": all_expanded_queries,
            "sub_summaries": sub_summaries,
            "answer": final_answer,
            "references": structured_refs,
            "answer_streamed": self.cfg.stream_answer,
            # Per-domain KEEP/DROP decisions from ContextFilter for auditing / A-B comparison
            "context_filter_log": context_filter_log,
            # Per-(claim, citation) SUPPORTED/UNSUPPORTED decisions from ClaimVerifier
            "claim_verifier_log": claim_verifier_log if 'claim_verifier_log' in locals() else [],
            "claim_verifier_reverted": claim_verifier_reverted if 'claim_verifier_reverted' in locals() else False,
            # Per-bullet verification / rescue logs from SubReportVerifier (sub-report stage)
            "sub_report_verifier_log": sub_report_decisions,
            "sub_report_unsupported_topics": sub_report_unsupported_topics,
            "sub_report_rescued_added_docs": sub_report_added_docs_count,
            # Evidence-first mode: self-reported caveat lists per sub-report domain
            # (key = domain, value = ["topic1", "topic2", ...])
            "sub_report_self_caveats": sub_report_self_caveats,
            # Full-sentence claims whose citations were stripped by ClaimVerifier (unsupported by abstract)
            "verifier_dropped_sentences": (
                verifier_dropped_sentences
                if 'verifier_dropped_sentences' in locals() else []
            ),
        }


def print_results(payload: Dict[str, Any]) -> None:
    # During streaming, the terminal shows raw model tokens including preamble/CoT/duplicate sections.
    # Always print the cleaned final_answer here as the authoritative output.
    if payload.get("answer"):
        if payload.get("answer_streamed", False):
            print("\n========== Final Answer (cleaned, authoritative) ==========")
        else:
            print("\n========== Final Answer ==========")
        print(payload["answer"])

    print("\n========== Expanded Queries ==========")
    for i, q in enumerate(payload.get("expanded_queries", []), 1):
        print(f"{i}. {q}")

    if payload.get("show_retrieved_docs", False):
        print("\n========== Top Results ==========")
        for i, item in enumerate(payload.get("results", []), 1):
            title = str(item.get("title", ""))
            content = str(item.get("contents") or item.get("content") or item.get("text") or "")
            print(f"\n[{i}] rerank={item.get('rerank_score', 0.0):.4f}, dense={item.get('dense_score', 0.0):.4f}")
            print(f"title: {title}")
            print(f"content: {content[:280]}{'...' if len(content) > 280 else ''}")
            print(f"source: {item.get('__source_file', 'N/A')} | id: {item.get('id', 'N/A')}")


# ============================================================================
# Preset case prompts.
# Add new entries here and CLI `--case` choices will synchronize automatically.
# ============================================================================
CASE_QUESTIONS: Dict[str, str] = {
    "T136": """Case ID: T136\n
                        Patient profile information: PAM50 basal-like. Age at diagnosis: 67. Tumour size: T3. Lymph node involvement: NEG. Histological subtype: IDC. Histological grade: 3. ER status: NEG. HER2 status: NEG. median_lymph_KDE_knn_50: -3.6789. Gene mutations: TP53.
                        Lymphocyte density rank: 21/28 (1 = highest density among 28 patients with available digital pathology).\n
                        Treatment: Treatment consists of anthracycline chemotherapy and taxane chemotherapy, excluding anti-HER2 targeted therapy. It is administered via a reverse sequence, starting with taxane chemotherapy followed by anthracycline chemotherapy.\n
                        Model prediction score (out-of-fold probability of pCR): 0.9246\n
                        Model prediction rank: 1/29, predicted outcome: pCR\n
                        Important pathway and genes: Individual RNA attributions, top 10 by absolute integrated gradient: CNOT1 (-0.001888), CTNS (-0.001433), THY1 (-0.001382), GNG12 (-0.001357), RRP8 (+0.001342), SRSF1 (+0.001283), STK24 (+0.001272), ATG14 (-0.001253), NOL7 (+0.001248), RRAGA (+0.001232). Enriched pCR-associated pathways: Proteasome (PSMA7;PSMD8;PSME4), Cysteine and methionine metabolism (LDHC;MDH1;SMS), Motor proteins (CENPE;KIF11;KIFC1;TPM3;TUBG1), Polycomb repressive complex (EZH2;RBBP7;SCML2), Nucleocytoplasmic transport (ALYREF;IPO5;SENP2).\n""",
    "T008": """Case ID: T008\n
                        Patient profile information: PAM50 basal-like. Age at diagnosis: 50. Tumour size: T3. Lymph node involvement: POS. Histological subtype: IDC. Histological grade: 3. ER status: NEG. HER2 status: NEG. median_lymph_KDE_knn_50: -3.3937. No mutation flagged in the supplied panel.
                        Lymphocyte density rank: 10/28 (1 = highest density among 28 patients with available digital pathology).\n
                        Treatment: Treatment consists of anthracycline chemotherapy and taxane chemotherapy, excluding anti-HER2 targeted therapy. It is administered via a reverse sequence, starting with taxane chemotherapy followed by anthracycline chemotherapy.\n
                        Model prediction score (out-of-fold probability of pCR): 0.3698\n
                        Model prediction rank: 26/29, predicted outcome: RD\n
                        Important pathway and genes: Individual RNA attributions, top 10 by absolute integrated gradient: NPR1 (-0.022112), THY1 (-0.020607), APLNR (-0.019713), CTNS (-0.019547), GNG12 (-0.019052), DDHD2 (-0.018981), LARP6 (-0.015869), HYOU1 (-0.014881), F8 (-0.013880), ANG (+0.013821). Enriched RD-associated pathways: Peroxisome (ACAA1;ACSL5;CAT;ECH1;NUDT7;PRDX1;SOD1), Ferroptosis (ACSL5;FTL;GPX4;PRNP), Glutathione metabolism (GPX3;GPX4;GSTM3;PRDX6), Th1 and Th2 cell differentiation (IL12B;IL2RB;IL2RG;JAG1), Notch signaling pathway (HEY1;JAG1;NOTCH4).\n""",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local LLM query expansion + retrieval + reranking")
    parser.add_argument(
        "--pubmed_dir",
        type=str,
        default="../../data/Pubmed_RAG",
        help="Directory containing PubMed jsonl files",
    )
    parser.add_argument("--query_model_path", type=str, required=True, help="Local query expansion LLM path (any size)")
    parser.add_argument("--dense_model_path", type=str, required=True, help="Local dense retrieval model path")
    parser.add_argument("--reranker_model_path", type=str, required=True, help="Local reranker model path")
    parser.add_argument("--index_cache_dir", type=str, default=None, help="Directory for index cache")
    parser.add_argument(
        "--case",
        type=str,
        default="T136",
        choices=sorted(CASE_QUESTIONS.keys()),
        help=f"Preset patient case; choices: {sorted(CASE_QUESTIONS.keys())}. "
             "If --question is also provided, --question takes precedence.",
    )
    parser.add_argument(
        "--question",
        type=str,
        required=False,
        default=None,
        help="Custom patient prompt; if omitted, uses the preset prompt selected by --case.",
    )
    parser.add_argument("--interactive", action="store_true", help="Interactive mode (ignores --case / --question)")
    parser.add_argument("--max_docs", type=int, default=None, help="Maximum number of documents to load (for debugging)")
    parser.add_argument("--rebuild_index", action="store_true", help="Force rebuilding the vector index")
    parser.add_argument("--index_batch_size", type=int, default=64, help="Batch size for index construction")
    parser.add_argument("--expansion_count", type=int, default=4, help="Number of expanded queries (3-4)")
    parser.add_argument("--retrieve_k_each", type=int, default=30, help="Number of retrieved docs per query")
    parser.add_argument("--rerank_candidates", type=int, default=100, help="Number of candidates to rerank")
    parser.add_argument("--final_top_k", type=int, default=10, help="Number of final top results to return")
    parser.add_argument("--query_model_device", type=str, default="auto", help="Device for query model: auto/cpu")
    parser.add_argument("--use_multi_gpu", action="store_true", help="Enable multi-GPU (for index building and HF reranker)")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=None, help="GPU IDs to use, e.g.: --gpu_ids 0 1")
    parser.add_argument("--answer_model_path", type=str, default=None, help="Local answer model path; defaults to sharing query_model_path")
    parser.add_argument("--answer_model_device", type=str, default="auto", help="Device for answer model: auto/cpu")
    parser.add_argument("--answer_context_top_k", type=int, default=10, help="Number of retrieved context docs passed to answer generation")
    parser.add_argument("--answer_max_new_tokens", type=int, default=4096, help="Maximum new tokens generated for answers")
    parser.add_argument("--stream_answer", action="store_true", help="Enable streaming output during answer generation")
    parser.add_argument("--disable_answer", action="store_true", help="Run retrieval only without answer generation")
    parser.add_argument("--show_retrieved_docs", default=True, action="store_true", help="Display retrieved document details (off by default)")
    parser.add_argument("--disable_self_critique", action="store_true",
                        help="Disable self-critique rewrite on the final report (enabled by default; runs single-pass synthesis when disabled)")
    # ---- ContextFilter (Plan A) ----
    parser.add_argument("--disable_context_filter", action="store_true",
                        help="Disable post-rerank ContextFilter (enabled by default; for ablation comparison).")
    parser.add_argument("--context_filter_pool", type=int, default=15,
                        help="Candidate pool size passed to ContextFilter (rerank top-N)")
    parser.add_argument("--context_filter_min_keep", type=int, default=3,
                        help="Minimum kept papers in ContextFilter before falling back to rerank top-N")
    # ---- ClaimVerifier (Plan C) ----
    parser.add_argument("--disable_claim_verifier", action="store_true",
                        help="Disable per-citation factuality verification (enabled by default). "
                             "When disabled, [N] markers in the final report are not stripped; "
                             "useful for A/B comparison.")
    parser.add_argument("--claim_verifier_max_abstract_chars", type=int, default=8192,
                        help="Maximum abstract character length passed to the ClaimVerifier prompt")
    parser.add_argument("--claim_verifier_max_strip_ratio", type=float, default=0.99,
                        help="Maximum strip ratio for ClaimVerifier before treating it as degenerate "
                             "and reverting to the pre-verification report (default 0.99).")
    parser.add_argument("--enable_sub_report_verifier", action="store_true",
                        help="Enable SubReportVerifier (per-bullet verification + rescue during sub-report stage). "
                             "Disabled by default (not applicable in narrative pipeline). "
                             "Enable only when sub-reports use bullet format.")
    parser.add_argument("--sub_rescue_fine", type=int, default=5,
                        help="(Only applies with --enable_sub_report_verifier) "
                             "Max fine-ranked remainder papers judged during rescue (default 5).")
    parser.add_argument("--sub_rescue_wide", type=int, default=10,
                        help="(Only applies with --enable_sub_report_verifier) "
                             "Max coarse-ranked papers judged during rescue (default 10).")
    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Path to save results JSON; if omitted, defaults to ./results_dir/res_<CASE>.json.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # --- Restrict GPU visibility ---
    if args.gpu_ids is not None:
        # Convert gpu_ids to comma-separated string, e.g. "0,1"
        gpu_str = ",".join(map(str, args.gpu_ids))
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
        print(f"Set CUDA_VISIBLE_DEVICES={gpu_str}; this process will only use these GPUs.")
        
        # Important: once CUDA_VISIBLE_DEVICES is set, physical GPUs (e.g. 0,1)
        # are remapped to logical indices 0..N-1 in this process.
        # Reset args.gpu_ids to the remapped logical indices accordingly.
        original_gpu_count = len(args.gpu_ids)
        args.gpu_ids = list(range(original_gpu_count))
    # --------------------------------


    cache_dir = args.index_cache_dir or str(Path(args.pubmed_dir) / ".retrieval_cache")

    cfg = PipelineConfig(
        pubmed_dir=args.pubmed_dir,
        query_model_path=args.query_model_path,
        dense_model_path=args.dense_model_path,
        reranker_model_path=args.reranker_model_path,
        index_cache_dir=cache_dir,
        max_docs=args.max_docs,
        rebuild_index=args.rebuild_index,
        index_batch_size=args.index_batch_size,
        expansion_count=args.expansion_count,
        retrieve_k_each=args.retrieve_k_each,
        rerank_candidates=args.rerank_candidates,
        final_top_k=args.final_top_k,
        query_model_device=args.query_model_device,
        use_multi_gpu=args.use_multi_gpu,
        gpu_ids=args.gpu_ids,
        answer_model_path=args.answer_model_path,
        answer_model_device=args.answer_model_device,
        answer_context_top_k=args.answer_context_top_k,
        answer_max_new_tokens=args.answer_max_new_tokens,
        stream_answer=args.stream_answer,
        disable_answer=args.disable_answer,
        show_retrieved_docs=args.show_retrieved_docs,
        enable_self_critique=not args.disable_self_critique,
        enable_context_filter=not args.disable_context_filter,
        context_filter_pool=args.context_filter_pool,
        context_filter_min_keep=args.context_filter_min_keep,
        enable_claim_verifier=not args.disable_claim_verifier,
        claim_verifier_max_abstract_chars=args.claim_verifier_max_abstract_chars,
        claim_verifier_max_strip_ratio=args.claim_verifier_max_strip_ratio,
        enable_sub_report_verifier=args.enable_sub_report_verifier,
        sub_rescue_fine=args.sub_rescue_fine,
        sub_rescue_wide=args.sub_rescue_wide,
    )
    pipeline = QueryExpandRetrieveRerankPipeline(cfg)

    def run_once(q: str) -> None:
        payload = pipeline.run(q)
        print_results(payload)
        if args.save_path:
            Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(args.save_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to: {args.save_path}")

    if args.interactive:
        print("Entering interactive mode; type exit/quit to end.")
        while True:
            q = input("\nEnter question: ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            run_once(q)
    else:
        # --question takes precedence; otherwise use the preset prompt selected by --case.
        if args.question:
            q = args.question
            case_tag = parse_patient_input(q).get("case_id") or "CUSTOM"
        else:
            q = CASE_QUESTIONS[args.case]
            case_tag = args.case
            print(f"[INFO] Using preset case = {args.case}")

        # If save_path is not specified, automatically name the file by case
        if not args.save_path:
            args.save_path = f"./results_dir/res_{case_tag}.json"
            print(f"[INFO] Auto save_path = {args.save_path}")

        run_once(q)


if __name__ == "__main__":
    main()
