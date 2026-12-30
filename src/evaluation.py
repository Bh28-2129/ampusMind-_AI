"""
Evaluation runner for CampusMind AI.
Loads the 25 questions from evaluation/evaluation_questions.xlsx, runs them against
a configured RAG index (e.g., chunk_size=500 baseline vs chunk_size=800 improved),
measures real latency & RAM via psutil, and saves formatted Excel result workbooks.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    EVALUATION_DIR,
    MIN_PDF_PAGES,
    VECTOR_STORE_DIR,
)
from src.metrics import (
    compute_evaluation_summary,
    get_ollama_memory_mb,
    get_process_memory_mb,
    get_system_memory_info,
)
from src.rag_pipeline import CampusMindRAGPipeline

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())


def auto_grade_answer(
    category: str,
    answer_in_doc: bool,
    expected_answer: str,
    actual_answer: str,
    refused: bool,
    key_terms: Optional[str] = None,
) -> tuple[float, str, str]:
    """
    Consistent automated grading rubric (designed to be transparent and auditable):
      - Out-of-document questions:
          1.0 if model clearly refused / stated info is absent ("Not Hallucinated")
          0.0 if model invented an answer ("Hallucinated")
      - Answerable questions:
          Compare normalized expected key terms (or significant words from expected answer)
          against the actual generated answer.
          1.0 if refused==False and term_coverage >= 0.60
          0.5 if refused==False and 0.25 <= term_coverage < 0.60
          0.0 if refused==True or term_coverage < 0.25
    Returns: (score, hallucination_status, note)
    """
    if not answer_in_doc:
        if refused:
            return 1.0, "Not Hallucinated", "Correctly refused / identified missing information."
        return 0.0, "Hallucinated", "Generated an answer for an out-of-document question."

    if refused:
        return 0.0, "False Refusal", "Refused an answerable question present in the document."

    actual_norm = _normalize_text(actual_answer)

    # Prefer explicit pipe- or comma-separated key_terms when supplied in workbook
    if key_terms and str(key_terms).strip() and str(key_terms).strip().lower() != "nan":
        terms = [t.strip().lower() for t in re.split(r"[|;,]", str(key_terms)) if t.strip()]
    else:
        stopwords = {
            "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
            "have", "has", "had", "not", "but", "can", "will", "into", "about", "such",
            "their", "there", "which", "when", "where", "what", "who", "how", "more",
            "than", "then", "also", "been", "being", "each", "both", "some", "must",
            "should", "could", "would", "page", "pages", "pdf", "document", "course",
        }
        tokens = [w for w in _normalize_text(expected_answer).split() if len(w) > 2 and w not in stopwords]
        # Preserve order and deduplicate
        seen = set()
        terms = []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                terms.append(t)

    if not terms:
        return 0.5, "Review Needed", "No key terms extracted for automatic check."

    matched = [t for t in terms if _normalize_text(t).strip() in actual_norm]
    ratio = len(matched) / len(terms)

    if ratio >= 0.60:
        return 1.0, "Grounded", f"Matched {len(matched)}/{len(terms)} key terms ({ratio:.0%})."
    elif ratio >= 0.25:
        return 0.5, "Partially Grounded", f"Matched {len(matched)}/{len(terms)} key terms ({ratio:.0%})."
    else:
        return 0.0, "Incorrect/Unsupported", f"Matched only {len(matched)}/{len(terms)} key terms ({ratio:.0%})."


def run_evaluation(
    questions_xlsx: str | Path = EVALUATION_DIR / "evaluation_questions.xlsx",
    output_xlsx: str | Path = EVALUATION_DIR / "baseline_results.xlsx",
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    top_k: int = DEFAULT_TOP_K,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    experiment_label: str = "Baseline (Chunk 500)",
    vector_store_dir: Optional[str | Path] = None,
) -> Dict:
    """
    Execute all evaluation questions against a freshly built index with the exact config,
    capture cold-start & warm-start timing and psutil RAM usage, and write an Excel report.
    """
    questions_df = pd.read_excel(questions_xlsx)
    required_cols = {"question_id", "category", "question", "expected_answer", "answer_in_document"}
    missing = required_cols - set(questions_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {questions_xlsx}: {missing}")

    store_dir = Path(vector_store_dir) if vector_store_dir else VECTOR_STORE_DIR
    pipeline = CampusMindRAGPipeline(vector_store_dir=store_dir, auto_load_index=False)

    logger.info("[%s] Building FAISS index (chunk_size=%d, overlap=%d)...", experiment_label, chunk_size, chunk_overlap)
    t_idx = time.perf_counter()
    index_stats = pipeline.ingest_pdf(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_pages=MIN_PDF_PAGES,
    )
    index_build_sec = round(time.perf_counter() - t_idx, 2)
    embed_load_sec = round(pipeline.embedding_model.load_time_sec, 2)

    # Identify best local model and measure cold-start load time explicitly
    chosen_model, warn = pipeline.llm_client.resolve_best_local_model()
    if not chosen_model:
        raise RuntimeError(f"No eligible local <4B Ollama model available: {warn}")
    if warn:
        logger.warning(warn)

    # First query run is recorded as cold-start latency if model wasn't loaded yet
    model_load_sec = 0.0
    records: List[dict] = []

    for idx, row in questions_df.iterrows():
        qid = str(row["question_id"])
        cat = str(row["category"])
        question = str(row["question"])
        expected = str(row["expected_answer"])
        in_doc_str = str(row["answer_in_document"]).strip().lower()
        answer_in_doc = in_doc_str in ("yes", "true", "1")
        expected_page = row.get("expected_source_page", "")
        key_terms = row.get("key_terms", "")

        logger.info("[%s] Running %d/%d (%s): %s", experiment_label, idx + 1, len(questions_df), qid, question[:70])
        resp = pipeline.answer(
            question=question,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            model_override=chosen_model,
        )

        # Capture model load time on first LLM call
        if resp.llm_load_time_sec > model_load_sec:
            model_load_sec = resp.llm_load_time_sec

        proc_ram_mb = get_process_memory_mb()
        ollama_ram_mb = get_ollama_memory_mb()
        sys_mem = get_system_memory_info()

        score, hall_status, note = auto_grade_answer(
            category=cat,
            answer_in_doc=answer_in_doc,
            expected_answer=expected,
            actual_answer=resp.answer,
            refused=resp.refused,
            key_terms=key_terms,
        )

        top_passage = resp.retrieved_chunks[0].text[:600] if resp.retrieved_chunks else ""
        retrieved_pages_str = ", ".join(str(p) for p in resp.retrieved_pages)
        cited_pages_str = ", ".join(str(p) for p in resp.cited_pages)

        records.append(
            {
                "question_id": qid,
                "category": cat,
                "question": question,
                "expected_answer": expected,
                "answer_in_document": "Yes" if answer_in_doc else "No",
                "expected_source_page": "" if pd.isna(expected_page) else str(expected_page),
                "actual_model_answer": resp.answer,
                "retrieved_source_pages": retrieved_pages_str,
                "cited_pages": cited_pages_str,
                "top_similarity_score": round(resp.max_similarity_score, 4),
                "refused": "Yes" if resp.refused else "No",
                "correctness_score": score,
                "response_time_sec": round(resp.total_time_sec, 3),
                "retrieval_time_sec": round(resp.retrieval_time_sec, 3),
                "generation_time_sec": round(resp.generation_time_sec, 3),
                "llm_load_time_sec": round(resp.llm_load_time_sec, 3),
                "tokens_per_sec": resp.tokens_per_sec,
                "process_ram_mb": round(proc_ram_mb, 1),
                "ollama_ram_mb": round(ollama_ram_mb, 1),
                "total_ram_mb": round(proc_ram_mb + ollama_ram_mb, 1),
                "system_ram_used_pct": sys_mem["percent"],
                "hallucination_status": hall_status,
                "evaluation_notes": note,
                "top_retrieved_passage": top_passage,
            }
        )

    summary = compute_evaluation_summary(records)
    llm_times = [r["response_time_sec"] for r in records if r["generation_time_sec"] > 0]
    cold_start_sec = round(llm_times[0], 3) if llm_times else 0.0
    warm_start_avg_sec = round(sum(llm_times[1:]) / len(llm_times[1:]), 3) if len(llm_times) > 1 else cold_start_sec

    summary.update(
        {
            "experiment_label": experiment_label,
            "model_used": chosen_model,
            "embedding_model": pipeline.embedding_model.model_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "relevance_threshold": relevance_threshold,
            "total_chunks_indexed": index_stats["total_chunks"],
            "total_pages_indexed": index_stats["total_pages"],
            "index_build_time_sec": index_build_sec,
            "embedding_load_time_sec": embed_load_sec,
            "model_load_time_sec": round(model_load_sec, 3),
            "cold_start_response_sec": cold_start_sec,
            "warm_start_avg_response_sec": warm_start_avg_sec,
        }
    )

    write_results_excel(records=records, summary=summary, output_path=output_xlsx)
    logger.info("[%s] Saved results to %s (Accuracy=%.2f%%, Hallucination=%.2f%%)",
                experiment_label, output_xlsx, summary["overall_accuracy_pct"], summary["hallucination_rate_pct"])
    return {"summary": summary, "records": records, "output_path": str(output_xlsx)}


def write_results_excel(records: List[dict], summary: dict, output_path: str | Path) -> None:
    """Write formatted evaluation results workbook with Summary + Detailed Results sheets."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(color="1E3A5F", bold=True, size=14)
    wrap_top = Alignment(vertical="top", wrap_text=True)

    # Sheet 1: Summary Metrics
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum["A1"] = f"CampusMind AI - Evaluation Summary ({summary.get('experiment_label', '')})"
    ws_sum["A1"].font = title_font
    ws_sum.merge_cells("A1:B1")

    ws_sum.append(["Metric", "Value"])
    for cell in ws_sum[2]:
        cell.fill = header_fill
        cell.font = header_font

    for k, v in summary.items():
        label = k.replace("_", " ").title()
        ws_sum.append([label, v])

    ws_sum.column_dimensions["A"].width = 36
    ws_sum.column_dimensions["B"].width = 28

    # Sheet 2: Detailed Results
    ws_det = wb.create_sheet("Results")
    df = pd.DataFrame(records)
    headers = list(df.columns)
    ws_det.append(headers)
    for cell in ws_det[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in df.itertuples(index=False, name=None):
        ws_det.append(list(row))

    for row_cells in ws_det.iter_rows(min_row=2):
        for c in row_cells:
            c.alignment = wrap_top

    # Sensible column widths
    widths = {
        "question_id": 12,
        "category": 16,
        "question": 38,
        "expected_answer": 42,
        "actual_model_answer": 48,
        "evaluation_notes": 30,
        "top_retrieved_passage": 48,
    }
    for col_idx, col_name in enumerate(headers, start=1):
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        ws_det.column_dimensions[col_letter].width = widths.get(col_name, 16)

    ws_det.freeze_panes = "D2"
    wb.save(out)
