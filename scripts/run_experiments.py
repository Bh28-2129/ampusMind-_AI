"""
Runs the controlled Part B experiments:
  1. Baseline: chunk_size=500, chunk_overlap=100, top_k=4
  2. Improved: chunk_size=800, chunk_overlap=100, top_k=4 (single variable changed)

Generates:
  - evaluation/baseline_results.xlsx
  - evaluation/improved_results.xlsx
  - evaluation/comparison_summary.json
  - reports/performance_comparison.png
  - evaluation/failure_analysis.pdf (top 3 worst-performing questions)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_PDF_PATH,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    EVALUATION_DIR,
    REPORTS_DIR,
    VECTOR_STORE_DIR,
)
from src.evaluation import run_evaluation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("experiments")


def generate_comparison_chart(base_sum: dict, imp_sum: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "CampusMind AI — Controlled RAG Experiment: Chunk Size 500 vs. 800 Tokens (Overlap=100, Top-K=4)",
        fontsize=13, fontweight="bold", color="#0F2544", y=0.98,
    )

    # Panel 1: Accuracy metrics
    ax1 = axes[0]
    labels = ["Overall", "Answerable", "Easy", "Hard"]
    b_vals = [
        base_sum["overall_accuracy_pct"],
        base_sum["answerable_accuracy_pct"],
        base_sum["easy_accuracy_pct"],
        base_sum["hard_accuracy_pct"],
    ]
    i_vals = [
        imp_sum["overall_accuracy_pct"],
        imp_sum["answerable_accuracy_pct"],
        imp_sum["easy_accuracy_pct"],
        imp_sum["hard_accuracy_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    r1 = ax1.bar(x - w / 2, b_vals, w, label="Baseline (500)", color="#1B4272")
    r2 = ax1.bar(x + w / 2, i_vals, w, label="Improved (800)", color="#0E8A9B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy Breakdown (%)", fontweight="bold", color="#0F2544")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", fontsize=8, fontweight="bold")

    # Panel 2: Response Time & Hallucination
    ax2 = axes[1]
    m_labels = ["Avg Resp.\nTime (s)", "Cold Start\nTime (s)", "Hallucination\nRate (%)"]
    b2 = [base_sum["avg_response_time_sec"], base_sum["cold_start_response_sec"], base_sum["hallucination_rate_pct"]]
    i2 = [imp_sum["avg_response_time_sec"], imp_sum["cold_start_response_sec"], imp_sum["hallucination_rate_pct"]]
    x2 = np.arange(len(m_labels))
    b_bars = ax2.bar(x2 - w / 2, b2, w, label="Baseline (500)", color="#1B4272")
    i_bars = ax2.bar(x2 + w / 2, i2, w, label="Improved (800)", color="#0E8A9B")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, fontsize=9)
    ax2.set_ylim(0, max(max(b2), max(i2), 10) * 1.28)
    ax2.set_title("Latency & Hallucination Metrics", fontweight="bold", color="#0F2544")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for rect in list(b_bars) + list(i_bars):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", fontsize=8, fontweight="bold")

    # Panel 3: System Resources & Chunks
    ax3 = axes[2]
    r_labels = ["Peak RAM\n(GB)", "Total Chunks\n(×100)"]
    b3 = [base_sum["peak_ram_mb"] / 1024.0, base_sum["total_chunks_indexed"] / 100.0]
    i3 = [imp_sum["peak_ram_mb"] / 1024.0, imp_sum["total_chunks_indexed"] / 100.0]
    x3 = np.arange(len(r_labels))
    r3_b = ax3.bar(x3 - w / 2, b3, w, label="Baseline (500)", color="#1B4272")
    r3_i = ax3.bar(x3 + w / 2, i3, w, label="Improved (800)", color="#0E8A9B")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(r_labels)
    ax3.set_ylim(0, max(max(b3), max(i3), 1) * 1.32)
    ax3.set_title("Memory Footprint & Index Size", fontweight="bold", color="#0F2544")
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    for rect in list(r3_b) + list(r3_i):
        h = rect.get_height()
        ax3.text(rect.get_x() + rect.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    logger.info("Saved performance comparison chart to %s", out_path)


def _diagnose_failure(row: dict) -> tuple[str, str, str]:
    """Classify root cause & technical fix honestly from measured retrieval & output fields."""
    in_doc = str(row["answer_in_document"]).lower() == "yes"
    refused = str(row["refused"]).lower() == "yes"
    exp_page = str(row.get("expected_source_page", "")).strip()
    ret_pages = str(row.get("retrieved_source_pages", "")).strip()
    sim = float(row.get("top_similarity_score", 0.0))

    exp_nums = set()
    for tok in exp_page.replace("-", ",").split(","):
        tok = tok.strip()
        if tok.isdigit():
            exp_nums.add(int(tok))
    ret_nums = set()
    for tok in ret_pages.split(","):
        tok = tok.strip()
        if tok.isdigit():
            ret_nums.add(int(tok))

    if not in_doc and not refused:
        return (
            "Generation / Threshold Guardrail (Hallucination on Out-of-Document Query)",
            f"Best similarity score ({sim:.3f}) exceeded the threshold gate and the small <4B LLM used parametric knowledge or speculative phrasing instead of refusing.",
            "Raise the cosine relevance threshold, add a reranker (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2), and add post-generation entailment verification.",
        )

    if in_doc and exp_nums and not (exp_nums & ret_nums):
        return (
            "Retrieval Failure (Expected Page Not in Top-K)",
            f"Expected page(s) [{exp_page}] were not retrieved in top-K [{ret_pages}] (max cosine similarity {sim:.3f}). Dense embedding missed exact keywords/tables or course codes.",
            "Adopt hybrid retrieval (BM25 keyword search + FAISS dense search with Reciprocal Rank Fusion) and increase top-K from 4 to 6–8 with cross-encoder reranking.",
        )

    if in_doc and refused:
        return (
            "Over-Strict Refusal (False Negative)",
            f"Expected page(s) [{exp_page}] vs retrieved [{ret_pages}] (similarity {sim:.3f}). Either the threshold blocked a valid passage or the LLM hesitated to synthesize scattered table entries.",
            "Tune relevance threshold on a validation split, use layout-aware PDF table extraction (e.g., pdfplumber/markdown tables), and allow structured multi-chunk synthesis.",
        )

    return (
        "Generation / Context Synthesis Limitation",
        f"Expected page(s) [{exp_page}] overlapped retrieved pages [{ret_pages}] (similarity {sim:.3f}), yet the 3B model missed key terms, truncated structured lists, or failed multi-passage reasoning.",
        "Improve prompt formatting with table-preserving chunking, increase num_predict slightly, add a cross-encoder reranker so the single best passage appears first, or evaluate a quantized 4B–7B model if hardware permits.",
    )


def generate_failure_analysis_pdf(records: List[dict], summary: dict, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    # Sort worst performers first: lowest score, then highest latency
    ranked = sorted(
        records,
        key=lambda r: (float(r["correctness_score"]), -float(r["top_similarity_score"]), -float(r["response_time_sec"])),
    )
    worst3 = ranked[:3]

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0F2544"), spaceAfter=4)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_st = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0E6B7B"), spaceBefore=10, spaceAfter=4)
    body_st = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=8.8, leading=12.2, textColor=colors.HexColor("#1E293B"))
    label_st = ParagraphStyle("LabelCustom", parent=styles["Normal"], fontSize=8.8, leading=12, textColor=colors.HexColor("#0F2544"), fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("CampusMind AI — Three Worst Failures Analysis", title_st))
    story.append(Paragraph(
        f"Source run: <b>{summary.get('experiment_label')}</b> | Model: <b>{summary.get('model_used')}</b> | "
        f"Chunk Size: {summary.get('chunk_size')} | Overlap: {summary.get('chunk_overlap')} | "
        f"Overall Accuracy: {summary.get('overall_accuracy_pct')}% | Hallucination Rate: {summary.get('hallucination_rate_pct')}%",
        sub_st,
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#0E6B7B"), spaceAfter=8))
    story.append(Paragraph(
        "The three lowest-scoring evaluation questions from the actual benchmark run are analyzed below. "
        "Every answer, retrieved passage, page number, and similarity score comes directly from the executed local pipeline.",
        body_st,
    ))
    story.append(Spacer(1, 8))

    for i, r in enumerate(worst3, start=1):
        cause_type, why_failed, proposed_fix = _diagnose_failure(r)
        block = []
        block.append(Paragraph(
            f"Failure #{i}: {r['question_id']} ({r['category']}) — Score: {r['correctness_score']} / 1.0",
            h2_st,
        ))
        passage_snip = (str(r.get("top_retrieved_passage", ""))[:420] + "...").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        exp_clean = str(r["expected_answer"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        act_clean = str(r["actual_model_answer"])[:550].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        q_clean = str(r["question"]).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        data = [
            [Paragraph("1. Question", label_st), Paragraph(q_clean, body_st)],
            [Paragraph("2. Expected Answer", label_st), Paragraph(f"{exp_clean} (Expected Page: {r.get('expected_source_page') or 'N/A — OOD'})", body_st)],
            [Paragraph("3. Actual Answer", label_st), Paragraph(f"{act_clean}<br/><i>Retrieved Pages: {r.get('retrieved_source_pages')} | Sim: {r.get('top_similarity_score')} | Time: {r.get('response_time_sec')}s</i>", body_st)],
            [Paragraph("4. Top Retrieved Passage", label_st), Paragraph(passage_snip, body_st)],
            [Paragraph("5. Why Model Failed", label_st), Paragraph(why_failed, body_st)],
            [Paragraph("6. Failure Category", label_st), Paragraph(cause_type, body_st)],
            [Paragraph("7. Proposed Technical Fix", label_st), Paragraph(proposed_fix, body_st)],
        ]
        tbl = Table(data, colWidths=[1.65 * inch, 5.4 * inch])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        block.append(tbl)
        block.append(Spacer(1, 10))
        story.append(KeepTogether(block))

    doc.build(story)
    logger.info("Saved failure analysis report to %s", out_pdf)


def main() -> None:
    questions_xlsx = EVALUATION_DIR / "evaluation_questions.xlsx"
    base_xlsx = EVALUATION_DIR / "baseline_results.xlsx"
    imp_xlsx = EVALUATION_DIR / "improved_results.xlsx"
    comp_json = EVALUATION_DIR / "comparison_summary.json"
    comp_png = REPORTS_DIR / "performance_comparison.png"
    fail_pdf = EVALUATION_DIR / "failure_analysis.pdf"

    logger.info("=== RUNNING BASELINE EXPERIMENT (chunk_size=500, overlap=100) ===")
    base_res = run_evaluation(
        questions_xlsx=questions_xlsx,
        output_xlsx=base_xlsx,
        pdf_path=DEFAULT_PDF_PATH,
        chunk_size=500,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        top_k=DEFAULT_TOP_K,
        relevance_threshold=DEFAULT_RELEVANCE_THRESHOLD,
        experiment_label="Baseline (Chunk 500)",
        vector_store_dir=VECTOR_STORE_DIR,
    )

    logger.info("=== RUNNING IMPROVED EXPERIMENT (chunk_size=800, overlap=100) ===")
    imp_res = run_evaluation(
        questions_xlsx=questions_xlsx,
        output_xlsx=imp_xlsx,
        pdf_path=DEFAULT_PDF_PATH,
        chunk_size=800,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        top_k=DEFAULT_TOP_K,
        relevance_threshold=DEFAULT_RELEVANCE_THRESHOLD,
        experiment_label="Improved (Chunk 800)",
        vector_store_dir=VECTOR_STORE_DIR,
    )

    comparison = {
        "baseline": base_res["summary"],
        "improved": imp_res["summary"],
    }
    with open(comp_json, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    generate_comparison_chart(base_res["summary"], imp_res["summary"], comp_png)
    # Analyze the 3 worst failures from baseline run (also shows real failure modes)
    generate_failure_analysis_pdf(base_res["records"], base_res["summary"], fail_pdf)

    logger.info("=== EXPERIMENTS COMPLETE ===")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
