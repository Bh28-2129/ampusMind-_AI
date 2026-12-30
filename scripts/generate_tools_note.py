"""
Generates the professional one-page PDF project note:
  reports/tools_time_week1.pdf

Sections:
  A. Tools Used
  B. Realistic Time Breakdown
  C. What I Would Build in Week One at Reducate.ai
"""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "reports" / "tools_time_week1.pdf"


def build_one_page_note() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.4 * inch,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0F2544")
    teal = colors.HexColor("#0E6B7B")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#64748B")
    light_bg = colors.HexColor("#F1F5F9")
    border_col = colors.HexColor("#CBD5E1")

    title_st = ParagraphStyle("T", parent=styles["Heading1"], fontSize=17.5, leading=20, textColor=navy, spaceAfter=2)
    sub_st = ParagraphStyle("S", parent=styles["Normal"], fontSize=9.2, leading=12, textColor=muted, spaceAfter=6)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.2, leading=14, textColor=teal, spaceBefore=8, spaceAfter=3)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=slate)
    cell_b = ParagraphStyle("CB", parent=styles["Normal"], fontSize=8.1, leading=10.5, textColor=slate)
    cell_h = ParagraphStyle("CH", parent=styles["Normal"], fontSize=8.2, leading=10.5, textColor=colors.white, fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("CampusMind AI — One-Page Project Note", title_st))
    story.append(Paragraph(
        "<b>Reducate.ai / Planto.ai — AI &amp; Data Science Intern Assignment</b> &nbsp;|&nbsp; "
        "\"Your University's Knowledge, Powered by Private On-Device AI.\"",
        sub_st,
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=teal, spaceAfter=6))

    # --- SECTION A: TOOLS USED ---
    story.append(Paragraph("A. Tools &amp; Technology Stack (100% Local AI Stack)", h2_st))
    tools_data = [
        [Paragraph("Layer", cell_h), Paragraph("Tool / Library", cell_h), Paragraph("Role in CampusMind AI", cell_h)],
        [Paragraph("Language", cell_b), Paragraph("<b>Python 3.12</b>", cell_b), Paragraph("Core runtime, typed modular pipeline, automated pytest suite", cell_b)],
        [Paragraph("Local LLM Runtime", cell_b), Paragraph("<b>Ollama</b> (localhost)", cell_b), Paragraph("Serves quantized local LLMs on 127.0.0.1:11434 (zero cloud APIs)", cell_b)],
        [Paragraph("Primary LLM", cell_b), Paragraph("<b>Qwen2.5-3B-Instruct</b>", cell_b), Paragraph("Open-source &lt;4B model for grounded, cited academic answers", cell_b)],
        [Paragraph("Embeddings", cell_b), Paragraph("<b>Sentence Transformers</b>", cell_b), Paragraph("Local all-MiniLM-L6-v2 CPU embeddings (L2-normalized)", cell_b)],
        [Paragraph("Vector Search", cell_b), Paragraph("<b>FAISS</b> (IndexFlatIP)", cell_b), Paragraph("Fast local cosine similarity retrieval with index persistence", cell_b)],
        [Paragraph("PDF Extraction", cell_b), Paragraph("<b>PyMuPDF</b> (fitz)", cell_b), Paragraph("Page-by-page extraction preserving original PDF page numbers", cell_b)],
        [Paragraph("Frontend UI", cell_b), Paragraph("<b>Streamlit</b> + Plotly", cell_b), Paragraph("6-page interactive dashboard, chat, source viewer &amp; eval charts", cell_b)],
        [Paragraph("Data &amp; Reports", cell_b), Paragraph("<b>Pandas, OpenPyXL</b>", cell_b), Paragraph("Excel workbooks with live formulas for eval &amp; 25-university dataset", cell_b)],
        [Paragraph("Telemetry &amp; PDF", cell_b), Paragraph("<b>Psutil, ReportLab, Matplotlib</b>", cell_b), Paragraph("RAM/latency tracking, comparison charts, failure &amp; summary PDFs", cell_b)],
    ]
    t_tools = Table(tools_data, colWidths=[1.3 * inch, 1.85 * inch, 3.9 * inch])
    t_tools.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_col),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_tools)

    # --- SECTION B: TIME SPENT ---
    story.append(Paragraph("B. Realistic Development Time Breakdown", h2_st))
    time_data = [
        [Paragraph("Workstream", cell_h), Paragraph("Key Deliverables", cell_h), Paragraph("Est. Hours", cell_h)],
        [Paragraph("1. Setup &amp; Environment", cell_b), Paragraph("Python 3.12 venv, dependencies, Ollama + local model setup, AICTE PDF", cell_b), Paragraph("1.5 h", cell_b)],
        [Paragraph("2. Core RAG Pipeline", cell_b), Paragraph("PyMuPDF, token chunker, embeddings, FAISS, retriever gate, Ollama client", cell_b), Paragraph("3.5 h", cell_b)],
        [Paragraph("3. Streamlit App &amp; Tests", cell_b), Paragraph("6-page institutional UI, Source Viewer, Evaluation Dashboard, pytest suite", cell_b), Paragraph("2.5 h", cell_b)],
        [Paragraph("4. Part B Evaluation", cell_b), Paragraph("25 PDF-verified Qs, baseline (500) &amp; improved (800) runs, failure PDF", cell_b), Paragraph("3.0 h", cell_b)],
        [Paragraph("5. Part C Univ. Research", cell_b), Paragraph("25 UGC State Private Univs, 7-sheet Excel with live formulas, 4 charts", cell_b), Paragraph("3.5 h", cell_b)],
        [Paragraph("6. Part D Pitch &amp; Docs", cell_b), Paragraph("3-min script, checklist, one-page note, README &amp; final QA", cell_b), Paragraph("1.5 h", cell_b)],
        [Paragraph("<b>Total</b>", cell_b), Paragraph("<b>End-to-end build, real evaluation, research &amp; documentation</b>", cell_b), Paragraph("<b>~15.5 h</b>", cell_b)],
    ]
    t_time = Table(time_data, colWidths=[1.75 * inch, 4.4 * inch, 0.9 * inch])
    t_time.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E0F2FE")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_col),
        ("ALIGN", (2, 0), (2, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_time)

    # --- SECTION C: WEEK ONE PLAN ---
    story.append(Paragraph("C. What I Would Build in Week One at Reducate.ai", h2_st))
    story.append(Paragraph(
        "The items below are <b>proposed next steps</b> — not yet implemented in the current single-document prototype:",
        body_st,
    ))
    story.append(Spacer(1, 3))
    w1_data = [
        [Paragraph("Day", cell_h), Paragraph("Planned Engineering Improvement", cell_h), Paragraph("Institutional Impact", cell_h)],
        [Paragraph("<b>Day 1</b>", cell_b), Paragraph("Multi-document academic knowledge base (document selector, tags, per-doc &amp; cross-doc filtering)", cell_b), Paragraph("Indexes syllabus + exam handbook + circulars together", cell_b)],
        [Paragraph("<b>Day 2</b>", cell_b), Paragraph("Hybrid retrieval (BM25 + FAISS dense search) &amp; lightweight cross-encoder reranking", cell_b), Paragraph("Improves exact course-code, credit &amp; table lookup accuracy", cell_b)],
        [Paragraph("<b>Day 3</b>", cell_b), Paragraph("Layout-aware PDF table extraction &amp; inline citation verifier checking claim-to-passage overlap", cell_b), Paragraph("Reduces citation errors &amp; missed structured syllabus rows", cell_b)],
        [Paragraph("<b>Day 4</b>", cell_b), Paragraph("Student &amp; faculty academic FAQ search + university document lifecycle manager (versioning/diffs)", cell_b), Paragraph("Cuts repetitive admin queries when regulations update", cell_b)],
        [Paragraph("<b>Day 5</b>", cell_b), Paragraph("Role-based access control (RBAC) design + continuous evaluation &amp; monitoring dashboard", cell_b), Paragraph("Separates student vs. faculty docs; tracks latency &amp; drift", cell_b)],
    ]
    t_w1 = Table(w1_data, colWidths=[0.65 * inch, 4.15 * inch, 2.25 * inch])
    t_w1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_col),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_w1)

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.6, color=border_col, spaceAfter=4))
    story.append(Paragraph(
        "<b>Key Principle &amp; Limitation Note:</b> All RAG inference runs strictly on-device with zero paid/cloud LLM APIs. "
        "On-device deployment substantially improves data control and eliminates per-token fees, though real institutional security "
        "still requires OS hardening, disk encryption, and access controls.",
        ParagraphStyle("Foot", parent=styles["Normal"], fontSize=7.8, leading=10.5, textColor=muted),
    ))

    doc.build(story)
    print(f"Saved one-page project note: {OUT_PDF}")


if __name__ == "__main__":
    build_one_page_note()
