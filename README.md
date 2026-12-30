# CampusMind AI 🎓

> **"Your University's Knowledge, Powered by Private On-Device AI."**

Reducate.ai / Planto.ai — **AI and Data Science Intern Technical Assignment**  
A fully local Retrieval-Augmented Generation (RAG) academic document assistant powered by **Ollama + Qwen2.5-3B-Instruct (<4B parameters)**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS**, **PyMuPDF**, and **Streamlit** — with zero external cloud LLM APIs.

---

## 1. Problem Statement

Universities manage hundreds of pages of academic curricula, examination regulations, handbooks, and policies. Relying on public cloud LLM APIs introduces three major barriers:
1. **Data Governance:** Internal documents and student queries leave campus control.
2. **Recurring Costs:** Per-token API pricing scales poorly across thousands of students.
3. **Hallucinations:** General-purpose LLMs confidently invent credits, rules, and dates not present in official PDFs.

## 2. Objectives

- **Part A:** Build a working, private, on-device RAG assistant (**CampusMind AI**) capable of indexing 40+ page PDFs and delivering citation-backed answers with explicit refusal handling.
- **Part B:** Benchmark the assistant on 25 PDF-verified questions (10 Easy, 10 Hard, 5 Out-of-document), execute a controlled chunk-size experiment (`500` → `800` tokens, overlap fixed at `100`), measure latency/RAM via `psutil`, and diagnose the 3 worst failures.
- **Part C:** Research and rank 25 genuine UGC-recognized **State Private Universities** in India (distinct from Deemed-to-be Universities) across 6 weighted dimensions using verifiable public sources.
- **Part D:** Prepare a 3-minute Vice Chancellor / CTO product pitch script, recording checklist, and one-page project note (`tools_time_week1.pdf`).

## 3. Key Features

- **100% On-Device Inference:** No OpenAI, Gemini, Groq, or paid cloud LLM/embedding APIs.
- **Strict `<4B` Model Guardrail:** Prefers `qwen2.5:3b-instruct` with verified `<4B` local fallbacks.
- **Page-Level Provenance:** Preserves exact original 1-indexed PDF page numbers across extraction, chunking, indexing, retrieval, and citations.
- **Hallucination Prevention:** Cosine similarity relevance gate + strict context-only system prompt + explicit refusal UI.
- **Interactive 6-Page Dashboard:** Dashboard, Document Management, AI Chat Assistant, Source Viewer, Evaluation Dashboard, and About.
- **Reproducible Evaluation Harness:** Exports Excel workbooks, charts, and a PDF failure-analysis report.

## 4. Architecture Diagram

```mermaid
flowchart LR
    A["Academic PDF (40+ pages)"] --> B["PyMuPDF Extraction\n(Page # Preserved)"]
    B --> C["Text Cleaning &\nToken Chunking (500/100)"]
    C --> D["all-MiniLM-L6-v2\nLocal CPU Embeddings"]
    D --> E["FAISS IndexFlatIP\n(Cosine Similarity)"]
    U["User Question"] --> Q["Query Embedding"]
    Q --> E
    E --> G{"Relevance Gate\n(score >= threshold?)"}
    G -- No --> R["Explicit Refusal\n(No Hallucination)"]
    G -- Yes --> L["Local Ollama LLM\n(Qwen2.5-3B-Instruct)"]
    L --> O["Cited Answer + Raw\nSupporting Passages"]
```

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Local LLM Runtime | Ollama (`http://127.0.0.1:11434`) |
| Primary LLM | `qwen2.5:3b-instruct` (<4B parameters) |
| Local Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, CPU) |
| Vector Search | `faiss-cpu` (`IndexFlatIP` on L2-normalized vectors) |
| PDF Processing | `PyMuPDF` (`fitz`) |
| Frontend | `Streamlit` + `Plotly` |
| Data Science & Reporting | `Pandas`, `NumPy`, `Scikit-learn`, `Matplotlib`, `OpenPyXL`, `ReportLab` |
| Telemetry & Testing | `psutil`, `pytest` |

## 6. Repository Structure

```text
CampusMind_AI/
├── app.py                        # Streamlit 6-page web application
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── .gitignore                    # Excludes venv, indexes, models, temp files
├── src/
│   ├── config.py                 # Paths, hyperparameters, prompts, thresholds
│   ├── pdf_processor.py          # PyMuPDF extraction & page preservation
│   ├── chunking.py               # Configurable token-window chunker
│   ├── embeddings.py             # Lazy-loaded local SentenceTransformer
│   ├── vector_store.py           # Persistent FAISS IndexFlatIP store
│   ├── retriever.py              # Semantic retrieval & relevance threshold gate
│   ├── llm.py                    # Strict localhost Ollama client (<4B check)
│   ├── rag_pipeline.py           # End-to-end orchestration & citation checks
│   ├── metrics.py                # psutil RAM telemetry & evaluation formulas
│   └── evaluation.py             # Automated 25-question evaluator -> Excel
├── scripts/
│   ├── inspect_pdf.py            # PDF page count & preview helper
│   ├── run_experiments.py        # Runs chunk 500 vs 800 + charts + failure PDF
│   └── generate_tools_note.py    # Builds reports/tools_time_week1.pdf
├── data/
│   ├── curriculum.pdf            # Official AICTE B.Tech AI & DS Model Curriculum
│   └── university_sources/
├── vector_store/                 # Persisted local FAISS index (gitignored)
├── evaluation/
│   ├── evaluation_questions.xlsx # 25 PDF-verified questions (10E / 10H / 5 OOD)
│   ├── baseline_results.xlsx     # Chunk 500, overlap 100 results
│   ├── improved_results.xlsx     # Chunk 800, overlap 100 results
│   └── failure_analysis.pdf      # 3 worst failures root-cause report
├── university_research/
│   ├── university_research.py    # Builds Excel workbook & 4-panel chart
│   ├── university_scoring.xlsx   # 7-sheet workbook with live Excel formulas
│   └── methodology.md            # Documented 1-5 rubric & legal distinctions
├── reports/
│   ├── performance_comparison.png
│   ├── university_ranking.png
│   ├── pitch_script.md           # 3-minute script + recording checklist
│   └── tools_time_week1.pdf      # One-page project note
└── tests/
    ├── test_pdf_processor.py
    ├── test_chunking.py
    ├── test_retriever.py
    └── test_rag_pipeline.py
```

## 7. Quick Start (Run in Under 10 Minutes with Pre-Downloaded Model)

### Step 1 — Install Ollama (One-Time)
Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).

### Step 2 — Pull the Local `<4B` Model (One-Time)
```powershell
ollama serve
# In a second terminal:
ollama pull qwen2.5:3b-instruct
```
*(Fallback options if needed — all under 4B parameters: `qwen2.5:3b`, `llama3.2:3b`, `phi3.5:3.8b`, `gemma2:2b`.)*

### Step 3 — Create Python Environment & Install Packages
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4 — Launch CampusMind AI
```powershell
streamlit run app.py
```
Open the local URL displayed in your terminal (typically `http://localhost:8501`).

### Step 5 — Upload or Use the Default PDF
1. Open **📄 Document Management** in the sidebar.
2. Either keep **Use bundled default curriculum PDF (`data/curriculum.pdf`)** checked, or upload any **40+ page PDF**.
3. Click **⚡ Extract & Build FAISS Index**.
4. Switch to **💬 AI Chat Assistant** and ask questions — inspect exact passages in **🔍 Source Viewer**.

## 8. Running Tests

```powershell
pytest -v
```

## 9. Reproducing Part B Evaluations (Baseline vs. Improved)

Ensure Ollama is running locally with `qwen2.5:3b-instruct` (or configured `<4B` model), then run:

```powershell
python scripts/run_experiments.py
```

This runs **exactly one changed variable**:
- **Baseline:** `chunk_size=500`, `chunk_overlap=100`, `top_k=4` → `evaluation/baseline_results.xlsx`
- **Improved:** `chunk_size=800`, `chunk_overlap=100`, `top_k=4` → `evaluation/improved_results.xlsx`
- Outputs `reports/performance_comparison.png`, `evaluation/comparison_summary.json`, and `evaluation/failure_analysis.pdf`.

### Measured Results (`qwen2.5:3b-instruct`, 3.1B params, NVIDIA GTX 1650 + `all-MiniLM-L6-v2` CPU)

| Metric | Before (Chunk 500) | After (Chunk 800) | Difference |
|---|---:|---:|---:|
| Overall Accuracy (%) | **68.0%** (17.0/25) | **70.0%** (17.5/25) | **+2.0%** |
| Answerable Accuracy (%) | **60.0%** (12.0/20) | **62.5%** (12.5/20) | **+2.5%** |
| Easy Accuracy (%) | **75.0%** | **80.0%** | **+5.0%** |
| Hard Accuracy (%) | **45.0%** | **45.0%** | **0.0%** |
| Hallucination Rate (OOD, n=5) | **0.0%** (0/5) | **0.0%** (0/5) | **0.0%** |
| Avg Response Time (s) | **11.32 s** | **2.72 s** | **-8.60 s*** |
| Peak Process + Ollama Host RAM (MB) | **695.7 MB** | **255.3 MB** | **-440.4 MB*** |
| Indexed Chunks (157-page PDF) | **161** | **157** | **-4 chunks** |

*\*Scientific note:* AICTE's syllabus PDF averages **238.7 tokens/page**, so only 4 pages (`66, 78, 147, 148`) exceeded 500 tokens. The small accuracy improvement (+0.5 pt on Q06) is modest, while the large latency and host-RSS drop between runs reflects warm GPU VRAM offload / OS cache stabilization during the second run rather than chunk size alone.

## 10. Reproducing Part C University Research

```powershell
python university_research/university_research.py
```
See [`university_research/methodology.md`](university_research/methodology.md) for the exact 1–5 scoring rubric, weights (20/20/20/15/15/10), missing-data policy, and legal distinction between **State Private Universities** and **Deemed-to-be Universities**.

*Disclaimer: The university ranking is an internal research-based AI-campus fit score, not an official national ranking.*

## 11. Screenshots

*(Add local screenshots captured during your 3-minute screen recording: `docs/dashboard.png`, `docs/chat_citations.png`, `docs/refusal_guardrail.png`, `docs/evaluation.png`.)*

## 12. Limitations

- Small `<4B` local LLMs are slower on CPU and less capable at complex multi-hop reasoning than large cloud models.
- Scanned image-only PDFs require OCR preprocessing before extraction.
- On-device AI significantly improves data control, but does not guarantee absolute security on its own — OS hardening, disk encryption, and role-based access controls remain essential.
- Automated keyword-based evaluation grading is auditable and consistent, though borderline paraphrased answers benefit from human review.

## 13. Future Improvements

- Multi-document academic repository with per-document and cross-document search.
- Hybrid BM25 + FAISS dense retrieval with cross-encoder reranking.
- Layout-aware PDF table parsing for curriculum credit matrices.
- Role-based access control (RBAC) separating student and faculty collections.
- Continuous monitoring dashboard tracking latency, refusal rate, and citation precision.
