"""
CampusMind AI — On-Device Academic Document Assistant
Tagline: "Your University's Knowledge, Powered by Private On-Device AI."

Streamlit web interface connecting a local PDF -> FAISS -> Ollama (<4B) RAG pipeline.
No cloud LLM APIs. No paid embedding APIs. Everything executes locally.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    APP_NAME,
    APP_TAGLINE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    EVALUATION_DIR,
    MIN_PDF_PAGES,
    OLLAMA_BASE_URL,
    PRIMARY_LLM_MODEL,
)
from src.metrics import get_process_memory_mb, get_system_memory_info
from src.pdf_processor import get_pdf_info
from src.rag_pipeline import CampusMindRAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(
    page_title=f"{APP_NAME} — Private On-Device AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Institutional CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Typography & Layout */
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .cm-hero {
        background: linear-gradient(135deg, #0F2544 0%, #1B4272 58%, #0E6B7B 100%);
        color: #FFFFFF;
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 37, 68, 0.16);
    }
    .cm-hero h1 { margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; color: #FFFFFF; }
    .cm-hero p { margin: 0.45rem 0 0 0; font-size: 1.05rem; color: #DCE9F5; }
    .cm-badge {
        display: inline-block;
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.28);
        color: #FFFFFF;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-top: 0.75rem;
        margin-right: 0.4rem;
    }
    .cm-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .cm-kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }
    .cm-kpi-value { font-size: 1.55rem; font-weight: 700; color: #0F2544; margin-top: 0.2rem; }
    .cm-kpi-sub { font-size: 0.8rem; color: #475569; margin-top: 0.15rem; }
    .cm-page-pill {
        display: inline-block;
        background: #E0F2FE;
        color: #0369A1;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.18rem 0.58rem;
        border-radius: 6px;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .cm-status-ok {
        display: inline-block; background: #DCFCE7; color: #166534;
        padding: 0.2rem 0.6rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem;
    }
    .cm-status-warn {
        display: inline-block; background: #FEF3C7; color: #92400E;
        padding: 0.2rem 0.6rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem;
    }
    .cm-status-err {
        display: inline-block; background: #FEE2E2; color: #991B1B;
        padding: 0.2rem 0.6rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem;
    }
    .cm-passage {
        background: #F8FAFC;
        border-left: 4px solid #0E6B7B;
        border-radius: 0 8px 8px 0;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
        font-size: 0.9rem;
        color: #1E293B;
        white-space: pre-wrap;
    }
    .cm-refusal {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        color: #78350F;
        font-size: 0.92rem;
    }
    .cm-answer-meta {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pipeline & Session State Initialization
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline() -> CampusMindRAGPipeline:
    """Create a cached singleton RAG pipeline (lazy-loads embedding model on demand)."""
    return CampusMindRAGPipeline(auto_load_index=True)


def init_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = DEFAULT_CHUNK_SIZE
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = DEFAULT_CHUNK_OVERLAP
    if "top_k" not in st.session_state:
        st.session_state.top_k = DEFAULT_TOP_K
    if "relevance_threshold" not in st.session_state:
        st.session_state.relevance_threshold = DEFAULT_RELEVANCE_THRESHOLD
    if "temperature" not in st.session_state:
        st.session_state.temperature = DEFAULT_TEMPERATURE


init_state()
pipeline = get_pipeline()
ollama_status = pipeline.llm_client.check_status()
chosen_model, model_warning = pipeline.llm_client.resolve_best_local_model()
index_stats = pipeline.get_index_stats()
sys_mem = get_system_memory_info()


# ---------------------------------------------------------------------------
# Sidebar Navigation & Live Status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🎓 {APP_NAME}")
    st.caption("100% On-Device • Zero Cloud APIs")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📄 Document Management",
            "💬 AI Chat Assistant",
            "🔍 Source Viewer",
            "📊 Evaluation Dashboard",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**System Health**")
    if ollama_status["ollama_running"]:
        st.markdown('<span class="cm-status-ok">● Ollama Online</span>', unsafe_allow_html=True)
        st.caption(f"Model: `{chosen_model or 'None <4B found'}`")
    else:
        st.markdown('<span class="cm-status-err">● Ollama Offline</span>', unsafe_allow_html=True)
        st.caption("Run `ollama serve` locally")

    if index_stats["indexed"]:
        st.markdown(
            f'<span class="cm-status-ok">● Index Ready ({index_stats["total_chunks"]} chunks)</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Doc: `{index_stats['document_name']}`")
    else:
        st.markdown('<span class="cm-status-warn">● No Document Indexed</span>', unsafe_allow_html=True)

    st.caption(f"RAM: {sys_mem['used_gb']} / {sys_mem['total_gb']} GB ({sys_mem['percent']}%)")

    st.divider()
    with st.expander("⚙️ Retrieval Settings"):
        st.session_state.top_k = st.slider(
            "Top-K Passages", min_value=1, max_value=8, value=int(st.session_state.top_k)
        )
        st.session_state.relevance_threshold = st.slider(
            "Relevance Threshold (Cosine)",
            min_value=0.05,
            max_value=0.75,
            value=float(st.session_state.relevance_threshold),
            step=0.01,
        )
        st.session_state.temperature = st.slider(
            "LLM Temperature",
            min_value=0.0,
            max_value=0.8,
            value=float(st.session_state.temperature),
            step=0.05,
        )


def render_hero(subtitle: Optional[str] = None) -> None:
    st.markdown(
        f"""
        <div class="cm-hero">
            <h1>🎓 {APP_NAME}</h1>
            <p>{subtitle or APP_TAGLINE}</p>
            <span class="cm-badge">Local LLM (&lt;4B)</span>
            <span class="cm-badge">FAISS Vector Search</span>
            <span class="cm-badge">all-MiniLM-L6-v2 Embeddings</span>
            <span class="cm-badge">Page-Level Citations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_excel_summary(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        df = pd.read_excel(path, sheet_name="Summary")
        return dict(zip(df["Metric"].astype(str), df["Value"]))
    except Exception:
        return None


def load_excel_results(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_excel(path, sheet_name="Results")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "🏠 Dashboard":
    render_hero()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status_text = "Online" if ollama_status["ollama_running"] else "Offline"
        sub_text = ollama_status["base_url"]
        st.markdown(
            f'<div class="cm-card"><div class="cm-kpi-label">Ollama Status</div>'
            f'<div class="cm-kpi-value">{status_text}</div>'
            f'<div class="cm-kpi-sub">{sub_text}</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        model_display = chosen_model or "Not Ready"
        param_info = "Verified <4B local LLM" if chosen_model else f"Target: {PRIMARY_LLM_MODEL}"
        st.markdown(
            f'<div class="cm-card"><div class="cm-kpi-label">Selected Local LLM</div>'
            f'<div class="cm-kpi-value" style="font-size:1.18rem;word-break:break-word;">{model_display}</div>'
            f'<div class="cm-kpi-sub">{param_info}</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="cm-card"><div class="cm-kpi-label">Indexed Pages</div>'
            f'<div class="cm-kpi-value">{index_stats["total_pages"]}</div>'
            f'<div class="cm-kpi-sub">{index_stats["document_name"] or "No PDF uploaded yet"}</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="cm-card"><div class="cm-kpi-label">Indexed Chunks</div>'
            f'<div class="cm-kpi-value">{index_stats["total_chunks"]}</div>'
            f'<div class="cm-kpi-sub">Size: {index_stats["chunk_size"] or "-"} • Overlap: {index_stats["chunk_overlap"] or "-"}</div></div>',
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Institutional Readiness Overview")
        st.write(
            "**CampusMind AI** demonstrates how universities can deploy a private, "
            "auditable academic assistant on standard campus hardware. Every step — PDF text extraction, "
            "chunking, embedding generation, vector search, and LLM reasoning — executes **locally on-device** "
            "with zero external cloud LLM API calls."
        )
        st.markdown(
            """
            - **Evidence-First Answers:** Every factual claim cites exact original PDF page numbers.
            - **Hallucination Prevention:** Strict context-only prompting combined with a cosine similarity threshold gate refuses out-of-document queries.
            - **Low-Memory Design:** Uses `all-MiniLM-L6-v2` on CPU and a `<4B` parameter Ollama model (`Qwen2.5-3B-Instruct`).
            - **Reproducible Benchmarking:** Built-in 25-question evaluation harness with latency and `psutil` RAM telemetry.
            """
        )

    with right:
        st.subheader("Local Model & Environment")
        if not ollama_status["ollama_running"]:
            st.error(ollama_status["error"])
            st.code(
                "# 1. Install Ollama from https://ollama.com/download\n"
                "# 2. Start Ollama server\n"
                "ollama serve\n"
                f"# 3. Download local <4B model\n"
                f"ollama pull {PRIMARY_LLM_MODEL}",
                language="powershell",
            )
        elif model_warning:
            st.warning(model_warning)
        else:
            st.success(f"Connected to local Ollama. Active model: **{chosen_model}**")

        st.markdown(
            f"""
            | Component | Active Setting |
            |---|---|
            | Embedding Model | `{EMBEDDING_MODEL_NAME}` (local CPU) |
            | Vector Database | `FAISS IndexFlatIP` (cosine) |
            | System RAM | {sys_mem['used_gb']} GB used / {sys_mem['total_gb']} GB total |
            | App Process RAM | {get_process_memory_mb():.1f} MB |
            """
        )

    if not index_stats["indexed"] and DEFAULT_PDF_PATH.exists():
        st.info(
            f"Default curriculum PDF detected at `data/curriculum.pdf`. "
            "Go to **📄 Document Management** to process and index it."
        )


# ---------------------------------------------------------------------------
# PAGE 2: DOCUMENT MANAGEMENT
# ---------------------------------------------------------------------------
elif page == "📄 Document Management":
    render_hero("Upload, inspect, chunk, and index academic PDF documents locally.")

    col_cfg1, col_cfg2 = st.columns([1.2, 1])
    with col_cfg1:
        st.subheader("1. Choose PDF Document")
        uploaded = st.file_uploader(
            "Upload a PDF document (minimum 40 pages recommended)",
            type=["pdf"],
            help="Uploaded PDFs are saved locally inside data/ and never sent to any external server.",
        )

        selected_pdf_path: Optional[Path] = None
        selected_display_name: Optional[str] = None

        if uploaded is not None:
            save_path = DEFAULT_PDF_PATH.parent / uploaded.name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(uploaded.getbuffer())
            selected_pdf_path = save_path
            selected_display_name = uploaded.name
        elif DEFAULT_PDF_PATH.exists():
            st.success(f"Default document available: **{DEFAULT_PDF_PATH.name}**")
            use_default = st.checkbox("Use bundled default curriculum PDF (`data/curriculum.pdf`)", value=True)
            if use_default:
                selected_pdf_path = DEFAULT_PDF_PATH
                selected_display_name = DEFAULT_PDF_PATH.name
        else:
            st.warning(
                "No default curriculum PDF found in `data/curriculum.pdf`. "
                "Please upload a PDF document with at least 40 pages to continue."
            )

        if selected_pdf_path and selected_pdf_path.exists():
            try:
                info = get_pdf_info(selected_pdf_path)
                page_ok = info["total_pages"] >= MIN_PDF_PAGES
                badge = (
                    f'<span class="cm-status-ok">✓ {info["total_pages"]} pages (Meets ≥{MIN_PDF_PAGES} requirement)</span>'
                    if page_ok
                    else f'<span class="cm-status-warn">⚠ {info["total_pages"]} pages (Below {MIN_PDF_PAGES}-page requirement)</span>'
                )
                st.markdown(
                    f"""
                    <div class="cm-card">
                        <strong>{info['document_name']}</strong> &nbsp; ({info['file_size_mb']} MB)<br/>
                        {badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Could not inspect PDF: {exc}")

    with col_cfg2:
        st.subheader("2. Chunking Parameters")
        st.session_state.chunk_size = st.number_input(
            "Chunk Size (approx. tokens)",
            min_value=100,
            max_value=2000,
            value=int(st.session_state.chunk_size),
            step=50,
            help="Baseline = 500 tokens. Experiment = 800 tokens.",
        )
        max_overlap = max(0, int(st.session_state.chunk_size) - 50)
        st.session_state.chunk_overlap = st.number_input(
            "Chunk Overlap (approx. tokens)",
            min_value=0,
            max_value=max_overlap,
            value=min(int(st.session_state.chunk_overlap), max_overlap),
            step=25,
            help="Baseline = 100 tokens.",
        )
        enforce_min = st.checkbox(f"Enforce minimum {MIN_PDF_PAGES} pages", value=True)

        btn_build, btn_clear = st.columns(2)
        with btn_build:
            build_clicked = st.button(
                "⚡ Extract & Build FAISS Index",
                type="primary",
                use_container_width=True,
                disabled=(selected_pdf_path is None),
            )
        with btn_clear:
            clear_clicked = st.button("🗑️ Clear Existing Index", use_container_width=True)

    if clear_clicked:
        pipeline.clear_index()
        st.session_state.chat_history = []
        st.session_state.last_response = None
        st.success("Existing FAISS vector index cleared.")
        st.rerun()

    if build_clicked and selected_pdf_path:
        progress_bar = st.progress(0.0, text="Starting PDF ingestion...")
        status_box = st.empty()

        def _cb(msg: str, pct: float) -> None:
            progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)
            status_box.info(msg)

        try:
            stats = pipeline.ingest_pdf(
                pdf_path=selected_pdf_path,
                document_name=selected_display_name,
                chunk_size=int(st.session_state.chunk_size),
                chunk_overlap=int(st.session_state.chunk_overlap),
                min_pages=MIN_PDF_PAGES if enforce_min else None,
                progress_callback=_cb,
            )
            progress_bar.progress(1.0, text="FAISS index ready!")
            status_box.success(
                f"Indexed **{stats['document_name']}**: {stats['total_pages']} pages → "
                f"**{stats['total_chunks']} chunks** in {stats['index_build_time_sec']}s."
            )
        except Exception as exc:
            progress_bar.empty()
            status_box.error(f"Indexing failed: {exc}")

    st.divider()
    st.subheader("3. Current Index Summary")
    cur_stats = pipeline.get_index_stats()
    if cur_stats["indexed"]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Document", cur_stats["document_name"])
        c2.metric("Total Pages", cur_stats["total_pages"])
        c3.metric("Total Chunks", cur_stats["total_chunks"])
        c4.metric("Chunk / Overlap", f"{cur_stats['chunk_size']} / {cur_stats['chunk_overlap']}")
    else:
        st.info("No document is currently indexed.")


# ---------------------------------------------------------------------------
# PAGE 3: AI CHAT ASSISTANT
# ---------------------------------------------------------------------------
elif page == "💬 AI Chat Assistant":
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.title("💬 AI Chat Assistant")
        st.caption(
            f"Answers strictly grounded in `{index_stats['document_name'] or 'no document loaded'}` "
            f"• Model: `{chosen_model or 'offline'}` • Top-K: {st.session_state.top_k} "
            f"• Threshold: {st.session_state.relevance_threshold:.2f}"
        )
    with top_r:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.last_response = None
            st.rerun()

    if not index_stats["indexed"]:
        st.warning("Please upload and index a PDF in **📄 Document Management** before asking questions.")
    elif not ollama_status["ollama_running"]:
        st.error(
            "Local Ollama server is offline. You can still test retrieval & threshold gating, "
            "or start Ollama with `ollama serve` for full answer generation."
        )

    # Render conversation history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                resp = msg["response"]
                if resp.refused:
                    st.markdown(f'<div class="cm-refusal"><strong>⚠ Information Not Found / Refused</strong><br/>{resp.answer}</div>', unsafe_allow_html=True)
                    if resp.refusal_reason:
                        st.caption(f"Guardrail reason: {resp.refusal_reason}")
                else:
                    st.markdown(resp.answer)
                    if resp.retrieved_pages:
                        pills = "".join(f'<span class="cm-page-pill">Page {p}</span>' for p in resp.retrieved_pages)
                        st.markdown(f"**Retrieved Pages:** {pills}", unsafe_allow_html=True)

                st.markdown(
                    f'<div class="cm-answer-meta">'
                    f'⏱ Total: <b>{resp.total_time_sec:.2f}s</b> '
                    f'(Retrieval: {resp.retrieval_time_sec:.2f}s, LLM: {resp.generation_time_sec:.2f}s) • '
                    f'Max Similarity: <b>{resp.max_similarity_score:.3f}</b> • '
                    f'Model: <code>{resp.model_used}</code> • '
                    f'RAM: {resp.system_ram_used_pct:.1f}%'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if resp.retrieved_chunks:
                    with st.expander(f"📚 Supporting Passages ({len(resp.retrieved_chunks)})"):
                        for ch in resp.retrieved_chunks:
                            st.markdown(
                                f"**Page {ch.page_number}** | Chunk `{ch.chunk_id}` | "
                                f"Cosine Similarity: `{ch.score:.3f}` "
                                f"({'✓ above threshold' if ch.above_threshold else '✗ below threshold'})"
                            )
                            st.markdown(f'<div class="cm-passage">{ch.text[:900]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(msg["content"])

    user_q = st.chat_input("Ask a question about the uploaded curriculum PDF...")
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving passages & generating grounded answer locally..."):
                resp = pipeline.answer(
                    question=user_q,
                    top_k=int(st.session_state.top_k),
                    relevance_threshold=float(st.session_state.relevance_threshold),
                    temperature=float(st.session_state.temperature),
                )
            st.session_state.last_response = resp
            st.session_state.chat_history.append({"role": "assistant", "response": resp})
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 4: SOURCE VIEWER
# ---------------------------------------------------------------------------
elif page == "🔍 Source Viewer":
    render_hero("Inspect exact retrieved document passages and verify page-level citations.")

    assistant_msgs = [m["response"] for m in st.session_state.chat_history if m["role"] == "assistant"]
    if not assistant_msgs:
        st.info("Ask at least one question in **💬 AI Chat Assistant** to inspect its retrieved evidence here.")
    else:
        labels = [f"Q{i+1}: {r.question[:70]}" for i, r in enumerate(assistant_msgs)]
        selected_idx = st.selectbox("Select query to audit", range(len(labels)), index=len(labels) - 1, format_func=lambda i: labels[i])
        resp = assistant_msgs[selected_idx]

        col_a, col_b = st.columns([1, 1.35])
        with col_a:
            st.subheader("Generated AI Answer")
            if resp.refused:
                st.markdown(f'<div class="cm-refusal"><strong>Refused / Unsupported</strong><br/>{resp.answer}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="cm-card">{resp.answer}</div>', unsafe_allow_html=True)

            st.markdown("**Citation Audit**")
            st.write(f"- **Retrieved PDF Pages:** {resp.retrieved_pages or 'None'}")
            st.write(f"- **Cited Pages in Answer:** {resp.cited_pages or 'None detected'}")
            st.write(f"- **Verified Cited Pages (subset of retrieved):** {resp.verified_cited_pages or 'None'}")
            st.write(f"- **Best Cosine Similarity:** `{resp.max_similarity_score:.4f}` (threshold: `{resp.threshold_used:.2f}`)")
            st.write(f"- **Status:** {'Refused (Guardrail Triggered)' if resp.refused else 'Supported Answer'}")

        with col_b:
            st.subheader("Retrieved Source Evidence (Raw PDF Text)")
            for i, ch in enumerate(resp.retrieved_chunks, start=1):
                tag = "PASS" if ch.above_threshold else "BELOW THRESHOLD"
                st.markdown(
                    f"**Evidence #{i}** &nbsp; "
                    f'<span class="cm-page-pill">Original PDF Page {ch.page_number}</span> '
                    f"`{ch.chunk_id}` &nbsp; Score: **{ch.score:.4f}** ({tag})",
                    unsafe_allow_html=True,
                )
                st.progress(min(max(ch.score, 0.0), 1.0))
                st.markdown(f'<div class="cm-passage">{ch.text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 5: EVALUATION DASHBOARD
# ---------------------------------------------------------------------------
elif page == "📊 Evaluation Dashboard":
    render_hero("Measured benchmark results: Baseline (500 tokens) vs. Improved (800 tokens).")

    base_path = EVALUATION_DIR / "baseline_results.xlsx"
    imp_path = EVALUATION_DIR / "improved_results.xlsx"

    base_sum = load_excel_summary(base_path)
    imp_sum = load_excel_summary(imp_path)
    base_df = load_excel_results(base_path)
    imp_df = load_excel_results(imp_path)

    if not base_sum and not imp_sum:
        st.info(
            "Evaluation workbooks not found yet. Run the evaluation suite from the terminal to generate real metrics:\n\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe scripts/run_experiments.py\n"
            "```"
        )
    else:
        active_sum = imp_sum or base_sum
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test Questions", int(active_sum.get("Total Questions", 0)))
        k2.metric("Overall Accuracy", f"{active_sum.get('Overall Accuracy Pct', 0)}%")
        k3.metric("Avg Response Time", f"{active_sum.get('Avg Response Time Sec', 0)}s")
        k4.metric("Peak Total RAM", f"{active_sum.get('Peak Ram Mb', 0)} MB")
        k5.metric("Hallucination Rate", f"{active_sum.get('Hallucination Rate Pct', 0)}%")

        if base_sum and imp_sum:
            st.subheader("Before vs. After Controlled Experiment (Chunk Size: 500 → 800)")
            metrics_map = [
                ("Overall Accuracy (%)", "Overall Accuracy Pct"),
                ("Answerable-Question Accuracy (%)", "Answerable Accuracy Pct"),
                ("Easy Accuracy (%)", "Easy Accuracy Pct"),
                ("Hard Accuracy (%)", "Hard Accuracy Pct"),
                ("Average Response Time (s)", "Avg Response Time Sec"),
                ("Peak RAM Usage (MB)", "Peak Ram Mb"),
                ("Hallucination Rate (%)", "Hallucination Rate Pct"),
                ("Hallucination Count (out of 5)", "Hallucination Count"),
                ("Total Indexed Chunks", "Total Chunks Indexed"),
            ]
            rows = []
            for label, key in metrics_map:
                b_val = float(base_sum.get(key, 0))
                a_val = float(imp_sum.get(key, 0))
                rows.append(
                    {
                        "Metric": label,
                        "Before (Chunk 500)": round(b_val, 2),
                        "After (Chunk 800)": round(a_val, 2),
                        "Difference": round(a_val - b_val, 2),
                    }
                )
            comp_df = pd.DataFrame(rows)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            c_left, c_right = st.columns(2)
            with c_left:
                acc_chart_df = pd.DataFrame(
                    {
                        "Metric": ["Overall", "Answerable", "Easy", "Hard"] * 2,
                        "Score (%)": [
                            float(base_sum.get("Overall Accuracy Pct", 0)),
                            float(base_sum.get("Answerable Accuracy Pct", 0)),
                            float(base_sum.get("Easy Accuracy Pct", 0)),
                            float(base_sum.get("Hard Accuracy Pct", 0)),
                            float(imp_sum.get("Overall Accuracy Pct", 0)),
                            float(imp_sum.get("Answerable Accuracy Pct", 0)),
                            float(imp_sum.get("Easy Accuracy Pct", 0)),
                            float(imp_sum.get("Hard Accuracy Pct", 0)),
                        ],
                        "Experiment": ["Baseline (500)"] * 4 + ["Improved (800)"] * 4,
                    }
                )
                fig_acc = px.bar(
                    acc_chart_df,
                    x="Metric",
                    y="Score (%)",
                    color="Experiment",
                    barmode="group",
                    title="Accuracy Comparison by Question Category",
                    color_discrete_map={"Baseline (500)": "#1B4272", "Improved (800)": "#0E8A9B"},
                )
                fig_acc.update_layout(yaxis_range=[0, 105])
                st.plotly_chart(fig_acc, use_container_width=True)

            with c_right:
                fig_lat = go.Figure(
                    data=[
                        go.Bar(
                            name="Baseline (500)",
                            x=["Avg Response (s)", "Hallucination (%)"],
                            y=[
                                float(base_sum.get("Avg Response Time Sec", 0)),
                                float(base_sum.get("Hallucination Rate Pct", 0)),
                            ],
                            marker_color="#1B4272",
                        ),
                        go.Bar(
                            name="Improved (800)",
                            x=["Avg Response (s)", "Hallucination (%)"],
                            y=[
                                float(imp_sum.get("Avg Response Time Sec", 0)),
                                float(imp_sum.get("Hallucination Rate Pct", 0)),
                            ],
                            marker_color="#0E8A9B",
                        ),
                    ]
                )
                fig_lat.update_layout(barmode="group", title="Latency & Hallucination Comparison")
                st.plotly_chart(fig_lat, use_container_width=True)

        tab_titles = []
        if base_df is not None:
            tab_titles.append("Baseline Results (Chunk 500)")
        if imp_df is not None:
            tab_titles.append("Improved Results (Chunk 800)")
        tabs = st.tabs(tab_titles)
        t_idx = 0
        if base_df is not None:
            with tabs[t_idx]:
                st.dataframe(base_df, use_container_width=True, hide_index=True)
            t_idx += 1
        if imp_df is not None:
            with tabs[t_idx]:
                st.dataframe(imp_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: ABOUT
# ---------------------------------------------------------------------------
elif page == "ℹ️ About":
    render_hero("Architecture, privacy principles, and technology stack behind CampusMind AI.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What is On-Device AI?")
        st.write(
            "On-device AI executes machine learning models directly on institutional hardware "
            "(a faculty laptop, department workstation, or campus server) instead of transmitting "
            "documents and questions to third-party cloud LLM APIs."
        )
        st.subheader("How RAG Works Here")
        st.markdown(
            """
            1. **PyMuPDF Extraction:** Reads every page while preserving original 1-indexed PDF page numbers.
            2. **Configurable Chunking:** Splits pages into overlapping token windows (`500/100` baseline, `800/100` experiment).
            3. **Local Embeddings:** `all-MiniLM-L6-v2` converts text into L2-normalized dense vectors on CPU.
            4. **FAISS Retrieval:** Normalized inner-product search finds top-K passages by exact cosine similarity.
            5. **Relevance Gate:** Low-similarity queries are refused before reaching the LLM.
            6. **Local Ollama LLM:** `Qwen2.5-3B-Instruct` (`<4B` parameters) generates concise, page-cited answers strictly from context.
            """
        )

    with col2:
        st.subheader("Privacy Advantages & Realistic Limitations")
        st.markdown(
            """
            **Advantages:**
            - Academic PDFs, student queries, and vector indexes stay inside the local machine.
            - Eliminates per-token API fees and external network latency once models are downloaded.
            - Provides predictable institutional control over model versions and prompts.

            **Realistic Limitations:**
            - On-device inference does **not** guarantee absolute security (disk encryption, OS hygiene, and access controls still matter).
            - Small `<4B` models are slower and less capable at complex multi-hop reasoning than frontier cloud models.
            - Scanned image-only PDFs require an OCR preprocessing step not included in this baseline.
            """
        )

        st.subheader("Technology Stack")
        st.markdown(
            """
            - **Language:** Python 3.12
            - **Local LLM Runtime:** Ollama (`127.0.0.1:11434`)
            - **Primary LLM:** `Qwen2.5-3B-Instruct` (<4B parameters)
            - **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
            - **Vector Store:** `FAISS` (`IndexFlatIP`)
            - **PDF Engine:** `PyMuPDF` (`fitz`)
            - **Frontend:** `Streamlit` + `Plotly`
            - **Evaluation & Reporting:** `psutil`, `Pandas`, `OpenPyXL`, `Matplotlib`, `ReportLab`
            """
        )
