"""
End-to-end Retrieval-Augmented Generation (RAG) pipeline for CampusMind AI.
Connects PDF extraction -> chunking -> local embeddings -> FAISS -> threshold gate -> Ollama LLM.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from src.chunking import TextChunk, chunk_document_pages
from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    MIN_PDF_PAGES,
    OLLAMA_BASE_URL,
    PRIMARY_LLM_MODEL,
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    VECTOR_STORE_DIR,
)
from src.embeddings import get_embedding_model
from src.llm import LocalOllamaClient
from src.metrics import get_process_memory_mb, get_system_memory_info
from src.pdf_processor import DocumentExtractionResult, extract_pdf_pages
from src.retriever import RetrievalResult, RetrievedChunk, SemanticRetriever
from src.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

# Patterns that signal the LLM properly refused to answer from missing context
_REFUSAL_PATTERNS = [
    r"cannot find (?:the )?answer",
    r"not (?:found|mentioned|available|provided|specified|present|covered) in the (?:uploaded |supplied |provided )?(?:document|context|text|pdf|curriculum)",
    r"context does not (?:contain|provide|mention|include|specify)",
    r"does not contain sufficient (?:evidence|information)",
    r"insufficient (?:evidence|information) in the (?:document|context)",
    r"no (?:information|mention|details|data) (?:about|regarding|on|for) .+ in the (?:document|context)",
    r"unable to find",
    r"not explicitly stated in the (?:document|context)",
    r"cannot be answered (?:using|from) the (?:uploaded |provided )?document",
]


def is_refusal_answer(text: str) -> bool:
    """Detect whether the generated answer explicitly indicates missing document evidence."""
    low = (text or "").lower()
    return any(re.search(pat, low) for pat in _REFUSAL_PATTERNS)


def extract_cited_pages(text: str) -> List[int]:
    """Extract cited PDF page numbers like [Page 12], Page 5, pp. 3-4 from answer text."""
    pages = set()
    # Match "Page 12", "page 12", "p. 12"
    for m in re.finditer(r"(?:\bpages?|\bp\.)\s*(\d{1,4})(?:\s*[-–]\s*(\d{1,4}))?", text or "", re.I):
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else start
        if 1 <= start <= 2000 and 1 <= end <= 2000 and end >= start and (end - start) <= 20:
            for p in range(start, end + 1):
                pages.add(p)
    return sorted(pages)


@dataclass
class RAGResponse:
    """Structured result returned for every user question."""
    question: str
    answer: str
    supported: bool
    refused: bool
    refusal_reason: Optional[str]
    model_used: str
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    retrieved_pages: List[int] = field(default_factory=list)
    cited_pages: List[int] = field(default_factory=list)
    verified_cited_pages: List[int] = field(default_factory=list)
    max_similarity_score: float = 0.0
    threshold_used: float = DEFAULT_RELEVANCE_THRESHOLD
    retrieval_time_sec: float = 0.0
    generation_time_sec: float = 0.0
    total_time_sec: float = 0.0
    llm_load_time_sec: float = 0.0
    tokens_per_sec: float = 0.0
    process_ram_mb: float = 0.0
    system_ram_used_pct: float = 0.0
    error: Optional[str] = None


def build_rag_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Format retrieved passages with explicit page headers for strict citation grounding."""
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- SOURCE PASSAGE {i} | Page {chunk.page_number} | Relevance: {chunk.score:.3f} ---\n"
            f"{chunk.text}"
        )
    context_str = "\n\n".join(context_blocks)
    return (
        "DOCUMENT CONTEXT:\n"
        f"{context_str}\n\n"
        "INSTRUCTIONS:\n"
        "- Answer the QUESTION using ONLY the DOCUMENT CONTEXT above.\n"
        "- Cite the exact supporting page number(s) in brackets, e.g., [Page 12].\n"
        "- If the context does not contain enough evidence to answer accurately, respond strictly with:\n"
        '  "I cannot find the answer to this question in the uploaded document."\n'
        "- Keep the answer concise, accurate, and clearly structured.\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )


class CampusMindRAGPipeline:
    """Complete on-device RAG assistant pipeline."""

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        embedding_device: str = EMBEDDING_DEVICE,
        llm_model_name: str = PRIMARY_LLM_MODEL,
        ollama_base_url: str = OLLAMA_BASE_URL,
        vector_store_dir: str | Path = VECTOR_STORE_DIR,
        auto_load_index: bool = True,
    ) -> None:
        self.embedding_model = get_embedding_model(embedding_model_name, embedding_device)
        self.vector_store = FAISSVectorStore(store_dir=vector_store_dir)
        self.llm_client = LocalOllamaClient(base_url=ollama_base_url, model_name=llm_model_name)
        self.retriever = SemanticRetriever(self.embedding_model, self.vector_store)

        if auto_load_index:
            self.vector_store.load()

    @property
    def is_indexed(self) -> bool:
        return self.vector_store.is_ready

    def get_index_stats(self) -> dict:
        """Return metadata summary of the currently loaded vector store."""
        if not self.is_indexed:
            return {
                "indexed": False,
                "document_name": None,
                "total_pages": 0,
                "non_empty_pages": 0,
                "total_chunks": 0,
                "chunk_size": None,
                "chunk_overlap": None,
                "embedding_model": self.embedding_model.model_name,
            }
        cfg = self.vector_store.config
        return {
            "indexed": True,
            "document_name": cfg.get("document_name"),
            "total_pages": cfg.get("total_pages", 0),
            "non_empty_pages": cfg.get("non_empty_pages", 0),
            "total_chunks": self.vector_store.total_vectors,
            "chunk_size": cfg.get("chunk_size"),
            "chunk_overlap": cfg.get("chunk_overlap"),
            "embedding_model": cfg.get("embedding_model", self.embedding_model.model_name),
            "total_words": cfg.get("total_words", 0),
            "index_build_time_sec": cfg.get("index_build_time_sec", 0.0),
        }

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        document_name: Optional[str] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_pages: Optional[int] = MIN_PDF_PAGES,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        """
        Full ingestion workflow: extract PDF -> clean -> chunk -> embed -> build & save FAISS index.
        """
        t_start = time.perf_counter()

        def _notify(msg: str, pct: float) -> None:
            if progress_callback:
                progress_callback(msg, pct)

        _notify("Extracting text and preserving page numbers...", 0.1)
        extraction: DocumentExtractionResult = extract_pdf_pages(
            pdf_path=pdf_path,
            document_name=document_name,
            min_pages=min_pages,
        )

        _notify(
            f"Chunking {extraction.non_empty_pages} pages (size={chunk_size}, overlap={chunk_overlap})...",
            0.3,
        )
        chunks: List[TextChunk] = chunk_document_pages(
            pages=extraction.pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise ValueError(
                "No extractable text found in the PDF. Scanned image-only PDFs require OCR."
            )

        _notify(f"Generating local embeddings for {len(chunks)} chunks...", 0.5)
        texts = [c.text for c in chunks]
        embeddings = self.embedding_model.embed_texts(texts, batch_size=32, show_progress=False)

        _notify("Building and persisting FAISS vector index...", 0.85)
        build_time = round(time.perf_counter() - t_start, 2)
        config = {
            "document_name": extraction.document_name,
            "file_path": extraction.file_path,
            "total_pages": extraction.total_pages,
            "non_empty_pages": extraction.non_empty_pages,
            "total_words": extraction.total_words,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_model": self.embedding_model.model_name,
            "index_build_time_sec": build_time,
        }
        self.vector_store.build(chunks=chunks, embeddings=embeddings, config=config)
        self.vector_store.save()

        _notify("Indexing complete.", 1.0)
        return self.get_index_stats()

    def clear_index(self) -> None:
        self.vector_store.clear()

    def answer(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        temperature: float = DEFAULT_TEMPERATURE,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
        model_override: Optional[str] = None,
    ) -> RAGResponse:
        """
        Answer a user question strictly grounded in the indexed document.
        """
        t_total_start = time.perf_counter()

        if not self.is_indexed:
            return RAGResponse(
                question=question,
                answer="No document is currently indexed. Please upload and process a PDF first.",
                supported=False,
                refused=True,
                refusal_reason="no_index",
                model_used="none",
                error="Vector index is empty.",
            )

        # Step 1: Retrieve top-k chunks and check relevance gate
        retrieval: RetrievalResult = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
        )

        proc_ram = get_process_memory_mb()
        sys_mem = get_system_memory_info()

        # Hard hallucination gate: refuse immediately if best passage is below threshold
        if not retrieval.passed_threshold or not retrieval.chunks:
            total_sec = time.perf_counter() - t_total_start
            return RAGResponse(
                question=question,
                answer=REFUSAL_MESSAGE,
                supported=False,
                refused=True,
                refusal_reason=(
                    f"Best cosine similarity ({retrieval.max_score:.3f}) "
                    f"is below threshold ({relevance_threshold:.2f})."
                ),
                model_used="threshold_gate",
                retrieved_chunks=retrieval.chunks,
                retrieved_pages=retrieval.page_numbers,
                cited_pages=[],
                verified_cited_pages=[],
                max_similarity_score=retrieval.max_score,
                threshold_used=relevance_threshold,
                retrieval_time_sec=round(retrieval.retrieval_time_sec, 4),
                generation_time_sec=0.0,
                total_time_sec=round(total_sec, 4),
                process_ram_mb=round(proc_ram, 1),
                system_ram_used_pct=sys_mem["percent"],
            )

        # Step 2: Check local Ollama model availability (never fall back to cloud)
        if model_override:
            chosen_model = model_override
        else:
            chosen_model, err = self.llm_client.resolve_best_local_model()
            if not chosen_model:
                total_sec = time.perf_counter() - t_total_start
                return RAGResponse(
                    question=question,
                    answer=f"Local LLM unavailable: {err}",
                    supported=False,
                    refused=True,
                    refusal_reason="llm_unavailable",
                    model_used="unavailable",
                    retrieved_chunks=retrieval.chunks,
                    retrieved_pages=retrieval.page_numbers,
                    max_similarity_score=retrieval.max_score,
                    threshold_used=relevance_threshold,
                    retrieval_time_sec=round(retrieval.retrieval_time_sec, 4),
                    total_time_sec=round(total_sec, 4),
                    process_ram_mb=round(proc_ram, 1),
                    system_ram_used_pct=sys_mem["percent"],
                    error=err,
                )

        # Step 3: Build strict grounded prompt and invoke local Ollama
        prompt = build_rag_prompt(question=question, chunks=retrieval.chunks)
        try:
            gen = self.llm_client.generate(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                model_name=chosen_model,
                temperature=temperature,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
        except Exception as exc:
            total_sec = time.perf_counter() - t_total_start
            logger.error("Local Ollama generation failed: %s", exc)
            return RAGResponse(
                question=question,
                answer=f"Error communicating with local Ollama server: {exc}",
                supported=False,
                refused=True,
                refusal_reason="llm_error",
                model_used=chosen_model,
                retrieved_chunks=retrieval.chunks,
                retrieved_pages=retrieval.page_numbers,
                max_similarity_score=retrieval.max_score,
                threshold_used=relevance_threshold,
                retrieval_time_sec=round(retrieval.retrieval_time_sec, 4),
                total_time_sec=round(total_sec, 4),
                process_ram_mb=round(proc_ram, 1),
                system_ram_used_pct=sys_mem["percent"],
                error=str(exc),
            )

        # Step 4: Verify refusal status and source page citations
        refused = is_refusal_answer(gen.text)
        cited = extract_cited_pages(gen.text)
        verified = [p for p in cited if p in retrieval.page_numbers]

        proc_ram_after = get_process_memory_mb()
        sys_mem_after = get_system_memory_info()
        total_sec = time.perf_counter() - t_total_start

        return RAGResponse(
            question=question,
            answer=gen.text,
            supported=not refused,
            refused=refused,
            refusal_reason="insufficient_context_in_llm" if refused else None,
            model_used=gen.model,
            retrieved_chunks=retrieval.chunks,
            retrieved_pages=retrieval.page_numbers,
            cited_pages=cited,
            verified_cited_pages=verified,
            max_similarity_score=retrieval.max_score,
            threshold_used=relevance_threshold,
            retrieval_time_sec=round(retrieval.retrieval_time_sec, 4),
            generation_time_sec=round(gen.total_time_sec, 4),
            total_time_sec=round(total_sec, 4),
            llm_load_time_sec=round(gen.load_duration_sec, 4),
            tokens_per_sec=gen.tokens_per_sec,
            process_ram_mb=round(proc_ram_after, 1),
            system_ram_used_pct=sys_mem_after["percent"],
        )
