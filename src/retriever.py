"""
Semantic retriever combining local embeddings, FAISS vector search,
and relevance threshold checking to reduce hallucinations.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List

from src.config import DEFAULT_RELEVANCE_THRESHOLD, DEFAULT_TOP_K
from src.embeddings import LocalEmbeddingModel
from src.vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Single retrieved passage paired with cosine similarity score."""
    score: float
    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    token_count: int
    embedding_id: int
    above_threshold: bool


@dataclass
class RetrievalResult:
    """Complete retrieval output for a query."""
    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    passed_threshold: bool = False
    max_score: float = 0.0
    threshold_used: float = DEFAULT_RELEVANCE_THRESHOLD
    retrieval_time_sec: float = 0.0

    @property
    def page_numbers(self) -> List[int]:
        """Unique original PDF page numbers present in retrieved chunks, sorted."""
        return sorted({c.page_number for c in self.chunks})

    @property
    def qualifying_chunks(self) -> List[RetrievedChunk]:
        """Chunks that individually meet the relevance threshold."""
        return [c for c in self.chunks if c.above_threshold]


class SemanticRetriever:
    """Retrieves relevant document passages using cosine similarity and a relevance gate."""

    def __init__(
        self,
        embedding_model: LocalEmbeddingModel,
        vector_store: FAISSVectorStore,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    ) -> RetrievalResult:
        """
        Embed query locally, search FAISS for top_k chunks, and apply relevance threshold.
        """
        clean_query = (query or "").strip()
        if not clean_query:
            return RetrievalResult(
                query=query,
                chunks=[],
                passed_threshold=False,
                max_score=0.0,
                threshold_used=relevance_threshold,
                retrieval_time_sec=0.0,
            )

        t0 = time.perf_counter()
        query_vec = self.embedding_model.embed_query(clean_query)
        raw_hits = self.vector_store.search(query_vec, top_k=top_k)
        elapsed = time.perf_counter() - t0

        retrieved: List[RetrievedChunk] = []
        for score, meta in raw_hits:
            retrieved.append(
                RetrievedChunk(
                    score=round(score, 4),
                    chunk_id=meta.get("chunk_id", ""),
                    document_name=meta.get("document_name", ""),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", -1)),
                    text=meta.get("text", ""),
                    token_count=int(meta.get("token_count", 0)),
                    embedding_id=int(meta.get("embedding_id", -1)),
                    above_threshold=score >= relevance_threshold,
                )
            )

        max_score = max((c.score for c in retrieved), default=0.0)
        passed = max_score >= relevance_threshold

        logger.info(
            "Retrieved %d chunks in %.3fs (max_score=%.4f, threshold=%.2f, passed=%s)",
            len(retrieved),
            elapsed,
            max_score,
            relevance_threshold,
            passed,
        )

        return RetrievalResult(
            query=clean_query,
            chunks=retrieved,
            passed_threshold=passed,
            max_score=max_score,
            threshold_used=relevance_threshold,
            retrieval_time_sec=elapsed,
        )
