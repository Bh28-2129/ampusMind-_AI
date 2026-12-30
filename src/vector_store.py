"""
FAISS vector store wrapper using IndexFlatIP over L2-normalized embeddings.
Because vectors are L2-normalized, inner product equals exact cosine similarity.
Persists index + chunk metadata + build configuration to disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.chunking import TextChunk
from src.config import VECTOR_STORE_DIR

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Persistent local FAISS vector index storing document chunks and provenance metadata."""

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.json"

    def __init__(self, store_dir: str | Path = VECTOR_STORE_DIR) -> None:
        self.store_dir = Path(store_dir)
        self.index: Optional[faiss.Index] = None
        self.chunks: List[dict] = []
        self.config: Dict = {}

    @property
    def index_path(self) -> Path:
        return self.store_dir / self.INDEX_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.store_dir / self.METADATA_FILENAME

    @property
    def is_ready(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.chunks) == self.index.ntotal

    @property
    def total_vectors(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def build(
        self,
        chunks: List[TextChunk],
        embeddings: np.ndarray,
        config: Optional[dict] = None,
    ) -> None:
        """Build a fresh FAISS IndexFlatIP from normalized float32 embeddings and chunk list."""
        if not chunks:
            raise ValueError("Cannot build vector store from an empty chunk list.")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Embeddings shape {embeddings.shape} does not match chunk count {len(chunks)}."
            )

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = vecs.shape[1]

        # Ensure L2 normalization for exact cosine similarity via Inner Product
        faiss.normalize_L2(vecs)

        index = faiss.IndexFlatIP(dim)
        index.add(vecs)

        self.index = index
        self.chunks = []
        for i, chunk in enumerate(chunks):
            chunk_dict = chunk.to_dict() if hasattr(chunk, "to_dict") else dict(chunk)
            chunk_dict["embedding_id"] = i
            self.chunks.append(chunk_dict)

        self.config = dict(config or {})
        self.config["embedding_dim"] = int(dim)
        self.config["total_chunks"] = len(self.chunks)

        logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d)", len(self.chunks), dim)

    def save(self) -> None:
        """Persist FAISS index and metadata JSON to store_dir."""
        if self.index is None:
            raise RuntimeError("No FAISS index to save. Call build() first.")

        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

        payload = {
            "config": self.config,
            "chunks": self.chunks,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info("Saved FAISS vector store to %s", self.store_dir)

    def load(self) -> bool:
        """Load persisted FAISS index and metadata if present. Returns True on success."""
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False

        try:
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.config = payload.get("config", {})
            self.chunks = payload.get("chunks", [])
            if self.index.ntotal != len(self.chunks):
                logger.warning(
                    "Index/metadata mismatch (%d vs %d); ignoring persisted store.",
                    self.index.ntotal,
                    len(self.chunks),
                )
                self.index = None
                self.chunks = []
                return False
            logger.info("Loaded FAISS vector store (%d vectors) from %s", self.index.ntotal, self.store_dir)
            return True
        except Exception as exc:
            logger.error("Failed to load vector store from %s: %s", self.store_dir, exc)
            self.index = None
            self.chunks = []
            return False

    def clear(self) -> None:
        """Remove persisted index files and reset in-memory state."""
        self.index = None
        self.chunks = []
        self.config = {}
        for p in (self.index_path, self.metadata_path):
            if p.exists():
                try:
                    p.unlink()
                except OSError as exc:
                    logger.warning("Could not delete %s: %s", p, exc)
        logger.info("Cleared FAISS vector store at %s", self.store_dir)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> List[Tuple[float, dict]]:
        """
        Search top_k most similar chunks for a normalized query vector.
        Returns list of (cosine_similarity_score, chunk_metadata_dict) ordered highest first.
        """
        if not self.is_ready:
            raise RuntimeError("Vector store is empty. Upload and index a PDF first.")

        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        faiss.normalize_L2(q)

        k = min(max(1, top_k), len(self.chunks))
        scores, indices = self.index.search(q, k)

        results: List[Tuple[float, dict]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((float(score), dict(self.chunks[idx])))
        return results
