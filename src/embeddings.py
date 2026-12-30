"""
Local embedding generation using Sentence Transformers.
Runs completely on-device (default CPU to keep GPU VRAM free for Ollama LLM).
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

from src.config import EMBEDDING_DEVICE, EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)


class LocalEmbeddingModel:
    """Lazy-loading wrapper around SentenceTransformer for local L2-normalized embeddings."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = EMBEDDING_DEVICE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self.load_time_sec: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the SentenceTransformer model lazily."""
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading local embedding model '%s' on %s...", self.model_name, self.device)
        t0 = time.perf_counter()
        # Try local Hugging Face cache first so offline laptops start in ~1-2s without Hub timeouts
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
        except Exception:
            logger.info("Embedding model not found in local cache; downloading once from Hugging Face...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
        self.load_time_sec = time.perf_counter() - t0
        logger.info("Embedding model loaded in %.2fs", self.load_time_sec)

    def embed_texts(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        """
        Encode a list of strings into L2-normalized float32 embeddings.
        Normalized embeddings allow FAISS IndexFlatIP to compute exact cosine similarity.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        self.load()
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user query into shape (1, dim) normalized float32 vector."""
        vec = self.embed_texts([query], batch_size=1, show_progress=False)
        return vec


_SHARED_EMBEDDER: Optional[LocalEmbeddingModel] = None


def get_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    device: str = EMBEDDING_DEVICE,
) -> LocalEmbeddingModel:
    """Return a cached singleton embedding model to avoid loading it twice into RAM."""
    global _SHARED_EMBEDDER
    if (
        _SHARED_EMBEDDER is None
        or _SHARED_EMBEDDER.model_name != model_name
        or _SHARED_EMBEDDER.device != device
    ):
        _SHARED_EMBEDDER = LocalEmbeddingModel(model_name=model_name, device=device)
    return _SHARED_EMBEDDER
