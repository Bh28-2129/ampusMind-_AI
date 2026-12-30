"""Unit tests for FAISS vector store and semantic retriever threshold gating."""

from pathlib import Path
import numpy as np

from src.chunking import TextChunk
from src.retriever import SemanticRetriever
from src.vector_store import FAISSVectorStore


class DummyEmbeddingModel:
    """Deterministic unit-vector embedder for fast offline unit testing."""

    model_name = "dummy-test-embedder"

    def embed_query(self, query: str) -> np.ndarray:
        if "machine learning" in query.lower():
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        if "quantum" in query.lower():
            return np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
        return np.array([[0.0, 1.0, 0.0]], dtype=np.float32)


def _build_dummy_store(tmp_path: Path) -> FAISSVectorStore:
    chunks = [
        TextChunk("doc_p1_c0", "doc.pdf", 1, 0, "Machine learning fundamentals and regression.", 6, 45, 0),
        TextChunk("doc_p2_c0", "doc.pdf", 2, 1, "Database normalization and SQL indexing.", 5, 40, 1),
    ]
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    store = FAISSVectorStore(store_dir=tmp_path)
    store.build(chunks, vecs, config={"document_name": "doc.pdf", "total_pages": 2})
    store.save()
    return store


def test_vector_store_save_load_and_search(tmp_path: Path):
    _build_dummy_store(tmp_path)
    reloaded = FAISSVectorStore(store_dir=tmp_path)
    assert reloaded.load() is True
    assert reloaded.total_vectors == 2

    hits = reloaded.search(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), top_k=2)
    assert len(hits) == 2
    assert hits[0][0] > 0.99
    assert hits[0][1]["page_number"] == 1


def test_retriever_passes_relevant_and_blocks_irrelevant(tmp_path: Path):
    store = _build_dummy_store(tmp_path)
    retriever = SemanticRetriever(DummyEmbeddingModel(), store)

    ok_res = retriever.retrieve("What is machine learning?", top_k=2, relevance_threshold=0.5)
    assert ok_res.passed_threshold is True
    assert ok_res.page_numbers == [1, 2]
    assert ok_res.chunks[0].page_number == 1

    ood_res = retriever.retrieve("Explain quantum entanglement", top_k=2, relevance_threshold=0.5)
    assert ood_res.passed_threshold is False
    assert ood_res.max_score < 0.01
