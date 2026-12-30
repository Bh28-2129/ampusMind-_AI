"""Unit tests for RAG pipeline citation parsing, refusal detection, and OOD rejection."""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np

from src.chunking import TextChunk
from src.llm import LLMGenerationResult, estimate_param_count_billions
from src.rag_pipeline import CampusMindRAGPipeline, extract_cited_pages, is_refusal_answer


def test_extract_cited_pages():
    text = "Linear algebra is covered in [Page 12]. Also see pages 14-16 and p. 3."
    assert extract_cited_pages(text) == [3, 12, 14, 15, 16]


def test_is_refusal_answer():
    assert is_refusal_answer("I cannot find the answer to this question in the uploaded document.") is True
    assert is_refusal_answer("The document does not contain sufficient evidence about hostel fees.") is True
    assert is_refusal_answer("The program requires 160 credits [Page 8].") is False


def test_estimate_param_count_billions():
    assert estimate_param_count_billions("qwen2.5:3b-instruct") == 3.0
    assert estimate_param_count_billions("llama3.2:3b", {"parameter_size": "3.2B"}) == 3.2
    assert estimate_param_count_billions("qwen2.5:7b") == 7.0
    assert estimate_param_count_billions("phi3.5:3.8b") == 3.8


def test_pipeline_refuses_ood_without_calling_llm(tmp_path: Path):
    pipeline = CampusMindRAGPipeline(vector_store_dir=tmp_path, auto_load_index=False)

    # Inject deterministic mock embedder + small index
    dummy_embed = MagicMock()
    dummy_embed.model_name = "mock-mini"
    dummy_embed.embed_query.return_value = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    pipeline.embedding_model = dummy_embed
    pipeline.retriever.embedding_model = dummy_embed

    chunks = [TextChunk("d_p5_c0", "d.pdf", 5, 0, "Deep learning syllabus content.", 4, 31, 0)]
    pipeline.vector_store.build(chunks, np.array([[1.0, 0.0, 0.0]], dtype=np.float32), {"document_name": "d.pdf", "total_pages": 40})

    mock_llm = MagicMock()
    pipeline.llm_client = mock_llm

    resp = pipeline.answer("What is the hostel mess menu?", top_k=1, relevance_threshold=0.3)
    assert resp.refused is True
    assert resp.supported is False
    mock_llm.generate.assert_not_called()


def test_pipeline_generates_grounded_answer_with_citations(tmp_path: Path):
    pipeline = CampusMindRAGPipeline(vector_store_dir=tmp_path, auto_load_index=False)

    dummy_embed = MagicMock()
    dummy_embed.model_name = "mock-mini"
    dummy_embed.embed_query.return_value = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    pipeline.embedding_model = dummy_embed
    pipeline.retriever.embedding_model = dummy_embed

    chunks = [TextChunk("d_p12_c0", "d.pdf", 12, 0, "Total program credits equal 163.", 5, 32, 0)]
    pipeline.vector_store.build(chunks, np.array([[1.0, 0.0, 0.0]], dtype=np.float32), {"document_name": "d.pdf", "total_pages": 40})

    mock_llm = MagicMock()
    mock_llm.resolve_best_local_model.return_value = ("qwen2.5:3b-instruct", None)
    mock_llm.generate.return_value = LLMGenerationResult(
        text="The total program credits are 163 [Page 12].",
        model="qwen2.5:3b-instruct",
        total_time_sec=1.2,
        load_duration_sec=0.1,
        prompt_eval_duration_sec=0.2,
        eval_duration_sec=0.9,
        prompt_eval_count=100,
        eval_count=12,
        tokens_per_sec=13.3,
    )
    pipeline.llm_client = mock_llm

    resp = pipeline.answer("What are the total credits?", top_k=1, relevance_threshold=0.3)
    assert resp.refused is False
    assert resp.supported is True
    assert resp.cited_pages == [12]
    assert resp.verified_cited_pages == [12]
    assert resp.model_used == "qwen2.5:3b-instruct"
