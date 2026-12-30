"""Unit tests for configurable token-aware chunking."""

import pytest

from src.chunking import chunk_document_pages, count_tokens, split_page_into_chunks
from src.pdf_processor import PageContent


def _make_page(page_num: int, word_count: int) -> PageContent:
    text = " ".join(f"token{i}" for i in range(word_count))
    return PageContent(
        document_name="test.pdf",
        page_number=page_num,
        text=text,
        raw_char_count=len(text),
        cleaned_char_count=len(text),
    )


def test_count_tokens():
    assert count_tokens("") == 0
    assert count_tokens("one two three four") == 4


def test_split_page_overlap_and_metadata():
    page = _make_page(page_num=7, word_count=1200)
    chunks = split_page_into_chunks(page, chunk_size=500, chunk_overlap=100, start_chunk_index=10)
    assert len(chunks) == 3  # [0:500], [400:900], [800:1200]
    for i, ch in enumerate(chunks):
        assert ch.page_number == 7
        assert ch.document_name == "test.pdf"
        assert ch.chunk_index == 10 + i
        assert ch.embedding_id == 10 + i
    # Check actual overlap between chunk 0 and chunk 1
    w0 = chunks[0].text.split()
    w1 = chunks[1].text.split()
    assert w0[-100:] == w1[:100]


def test_larger_chunk_size_reduces_chunk_count():
    pages = [_make_page(1, 1000), _make_page(2, 1000)]
    chunks_500 = chunk_document_pages(pages, chunk_size=500, chunk_overlap=100)
    chunks_800 = chunk_document_pages(pages, chunk_size=800, chunk_overlap=100)
    assert len(chunks_800) < len(chunks_500)
    assert {c.page_number for c in chunks_800} == {1, 2}


def test_invalid_overlap_raises():
    page = _make_page(1, 200)
    with pytest.raises(ValueError):
        split_page_into_chunks(page, chunk_size=200, chunk_overlap=200)
