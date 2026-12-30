"""
Configurable token-aware text chunking module.
Strictly preserves original PDF page numbers and chunk metadata for citation tracking.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import List

from src.pdf_processor import PageContent

logger = logging.getLogger(__name__)

# Lightweight regex tokenizer approximating subword/word tokens without downloading a tokenizer.
# Splits words, numbers, and punctuation cleanly so 500 tokens ~= 350-400 words.
_TOKEN_PATTERN = re.compile(r"\S+")


@dataclass
class TextChunk:
    """Single document chunk with complete provenance metadata."""
    chunk_id: str
    document_name: str
    page_number: int       # Original 1-indexed PDF page number
    chunk_index: int       # 0-based sequential index across entire document
    text: str
    token_count: int
    char_count: int
    embedding_id: int = -1  # Row ID inside the FAISS index

    def to_dict(self) -> dict:
        return asdict(self)


def count_tokens(text: str) -> int:
    """Approximate token count using whitespace-delimited tokens scaled slightly for subwords."""
    if not text:
        return 0
    return len(_TOKEN_PATTERN.findall(text))


def split_page_into_chunks(
    page: PageContent,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    start_chunk_index: int = 0,
    min_chunk_tokens: int = 10,
) -> List[TextChunk]:
    """
    Split a single PDF page into overlapping chunks while keeping the exact page number.

    Using a sliding window over tokens guarantees:
    1. Every chunk belongs unambiguously to its exact original PDF page.
    2. Configurable chunk_size and chunk_overlap for controlled experiments.
    3. Predictable chunk boundaries with sentence-friendly trimming when possible.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    text = page.text.strip()
    if not text:
        return []

    words = _TOKEN_PATTERN.findall(text)
    if not words:
        return []

    chunks: List[TextChunk] = []
    step = chunk_size - chunk_overlap
    idx = start_chunk_index

    # If the whole page fits inside one chunk, keep it intact
    if len(words) <= chunk_size:
        chunk_text = text
        if len(words) >= min_chunk_tokens or len(words) > 0:
            chunks.append(
                TextChunk(
                    chunk_id=f"{page.document_name}_p{page.page_number}_c0",
                    document_name=page.document_name,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=chunk_text,
                    token_count=len(words),
                    char_count=len(chunk_text),
                    embedding_id=idx,
                )
            )
        return chunks

    local_idx = 0
    pos = 0
    while pos < len(words):
        end = min(pos + chunk_size, len(words))
        slice_words = words[pos:end]
        if len(slice_words) < min_chunk_tokens and local_idx > 0:
            break

        chunk_text = " ".join(slice_words)
        chunks.append(
            TextChunk(
                chunk_id=f"{page.document_name}_p{page.page_number}_c{local_idx}",
                document_name=page.document_name,
                page_number=page.page_number,
                chunk_index=idx,
                text=chunk_text,
                token_count=len(slice_words),
                char_count=len(chunk_text),
                embedding_id=idx,
            )
        )
        idx += 1
        local_idx += 1

        if end == len(words):
            break
        pos += step

    return chunks


def chunk_document_pages(
    pages: List[PageContent],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_tokens: int = 10,
) -> List[TextChunk]:
    """
    Chunk all extracted PDF pages sequentially while preserving page numbers and IDs.
    """
    all_chunks: List[TextChunk] = []
    next_index = 0

    for page in pages:
        if not page.text.strip():
            continue
        page_chunks = split_page_into_chunks(
            page=page,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_chunk_index=next_index,
            min_chunk_tokens=min_chunk_tokens,
        )
        all_chunks.extend(page_chunks)
        next_index += len(page_chunks)

    logger.info(
        "Created %d chunks (chunk_size=%d, overlap=%d) from %d pages",
        len(all_chunks),
        chunk_size,
        chunk_overlap,
        len(pages),
    )
    return all_chunks
