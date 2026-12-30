"""
PDF extraction and text cleaning module using PyMuPDF (fitz).
Preserves original 1-indexed PDF page numbers and document metadata.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Extracted content for a single PDF page."""
    document_name: str
    page_number: int  # 1-indexed original PDF page number
    text: str
    raw_char_count: int
    cleaned_char_count: int


@dataclass
class DocumentExtractionResult:
    """Full extraction output for a PDF document."""
    document_name: str
    file_path: str
    total_pages: int
    non_empty_pages: int
    pages: List[PageContent] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    total_characters: int = 0
    total_words: int = 0


def clean_text(text: str) -> str:
    """
    Clean raw PDF text while preserving meaningful lines, numbers, and table labels.
    """
    if not text:
        return ""

    # Normalize Unicode non-breaking spaces and odd dashes/bullets
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove ASCII control characters except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix words broken across line breaks with a hyphen (e.g., "algo-\nrithm" -> "algorithm")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    # Collapse repeated spaces/tabs on each line and strip trailing spaces
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Drop excessive consecutive blank lines (keep at most one blank line)
    cleaned_lines: List[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def get_pdf_info(pdf_path: str | Path) -> dict:
    """Quickly inspect PDF page count and metadata without extracting all text."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    with fitz.open(str(path)) as doc:
        return {
            "document_name": path.name,
            "file_path": str(path),
            "total_pages": len(doc),
            "metadata": doc.metadata or {},
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        }


def extract_pdf_pages(
    pdf_path: str | Path,
    document_name: Optional[str] = None,
    min_pages: Optional[int] = None,
) -> DocumentExtractionResult:
    """
    Extract text from every page of a PDF file, preserving original 1-indexed page numbers.

    Args:
        pdf_path: Path to the PDF file.
        document_name: Optional display name (defaults to file basename).
        min_pages: Optional minimum page count requirement. Raises ValueError if unmet.

    Returns:
        DocumentExtractionResult containing cleaned page-level content and metadata.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc_name = document_name or path.name
    pages: List[PageContent] = []
    total_chars = 0
    total_words = 0

    logger.info("Opening PDF for extraction: %s", path)
    with fitz.open(str(path)) as doc:
        total_pages = len(doc)
        metadata = dict(doc.metadata or {})

        if min_pages is not None and total_pages < min_pages:
            raise ValueError(
                f"Document '{doc_name}' has {total_pages} pages, "
                f"which is below the required minimum of {min_pages} pages."
            )

        for idx, page in enumerate(doc):
            page_num = idx + 1  # Original 1-indexed PDF page number
            raw_text = page.get_text("text") or ""
            cleaned = clean_text(raw_text)

            pages.append(
                PageContent(
                    document_name=doc_name,
                    page_number=page_num,
                    text=cleaned,
                    raw_char_count=len(raw_text),
                    cleaned_char_count=len(cleaned),
                )
            )
            total_chars += len(cleaned)
            total_words += len(cleaned.split())

    non_empty = sum(1 for p in pages if p.cleaned_char_count > 0)
    logger.info(
        "Extracted %d pages (%d non-empty, %d words) from %s",
        total_pages,
        non_empty,
        total_words,
        doc_name,
    )

    return DocumentExtractionResult(
        document_name=doc_name,
        file_path=str(path),
        total_pages=total_pages,
        non_empty_pages=non_empty,
        pages=pages,
        metadata=metadata,
        total_characters=total_chars,
        total_words=total_words,
    )
