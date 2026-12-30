"""Unit tests for PDF text extraction and page-number preservation."""

from pathlib import Path
import fitz
import pytest

from src.pdf_processor import clean_text, extract_pdf_pages, get_pdf_info


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample_curriculum.pdf"
    doc = fitz.open()
    for i in range(1, 5):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Semester {i} Syllabus\n"
            f"Artificial Intelli-\ngence Course Code AI{i}01\n"
            f"Credits: {i + 2}\n"
            f"UniqueMarkerPage{i}",
        )
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_clean_text_fixes_hyphenation_and_whitespace():
    raw = "Artificial Intelli-\ngence   and\t\tData\u00a0Science\n\n\n\nNext line"
    cleaned = clean_text(raw)
    assert "Intelligence" in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_pdf_pages_preserves_page_numbers(sample_pdf: Path):
    result = extract_pdf_pages(sample_pdf, min_pages=4)
    assert result.total_pages == 4
    assert result.non_empty_pages == 4
    for idx, page in enumerate(result.pages, start=1):
        assert page.page_number == idx
        assert f"UniqueMarkerPage{idx}" in page.text


def test_extract_pdf_pages_enforces_min_pages(sample_pdf: Path):
    with pytest.raises(ValueError, match="below the required minimum"):
        extract_pdf_pages(sample_pdf, min_pages=40)


def test_get_pdf_info(sample_pdf: Path):
    info = get_pdf_info(sample_pdf)
    assert info["total_pages"] == 4
    assert info["document_name"] == "sample_curriculum.pdf"
