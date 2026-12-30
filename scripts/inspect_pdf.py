"""Inspect data/curriculum.pdf page count, TOC, and extract text index to scratch/pdf_text.txt."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pdf_processor import extract_pdf_pages

pdf_path = ROOT / "data" / "curriculum.pdf"
res = extract_pdf_pages(pdf_path)

print(f"Document: {res.document_name}")
print(f"Total pages: {res.total_pages}")
print(f"Non-empty pages: {res.non_empty_pages}")
print(f"Total words: {res.total_words}")
print(f"Total chars: {res.total_characters}")
print(f"Metadata: {res.metadata}")

out_txt = ROOT / "data" / "curriculum_extracted_preview.txt"
with open(out_txt, "w", encoding="utf-8") as f:
    for p in res.pages:
        f.write(f"\n\n===== PAGE {p.page_number} ({p.cleaned_char_count} chars) =====\n")
        f.write(p.text)

print(f"Saved full extracted text preview to {out_txt}")
print("\n--- FIRST 15 PAGES OVERVIEW ---")
for p in res.pages[:15]:
    snippet = p.text[:180].replace("\n", " ")
    print(f"Page {p.page_number:3d}: {snippet}")
