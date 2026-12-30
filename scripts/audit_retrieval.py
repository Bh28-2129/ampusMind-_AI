"""Audit FAISS cosine similarity scores across all 25 evaluation questions."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag_pipeline import CampusMindRAGPipeline

p = CampusMindRAGPipeline(auto_load_index=True)
df = pd.read_excel(ROOT / "evaluation" / "evaluation_questions.xlsx")
print(f"Index loaded: {p.get_index_stats()}")
for _, r in df.iterrows():
    res = p.retriever.retrieve(str(r["question"]), top_k=4, relevance_threshold=0.28)
    print(f"{r['question_id']} ({r['category']:15s}) max={res.max_score:.3f} exp={str(r['expected_source_page']):12s} got={res.page_numbers}")
