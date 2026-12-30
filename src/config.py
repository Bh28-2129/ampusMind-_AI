"""
Centralized configuration for CampusMind AI.
All models and processing run strictly on-device (no cloud LLM or paid APIs).
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PDF_PATH = DATA_DIR / "curriculum.pdf"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
REPORTS_DIR = PROJECT_ROOT / "reports"
UNIVERSITY_DIR = PROJECT_ROOT / "university_research"

# Product branding
APP_NAME = "CampusMind AI"
APP_TAGLINE = "Your University's Knowledge, Powered by Private On-Device AI."

# Ollama local server configuration (strictly localhost)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
PRIMARY_LLM_MODEL = "qwen2.5:3b-instruct"
# Fallback tags (all strictly under 4B parameters)
FALLBACK_LLM_MODELS = [
    "qwen2.5:3b",
    "llama3.2:3b",
    "phi3.5:3.8b",
    "phi3:mini",
    "gemma2:2b",
    "qwen2.5:1.5b",
    "llama3.2:1b",
]
MAX_MODEL_PARAMS_BILLIONS = 4.0

# Embedding model (downloaded once, executed locally on CPU to preserve VRAM for LLM)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"

# Default baseline RAG hyperparameters
DEFAULT_CHUNK_SIZE = 500       # approximate tokens per chunk
DEFAULT_CHUNK_OVERLAP = 100    # approximate overlapping tokens between chunks
DEFAULT_TOP_K = 4              # number of retrieved chunks passed to LLM
DEFAULT_RELEVANCE_THRESHOLD = 0.28  # minimum cosine similarity for grounding check
MIN_PDF_PAGES = 40             # assignment requirement

# Ollama generation parameters (conservative for laptop RAM/VRAM & low hallucination)
DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 512
OLLAMA_REQUEST_TIMEOUT = 180   # seconds (allows slow CPU inference on laptops)

# Strict context-only system prompt for hallucination prevention
SYSTEM_PROMPT = (
    "You are CampusMind AI, an academic document assistant. "
    "Answer questions ONLY using the supplied document context below. "
    "Never use outside knowledge to fill missing information. "
    "If the context does not contain sufficient evidence to answer the question, "
    "clearly state: \"I cannot find the answer to this question in the uploaded document.\" "
    "Do not invent facts, statistics, subjects, dates, fees, rankings, or policies. "
    "Always cite the supporting page numbers (e.g., [Page 12]) for every factual statement."
)

# Standardized refusal message when retrieval relevance is below threshold
REFUSAL_MESSAGE = (
    "I cannot find the answer to this question in the uploaded document. "
    "The retrieved passages do not meet the minimum relevance threshold to support a grounded answer."
)
