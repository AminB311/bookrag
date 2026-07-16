"""Central configuration for BookRAG. One place to tune everything.

Values can be overridden via environment variables (see .env.example).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parent


def _env_int(name: str, default: int) -> int:
    """int() an env var, tolerating a blank value (`FOO=` in a .env means 'unset')."""
    raw = (os.getenv(name) or "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_flag(name: str, default: bool) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------- data sources
CORPUS_DIR = ROOT / "corpus"          # multimodal corpus (built by acquire.py)
BOOKS_DIR = ROOT / "books"            # the original 11 clean-text books
MANIFEST_PATH = ROOT / "manifest.json"
CHROMA_DIR = ROOT / "chroma_db"       # vector store + BM25 pickles (gitignore)
INGEST_STATE = CHROMA_DIR / "ingest_state.json"
CACHE_DIR = ROOT / ".cache"           # embedding + answer caches (gitignore)

COLLECTION_NAME = "bookrag"

# ------------------------------------------------------------------ parsing
MIN_CHARS_PER_PAGE = 40      # below this, a PDF page is treated as scanned -> OCR fallback
MIN_TABLE_CELLS = 6          # HTML/PDF tables smaller than this are treated as layout noise
ENABLE_OCR = os.getenv("BOOKRAG_OCR", "auto")  # "auto" | "on" | "off"

# ------------------------------------------------------------------ chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TABLE_CHUNK_SIZE = 1600      # tables stay whole up to this size before row-splitting
# Cap chunks per document. 0 = no cap (the default: a 10-K is indexed in full).
# A non-zero cap evenly strides the chunk list, which DISCARDS content -- ingest.py
# reports exactly how much per document so the recall ceiling is never silent.
MAX_CHUNKS_PER_DOC = _env_int("BOOKRAG_MAX_CHUNKS_PER_DOC", 0)

# ------------------------------------------------------------------ embeddings
EMBED_MODEL = os.getenv("BOOKRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH = 64
# "auto" uses the Apple-Silicon GPU (MPS) if available, else CPU. Override: cpu|mps|cuda.
EMBED_DEVICE = os.getenv("BOOKRAG_EMBED_DEVICE", "auto")

# ------------------------------------------------------------------ retrieval
N_DENSE = _env_int("BOOKRAG_N_DENSE", 15)
N_SPARSE = _env_int("BOOKRAG_N_SPARSE", 15)
N_FINAL = _env_int("BOOKRAG_N_FINAL", 5)   # excerpts sent to the LLM (fewer = fewer tokens)
RRF_K = 60
# Cap chars per excerpt in the LLM prompt so a huge SEC table can't blow the token budget.
EXCERPT_CHARS = _env_int("BOOKRAG_EXCERPT_CHARS", 800)

# Metadata fields a caller may filter on (Chroma `where` + BM25 post-filter).
FILTERABLE_FIELDS = ("source", "ticker", "form", "doc_type", "title", "element_type")

# ------------------------------------------------------------------ reranking
# Cross-encoder applied AFTER RRF: RRF hands over RERANK_CANDIDATES, the cross-encoder
# scores each (query, chunk) pair directly and the top N_FINAL survive. Falls back to
# plain RRF order if the model cannot be loaded (offline / no torch).
RERANK = _env_flag("BOOKRAG_RERANK", True)
RERANK_MODEL = os.getenv("BOOKRAG_RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES = _env_int("BOOKRAG_RERANK_CANDIDATES", 20)

# ------------------------------------------------------------------ cache
CACHE = _env_flag("BOOKRAG_CACHE", True)
CACHE_TTL_SECONDS = _env_int("BOOKRAG_CACHE_TTL_SECONDS", 86400)

# ------------------------------------------------------------------ LLM (OpenAI-compatible)
# Any OpenAI-compatible endpoint works. Provider auto-selects: Groq if GROQ_API_KEY is
# set, else local Ollama. Set BOOKRAG_MOCK_LLM=1 to run the whole pipeline with a fast
# deterministic fake model (no network / no key) -- used for UI development & testing.
_AUTO_PROVIDER = "groq" if (os.getenv("GROQ_API_KEY") or "").strip() else "ollama"
# `BOOKRAG_PROVIDER=` (blank, as shipped in .env.example) must still auto-detect.
PROVIDER = ((os.getenv("BOOKRAG_PROVIDER") or "").strip() or _AUTO_PROVIDER).lower()
MOCK_LLM = _env_flag("BOOKRAG_MOCK_LLM", False)

if PROVIDER == "groq":
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    LLM_API_KEY = os.getenv("GROQ_API_KEY", "")
    # Groq is very fast; a small model for routing, a strong one for generation/eval.
    MODEL_ROUTER = os.getenv("BOOKRAG_MODEL_ROUTER", "llama-3.1-8b-instant")
    MODEL_GENERAL = os.getenv("BOOKRAG_MODEL_GENERAL", "llama-3.1-8b-instant")
    # 8b-instant has a much larger free daily token budget than the 70B model and is
    # plenty for grounded RAG. Set BOOKRAG_MODEL_HEAVY=llama-3.3-70b-versatile in .env
    # for max quality (but mind the 100k tokens/day free cap).
    MODEL_HEAVY = os.getenv("BOOKRAG_MODEL_HEAVY", "llama-3.1-8b-instant")
else:
    LLM_BASE_URL = os.getenv("OLLAMA_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434"))
    LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
    # These must be tags that actually exist on Ollama -- `ollama pull` them first.
    MODEL_ROUTER = os.getenv("BOOKRAG_MODEL_ROUTER", "qwen2.5:1.5b")
    MODEL_GENERAL = os.getenv("BOOKRAG_MODEL_GENERAL", "qwen2.5:3b")
    MODEL_HEAVY = os.getenv("BOOKRAG_MODEL_HEAVY", "qwen2.5:7b")

LLM_TIMEOUT = _env_int("BOOKRAG_LLM_TIMEOUT", 120)


def llm_base_url() -> str:
    """Normalise to an OpenAI-compatible /v1 base."""
    base = LLM_BASE_URL.rstrip("/")
    return base if base.endswith("/v1") else base + "/v1"
