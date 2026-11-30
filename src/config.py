"""Central configuration for CiteRight.

Every value can be overridden with an environment variable or a `.env` file in the
project root. The retrieval models (embedder + cross-encoder) always run locally;
only answer generation is delegated to an OpenAI-compatible API such as Groq.

Groq example (.env):
    LLM_PROVIDER=openai
    OPENAI_API_KEY=gsk_...
    OPENAI_BASE_URL=https://api.groq.com/openai/v1
    OPENAI_MODEL=openai/gpt-oss-20b
    LLM_REASONING_EFFORT=low        # only sent to reasoning models (gpt-oss, qwen3, o1, o3, r1)
    LLM_MAX_NEW_TOKENS=1024         # shared by reasoning tokens + the visible answer

No API key? Set LLM_PROVIDER=none for extractive-only answers (no LLM, no model download).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (avoids an extra dependency). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(BASE_DIR / ".env")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------- storage
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
SQLITE_PATH = DATA_DIR / "citeright.sqlite3"
QDRANT_PATH = DATA_DIR / "qdrant_store"
QDRANT_URL = os.getenv("QDRANT_URL") or None          # optional remote Qdrant
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "citeright_chunks")

# ---------------------------------------------------------------- retrieval models (always local)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---------------------------------------------------------------- chunking
CHUNK_SIZE = _env_int("CHUNK_SIZE", 550)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 90)

# ---------------------------------------------------------------- OCR fallback (scanned / image PDFs)
OCR_ENABLED = _env_bool("OCR_ENABLED", True)
OCR_DPI = _env_int("OCR_DPI", 200)
OCR_MIN_CHARS = _env_int("OCR_MIN_CHARS", 60)     # pages with less selectable text than this are OCR'd
OCR_LANG = os.getenv("OCR_LANG", "eng")
OCR_MAX_PAGES = _env_int("OCR_MAX_PAGES", 60)     # per document, keeps uploads from running for minutes

# ---------------------------------------------------------------- retrieval
DENSE_TOP_K = _env_int("DENSE_TOP_K", 15)
BM25_TOP_K = _env_int("BM25_TOP_K", 15)
RRF_K = _env_int("RRF_K", 60)
RERANK_POOL = _env_int("RERANK_POOL", 20)   # max fused candidates sent to the cross-encoder
FINAL_TOP_K = _env_int("FINAL_TOP_K", 6)

# Evidence-grading thresholds on a 0-1 confidence scale (per retrieval mode).
#   dense / hybrid_rrf : cosine similarity of the chunk to the query
#   hybrid_rerank      : sigmoid(cross-encoder logit)
# These defaults are rewritten by the calibration cell (Cell 5C) in the build notebook.
# Re-calibrate whenever the corpus, chunking or models change.
GRADE_THRESHOLDS = {
    "dense": _env_float("THRESH_DENSE", 0.35),
    "hybrid_rrf": _env_float("THRESH_HYBRID_RRF", 0.35),
    "hybrid_rerank": _env_float("THRESH_RERANK", 0.81),
}

REFUSAL_MESSAGE = "I cannot find verified information about this in the uploaded documents."

# ---------------------------------------------------------------- generator LLM (OpenAI-compatible API)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or None
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or "openai/gpt-oss-20b"

# "openai" = any OpenAI-compatible API (Groq, OpenAI, ...); "none" = extractive answers only.
# `or` (not a getenv default) so an empty LLM_PROVIDER= line in .env / docker-compose is ignored.
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or ("openai" if OPENAI_API_KEY else "none")).strip().lower()

# low | medium | high. Only sent to reasoning models (gpt-oss, qwen3, o1, o3, r1); other models ignore it.
LLM_REASONING_EFFORT = (os.getenv("LLM_REASONING_EFFORT") or "").strip().lower()
if LLM_REASONING_EFFORT not in {"", "low", "medium", "high"}:
    LLM_REASONING_EFFORT = ""

# Reasoning models spend part of this budget on hidden reasoning before the visible answer,
# so keep it well above the answer length you expect.
LLM_MAX_NEW_TOKENS = _env_int("LLM_MAX_NEW_TOKENS", 1024)
LLM_TIMEOUT_S = _env_float("LLM_TIMEOUT_S", 30.0)
MAX_CONTEXT_CHARS = _env_int("MAX_CONTEXT_CHARS", 4200)   # fits FINAL_TOP_K=6 chunks of ~550 chars + labels

# ---------------------------------------------------------------- app
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
SESSION_TTL_HOURS = _env_int("SESSION_TTL_HOURS", 24)


def get_device() -> str:
    """Return 'cuda' when a GPU is available, otherwise 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"
