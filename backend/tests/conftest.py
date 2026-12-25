"""Global pytest environment isolation from developer `.env` files.

Loaded before any test module imports `app.*` so alias keys present in `supportiq/.env`
(such as `CHROMA_PERSIST_DIRECTORY`, `EMBEDDING_BACKEND`, `RERANKER_BACKEND`, and
`LLM_MODE`) can never route automated tests into live SQLite, live ChromaDB
(`backend/data/chroma`), or live external LLM/HuggingFace endpoints.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_PYTEST_ISO_ROOT = Path(tempfile.mkdtemp(prefix="supportiq_pytest_iso_"))

# Force alias keys as well as legacy keys BEFORE pydantic-settings reads `.env`.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["LLM_MODE"] = "demo"
os.environ["GEMINI_API_KEY"] = ""
os.environ["RATE_LIMIT_ENABLED"] = "false"

os.environ["EMBEDDING_BACKEND"] = "local-tfidf"
os.environ["EMBEDDING_PROVIDER"] = "local-tfidf"
os.environ["EMBEDDING_MODEL"] = "local-hashed-tfidf"

os.environ["RERANKER_BACKEND"] = "lexical"
os.environ["RERANKER_PROVIDER"] = "lexical"

os.environ["VECTOR_STORE_BACKEND"] = "chromadb"
os.environ["CHROMA_PERSIST_DIRECTORY"] = str(_PYTEST_ISO_ROOT / "chroma")
os.environ["CHROMA_PERSIST_DIR"] = str(_PYTEST_ISO_ROOT / "chroma")
os.environ["CHROMA_COLLECTION_NAME"] = "supportiq_test_chunks"

# Default fallback paths for any test that doesn't set its own temp DB/upload dir.
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(_PYTEST_ISO_ROOT / 'pytest.db').as_posix()}")
os.environ.setdefault("UPLOAD_DIR", str(_PYTEST_ISO_ROOT / "uploads"))


def _cleanup_iso_root() -> None:
    try:
        shutil.rmtree(_PYTEST_ISO_ROOT, ignore_errors=True)
    except Exception:
        pass


atexit.register(_cleanup_iso_root)
