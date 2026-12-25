"""Unit tests for Stage 2 Phase A: Sentence Transformers embedding provider & validation."""

from __future__ import annotations

import asyncio
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings
from app.rag.embeddings import (
    EmbeddingValidationError,
    LocalHashedEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    get_embedding_provider,
    reset_rag_singletons,
    validate_and_normalize_embedding,
)


class _FakeSTModel:
    """Lightweight deterministic mock matching SentenceTransformer interface."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self.calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size: int = 32, normalize_embeddings: bool = True, show_progress_bar: bool = False):  # type: ignore[no-untyped-def]
        self.calls.append({"count": len(texts), "batch_size": batch_size, "normalize": normalize_embeddings})
        rows = []
        for idx, text in enumerate(texts):
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            vec = rng.standard_normal(self._dim).astype(np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def test_model_initialization_and_cpu_config():
    fake = _FakeSTModel(dim=384)
    provider = SentenceTransformerEmbeddingProvider(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        batch_size=16,
        expected_dim=384,
        model_override=fake,
    )
    assert provider.device == "cpu"
    assert provider.embedding_dim == 384
    assert provider.batch_size == 16
    assert provider.is_fallback is False
    assert provider.backend_name == "sentence_transformers:sentence-transformers/all-MiniLM-L6-v2"


def test_document_and_query_embeddings_normalized_and_dimension_checked():
    fake = _FakeSTModel(dim=384)
    provider = SentenceTransformerEmbeddingProvider(model_override=fake, expected_dim=384)

    doc_vecs = provider.embed_documents(["NovaTech 30-day return policy.", "Express 2-day shipping."])
    assert len(doc_vecs) == 2
    for v in doc_vecs:
        assert len(v) == 384
        assert math.isclose(float(np.linalg.norm(v)), 1.0, rel_tol=1e-4, abs_tol=1e-4)

    q_vec = provider.embed_query("return policy")
    assert len(q_vec) == 384
    assert math.isclose(float(np.linalg.norm(q_vec)), 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_empty_text_handling():
    fake = _FakeSTModel(dim=384)
    provider = SentenceTransformerEmbeddingProvider(model_override=fake)

    assert provider.embed_documents([]) == []
    assert provider.embed_query("") == [0.0] * 384
    assert provider.embed_query("   ") == [0.0] * 384

    mixed = provider.embed_documents(["", "Valid chunk text", "   "])
    assert len(mixed) == 3
    assert mixed[0] == [0.0] * 384
    assert math.isclose(float(np.linalg.norm(mixed[1])), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert mixed[2] == [0.0] * 384


def test_batch_embedding_passes_configured_batch_size():
    fake = _FakeSTModel(dim=384)
    provider = SentenceTransformerEmbeddingProvider(batch_size=8, model_override=fake)
    texts = [f"Document chunk number {i}" for i in range(20)]
    vecs = provider.embed_documents(texts)
    assert len(vecs) == 20
    assert fake.calls[0]["count"] == 20
    assert fake.calls[0]["batch_size"] == 8

    # Override batch size explicitly
    provider.embed_documents(texts, batch_size=4)
    assert fake.calls[1]["batch_size"] == 4


def test_invalid_vector_validation_rejects_nan_inf_zero_and_bad_dim():
    with pytest.raises(EmbeddingValidationError):
        validate_and_normalize_embedding([], expected_dim=384)
    with pytest.raises(EmbeddingValidationError):
        validate_and_normalize_embedding([1.0, 2.0, 3.0], expected_dim=384)
    with pytest.raises(EmbeddingValidationError):
        validate_and_normalize_embedding([float("nan"), 1.0, 2.0])
    with pytest.raises(EmbeddingValidationError):
        validate_and_normalize_embedding([float("inf"), 1.0, 2.0])
    with pytest.raises(EmbeddingValidationError):
        validate_and_normalize_embedding([0.0, 0.0, 0.0], allow_zero=False)


def test_dimension_mismatch_on_model_init_raises():
    fake = _FakeSTModel(dim=256)
    with pytest.raises(EmbeddingValidationError):
        SentenceTransformerEmbeddingProvider(expected_dim=384, model_override=fake)


def test_model_init_failure_falls_back_explicitly(monkeypatch: pytest.MonkeyPatch):
    reset_rag_singletons()
    monkeypatch.setenv("EMBEDDING_BACKEND", "sentence_transformers")
    get_settings.cache_clear()
    try:
        with patch(
            "app.rag.embeddings.SentenceTransformerEmbeddingProvider.__init__",
            side_effect=RuntimeError("offline download blocked"),
        ):
            provider = get_embedding_provider()
        assert isinstance(provider, LocalHashedEmbeddingProvider)
        assert provider.is_fallback is True
        assert provider.backend_name == "local-hashed-tfidf"
    finally:
        reset_rag_singletons()
        get_settings.cache_clear()


def test_fallback_provider_metadata_and_async_wrappers():
    fb = LocalHashedEmbeddingProvider(dim=384)
    assert fb.is_fallback is True
    assert fb.device == "cpu"
    assert fb.embedding_dim == 384

    q = asyncio.run(fb.aembed_query("NovaSound Pro headphones"))
    docs = asyncio.run(fb.aembed_documents(["alpha text", "beta text"]))
    assert len(q) == 384 and math.isclose(float(np.linalg.norm(q)), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert len(docs) == 2
