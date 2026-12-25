"""Unit and integration tests for Stage 2 Phase C: CrossEncoder reranking, fallback, and isolation."""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings
from app.database.session import Base
from app.models.entities import Organization
from app.rag import reranking
from app.rag.embeddings import ChromaVectorStore, LocalHashedEmbeddingProvider, reset_rag_singletons
from app.rag.reranking import (
    CrossEncoderReranker,
    LexicalReranker,
    RerankCandidate,
    RerankerScoreError,
    get_reranker,
    get_reranker_status,
    reset_reranker_singleton,
    validate_and_normalize_rerank_scores,
)
from app.rag.retrieval import retrieve_context
from app.services import document_service


class _FakeCrossEncoder:
    def __init__(self, scores_to_return):
        self._scores = scores_to_return
        self.calls = []

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        self.calls.append((list(pairs), batch_size, show_progress_bar))
        if callable(self._scores):
            return self._scores(pairs)
        return self._scores


def _sample_candidates() -> list[RerankCandidate]:
    return [
        RerankCandidate("c1", "Free standard shipping over $75.", "Shipping", "Shipping Policy", 0.5),
        RerankCandidate("c2", "Returns are accepted within 30 calendar days.", "Returns", "Return Policy", 0.4),
        RerankCandidate("c3", "NovaPulse smartwatch is 5ATM water resistant.", "Specs", "Product Manual", 0.3),
    ]


def test_score_validation_and_sigmoid_clamping():
    norm = validate_and_normalize_rerank_scores([-100.0, -5.0, 0.0, 5.0, 100.0], expected_count=5)
    assert all(0.0 <= s <= 1.0 for s in norm)
    assert norm[0] < norm[1] < norm[2] < norm[3] < norm[4]
    assert norm[2] == 0.5

    with pytest.raises(RerankerScoreError, match="mismatch"):
        validate_and_normalize_rerank_scores([0.5], expected_count=2)

    with pytest.raises(RerankerScoreError, match="non-finite"):
        validate_and_normalize_rerank_scores([float("nan")], expected_count=1)

    with pytest.raises(RerankerScoreError, match="non-finite"):
        validate_and_normalize_rerank_scores([float("inf")], expected_count=1)

    with pytest.raises(RerankerScoreError, match="non-numeric"):
        validate_and_normalize_rerank_scores(["bad"], expected_count=1)

    with pytest.raises(RerankerScoreError, match="None"):
        validate_and_normalize_rerank_scores(None, expected_count=1)


def test_cross_encoder_ranking_batching_and_empty_inputs():
    fake = _FakeCrossEncoder([-4.0, 6.0, -2.5])
    reranker = CrossEncoderReranker(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
        batch_size=2,
        model_override=fake,
    )
    cands = _sample_candidates()
    scores, meta = reranker.score_with_metadata("How long to return items?", cands)

    assert len(scores) == 3
    assert scores[1] > scores[2] > scores[0]
    assert meta["reranker_backend"] == "cross-encoder:cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert meta["reranker_is_fallback"] is False
    assert meta["reranker_fallback_reason"] is None
    assert meta["reranker_latency_ms"] >= 0.0
    assert len(fake.calls) == 1
    assert fake.calls[0][1] == 2  # batch_size passed faithfully
    assert len(fake.calls[0][0]) == 3

    # Empty candidates returns empty without invoking model
    empty_scores, empty_meta = reranker.score_with_metadata("test", [])
    assert empty_scores == []
    assert empty_meta["reranker_is_fallback"] is False
    assert len(fake.calls) == 1

    # Blank query preserves bounded prior scores without invoking model
    blank_scores, blank_meta = reranker.score_with_metadata("   ", cands)
    assert blank_scores == [0.5, 0.4, 0.3]
    assert blank_meta["reranker_is_fallback"] is False
    assert len(fake.calls) == 1


def test_cross_encoder_runtime_inference_failure_falls_back_explicitly():
    def _boom(_pairs):
        raise RuntimeError("Simulated ONNX/PyTorch runtime failure")

    reranker = CrossEncoderReranker(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
        model_override=_FakeCrossEncoder(_boom),
    )
    scores, meta = reranker.score_with_metadata("return 30 days", _sample_candidates())
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[1] > scores[0]  # lexical fallback still ranks Return Policy above Shipping
    assert meta["reranker_backend"] == "lexical-overlap-reranker"
    assert meta["reranker_is_fallback"] is True
    assert "Simulated ONNX/PyTorch runtime failure" in (meta["reranker_fallback_reason"] or "")


def test_cross_encoder_bad_scores_trigger_observable_fallback():
    reranker = CrossEncoderReranker(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_override=_FakeCrossEncoder([float("nan"), 1.0, 2.0]),
    )
    scores, meta = reranker.score_with_metadata("return policy", _sample_candidates())
    assert len(scores) == 3
    assert all(math.isfinite(s) for s in scores)
    assert meta["reranker_backend"] == "lexical-overlap-reranker"
    assert meta["reranker_is_fallback"] is True
    assert "RerankerScoreError" in (meta["reranker_fallback_reason"] or "")


def test_reranker_init_failure_falls_back_and_reports_status(monkeypatch):
    reset_reranker_singleton()
    monkeypatch.setenv("RERANKER_BACKEND", "cross_encoder")
    monkeypatch.setenv("RERANKER_MODEL", "nonexistent/invalid-model-xyz")
    get_settings.cache_clear()

    def _raise_init(*_args, **_kwargs):
        raise OSError("Model download failed")

    monkeypatch.setattr(reranking, "CrossEncoderReranker", _raise_init)
    instance = get_reranker()
    assert isinstance(instance, LexicalReranker)
    assert instance.backend_name == "lexical-overlap-reranker"
    assert instance.is_fallback is True
    assert "Model download failed" in (instance.fallback_reason or "")

    status = get_reranker_status()
    assert status["reranker_backend"] == "lexical-overlap-reranker"
    assert status["reranker_is_fallback"] is True
    assert status["reranker_fallback_reason"] is not None

    reset_reranker_singleton()
    get_settings.cache_clear()


def test_reranker_singleton_is_thread_safe(monkeypatch):
    reset_reranker_singleton()
    monkeypatch.setenv("RERANKER_BACKEND", "cross_encoder")
    get_settings.cache_clear()

    created = []
    init_lock = threading.Lock()

    class _CountingCE:
        def __init__(self, model_name, device="cpu", batch_size=16):
            with init_lock:
                created.append(1)
            self.backend_name = f"cross-encoder:{model_name}"
            self.model_name = model_name
            self.device = device
            self.batch_size = batch_size
            self.is_fallback = False
            self.fallback_reason = None
            self.init_latency_ms = 1

    monkeypatch.setattr(reranking, "CrossEncoderReranker", _CountingCE)

    instances = []
    threads = [threading.Thread(target=lambda: instances.append(get_reranker())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(created) == 1
    assert len({id(obj) for obj in instances}) == 1

    reset_reranker_singleton()
    get_settings.cache_clear()


def test_cuda_unavailable_falls_back_to_cpu(monkeypatch):
    device = reranking._resolve_device("cpu")
    assert device == "cpu"

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert reranking._resolve_device("cuda:0") == "cpu"


def test_reranking_cannot_bypass_tenant_or_visibility_filters_and_emits_trace(tmp_path: Path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'iso_ce.db').as_posix()}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = Session()

    org_a = Organization(name="OrgA", slug="org-a")
    org_b = Organization(name="OrgB", slug="org-b")
    db.add_all([org_a, org_b])
    db.commit()
    db.refresh(org_a)
    db.refresh(org_b)

    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="iso_ce")
    embedder = LocalHashedEmbeddingProvider(dim=384)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    monkeypatch.setattr(document_service, "get_vector_store", lambda: store)
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)

    document_service.index_document_bytes(
        db,
        organization_id=org_a.id,
        filename="public_policy.md",
        content=b"# Return Policy\n\nNovaTech allows returns within 30 days.",
        title="Public Returns",
        category="returns",
        visibility="public",
    )
    document_service.index_document_bytes(
        db,
        organization_id=org_a.id,
        filename="internal_playbook.txt",
        content=b"SECRET ESCALATION:\nFIN-ESC-300 courtesy credit limit for agents only.",
        title="Internal Playbook",
        category="internal",
        visibility="internal",
    )
    document_service.index_document_bytes(
        db,
        organization_id=org_b.id,
        filename="org_b_policy.md",
        content=b"# OrgB Return Policy\n\nOrgB allows returns within 90 days FIN-ESC-300.",
        title="OrgB Returns",
        category="returns",
        visibility="public",
    )

    # CrossEncoder that tries to score every candidate maximally (1.0)
    seen_contents = []

    def _max_all(pairs):
        seen_contents.extend(doc for _q, doc in pairs)
        return [10.0] * len(pairs)

    fake_ce = CrossEncoderReranker(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_override=_FakeCrossEncoder(_max_all),
    )

    from app.rag import retrieval

    monkeypatch.setattr(retrieval, "get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(retrieval, "get_vector_store", lambda: store)
    monkeypatch.setattr(retrieval, "get_reranker", lambda: fake_ce)

    res = retrieve_context(
        db,
        organization_id=org_a.id,
        query="FIN-ESC-300 return policy",
        role="customer",
        mode="hybrid",
        top_k_final=5,
    )
    assert len(res.chunks) == 1
    assert res.chunks[0].document_name == "Public Returns"
    assert res.chunks[0].visibility == "public"
    assert all("FIN-ESC-300" not in txt for txt in seen_contents)
    assert all("OrgB" not in txt for txt in seen_contents)

    # Verify full observability trace keys
    trace = res.trace
    for key in (
        "embedding_backend",
        "embedding_model",
        "embedding_is_fallback",
        "embedding_latency_ms",
        "vector_store_backend",
        "vector_store_collection",
        "vector_store_is_fallback",
        "vector_search_latency_ms",
        "bm25_latency_ms",
        "fusion_latency_ms",
        "reranker_backend",
        "reranker_model",
        "reranker_is_fallback",
        "reranker_fallback_reason",
        "reranker_latency_ms",
        "retrieval_candidate_count",
        "final_context_count",
        "total_retrieval_latency_ms",
    ):
        assert key in trace, f"Missing trace key: {key}"
    assert trace["reranker_backend"] == "cross-encoder:cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert trace["reranker_is_fallback"] is False
    assert trace["vector_store_backend"] == "chromadb"

    # Agent in org_a CAN retrieve internal doc
    res_agent = retrieve_context(
        db,
        organization_id=org_a.id,
        query="FIN-ESC-300 courtesy credit",
        role="agent",
        mode="hybrid",
        top_k_final=5,
    )
    assert any(c.visibility == "internal" for c in res_agent.chunks)
    assert all(c.document_name != "OrgB Returns" for c in res_agent.chunks)

    db.close()
    get_settings.cache_clear()
    reset_rag_singletons()
    reset_reranker_singleton()
