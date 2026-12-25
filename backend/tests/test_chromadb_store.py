"""Focused unit & integration tests for Stage 2 Phase B: Persistent ChromaDB & safe indexing consistency."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database.session import Base
from app.models.entities import Document, DocumentChunk, Organization
from app.rag.embeddings import (
    ChromaVectorStore,
    LocalCosineVectorStore,
    LocalHashedEmbeddingProvider,
    VectorDimensionMismatchError,
    VectorRecord,
    VectorStoreError,
    make_vector_id,
    reset_rag_singletons,
)
from app.services import document_service


def _make_record(
    *,
    org_id: str,
    doc_id: str,
    chunk_id: str,
    chunk_index: int = 0,
    version: int = 1,
    doc_name: str = "Doc",
    content: str = "sample policy text",
    visibility: str = "public",
    category: str = "general",
    section_heading: str = "Overview",
    source_filename: str = "doc.md",
    page_number: int | None = 1,
    embedding_model: str = "test-minilm",
    dim: int = 384,
) -> VectorRecord:
    emb = LocalHashedEmbeddingProvider(dim=dim).embed_query(content)
    return VectorRecord(
        chunk_id=chunk_id,
        vector_id=make_vector_id(org_id, doc_id, version, chunk_index),
        organization_id=org_id,
        document_id=doc_id,
        document_name=doc_name,
        content=content,
        embedding=emb,
        metadata={
            "page_number": page_number,
            "section_heading": section_heading,
            "version": version,
            "document_version": version,
            "chunk_index": chunk_index,
            "source_filename": source_filename,
            "category": category,
            "visibility": visibility,
            "tenant_id": org_id,
            "embedding_model": embedding_model,
        },
    )


def test_chromadb_persistence_and_metadata_roundtrip(tmp_path: Path):
    persist_dir = str(tmp_path / "chroma")
    store = ChromaVectorStore(persist_dir, collection_name="test_col")
    rec = _make_record(
        org_id="org-1",
        doc_id="doc-1",
        chunk_id="sql-chunk-uuid-1",
        chunk_index=0,
        version=2,
        doc_name="Return Policy",
        content="NovaTech allows returns within 30 calendar days.",
        visibility="public",
        category="returns",
        section_heading="Return Window",
        source_filename="returns.md",
        page_number=3,
    )
    store.upsert([rec])

    # Reopen from disk in a brand-new client instance
    reopened = ChromaVectorStore(persist_dir, collection_name="test_col")
    health = reopened.health_check()
    assert health["ok"] is True
    assert health["backend"] == "chromadb"
    assert health["is_fallback"] is False
    assert health["vector_count"] == 1
    assert health["embedding_dim"] == 384

    hits = reopened.query(
        organization_id="org-1",
        query_embedding=rec.embedding,
        top_k=5,
        filters={"visibility": "public"},
    )
    assert len(hits) == 1
    hit = hits[0]
    assert hit.chunk_id == "sql-chunk-uuid-1"
    assert hit.document_id == "doc-1"
    assert hit.score >= 0.99
    assert hit.metadata["tenant_id"] == "org-1"
    assert hit.metadata["organization_id"] == "org-1"
    assert hit.metadata["document_version"] == 2
    assert hit.metadata["section_heading"] == "Return Window"
    assert hit.metadata["source_filename"] == "returns.md"
    assert hit.metadata["page_number"] == 3
    assert hit.metadata["visibility"] == "public"


def test_chromadb_deterministic_ids_prevent_duplicates(tmp_path: Path):
    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="dedupe_col")
    rec1 = _make_record(org_id="org-1", doc_id="doc-1", chunk_id="c1", chunk_index=0, version=1, content="alpha beta")
    rec2 = _make_record(org_id="org-1", doc_id="doc-1", chunk_id="c1-retry", chunk_index=0, version=1, content="alpha beta updated")

    store.upsert([rec1])
    assert store.stats()["total_vectors"] == 1

    # Re-upserting same org/doc/version/chunk_index replaces instead of duplicating
    store.upsert([rec2])
    assert store.stats()["total_vectors"] == 1
    hits = store.query(organization_id="org-1", query_embedding=rec2.embedding, top_k=5)
    assert len(hits) == 1
    assert hits[0].content == "alpha beta updated"
    assert hits[0].chunk_id == "c1-retry"


def test_chromadb_tenant_and_visibility_isolation(tmp_path: Path):
    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="iso_col")
    pub_a = _make_record(org_id="org-a", doc_id="d-a1", chunk_id="ca1", content="refund window 30 days", visibility="public")
    int_a = _make_record(org_id="org-a", doc_id="d-a2", chunk_id="ca2", content="internal refund cap FIN-ESC-300", visibility="internal")
    pub_b = _make_record(org_id="org-b", doc_id="d-b1", chunk_id="cb1", content="other tenant refund window 90 days", visibility="public")
    store.upsert([pub_a, int_a, pub_b])

    # Customer in org-a sees only org-a public
    cust_hits = store.query(
        organization_id="org-a",
        query_embedding=pub_a.embedding,
        top_k=10,
        filters={"visibility": "public"},
    )
    assert {h.chunk_id for h in cust_hits} == {"ca1"}

    # Agent in org-a sees both org-a public & internal, never org-b
    agent_hits = store.query(organization_id="org-a", query_embedding=pub_a.embedding, top_k=10)
    assert {h.chunk_id for h in agent_hits} == {"ca1", "ca2"}

    # Tenant stats scoped accurately
    org_a_stats = store.stats(organization_id="org-a")
    assert org_a_stats["total_vectors"] == 3
    assert org_a_stats["scoped_vectors"] == 2
    assert org_a_stats["public_vectors"] == 1
    assert org_a_stats["internal_vectors"] == 1


def test_chromadb_delete_cleanup_and_no_stale_chunks(tmp_path: Path):
    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="del_col")
    r0 = _make_record(org_id="org-1", doc_id="d1", chunk_id="c0", chunk_index=0, content="chunk zero")
    r1 = _make_record(org_id="org-1", doc_id="d1", chunk_id="c1", chunk_index=1, content="chunk one")
    r2 = _make_record(org_id="org-1", doc_id="d2", chunk_id="c2", chunk_index=0, content="other doc")
    store.upsert([r0, r1, r2])

    assert len(store.get_ids_by_document("org-1", "d1")) == 2
    store.delete_by_ids([r1.resolved_vector_id])
    assert store.get_ids_by_document("org-1", "d1") == [r0.resolved_vector_id]

    store.delete_by_document("org-1", "d1")
    assert store.get_ids_by_document("org-1", "d1") == []
    assert store.stats()["total_vectors"] == 1

    store.delete_organization("org-1")
    assert store.stats()["total_vectors"] == 0


def test_chromadb_dimension_mismatch_and_model_mixing_rejected(tmp_path: Path):
    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="dim_col")
    good = _make_record(org_id="org-1", doc_id="d1", chunk_id="c1", dim=384, embedding_model="minilm-v2")
    store.upsert([good])

    bad_dim_rec = _make_record(org_id="org-1", doc_id="d2", chunk_id="c2", dim=128, embedding_model="minilm-v2")
    with pytest.raises(VectorDimensionMismatchError):
        store.upsert([bad_dim_rec])

    with pytest.raises(VectorDimensionMismatchError):
        store.query(organization_id="org-1", query_embedding=[0.1] * 128, top_k=3)

    mixed_model_rec = _make_record(org_id="org-1", doc_id="d3", chunk_id="c3", dim=384, embedding_model="local-hashed-tfidf")
    with pytest.raises(VectorStoreError, match="Refusing to mix embedding models"):
        store.upsert([mixed_model_rec])

    # Original record remains intact
    assert store.stats()["total_vectors"] == 1


def test_local_cosine_explicit_fallback_flag(tmp_path: Path):
    store = LocalCosineVectorStore(str(tmp_path))
    assert store.backend_name == "local-cosine"
    assert store.is_fallback is True
    health = store.health_check()
    assert health["ok"] is True
    assert health["is_fallback"] is True


def _make_isolated_db(tmp_path: Path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'consistency.db').as_posix()}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = Session()
    org = Organization(name="ConsistencyTest", slug="consistency-test")
    db.add(org)
    db.commit()
    db.refresh(org)
    return db, org


def test_document_service_preserves_old_version_on_embedding_failure(tmp_path: Path, monkeypatch):
    db, org = _make_isolated_db(tmp_path)
    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="safe_replace")
    embedder = LocalHashedEmbeddingProvider(dim=384)

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(document_service, "get_vector_store", lambda: store)
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)

    # Index v1 successfully
    v1 = document_service.index_document_bytes(
        db,
        organization_id=org.id,
        filename="policy.md",
        content=b"# Return Policy\n\nCustomers may return items within 30 days.",
        title="Return Policy",
        category="returns",
        visibility="public",
    )
    assert v1.status == "indexed"
    assert v1.is_latest is True
    assert len(store.get_ids_by_document(org.id, v1.id)) >= 1

    # Simulate embedding provider outage on v2 upload
    class _FailingEmbedder:
        backend_name = "failing-embedder"
        model_name = "local-hashed-tfidf"
        embedding_dim = 384

        def embed_documents(self, texts):
            raise RuntimeError("Simulated embedding failure")

    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: _FailingEmbedder())

    v2 = document_service.index_document_bytes(
        db,
        organization_id=org.id,
        filename="policy_v2.md",
        content=b"# Return Policy\n\nCustomers may return items within 45 days.",
        title="Return Policy",
        category="returns",
        visibility="public",
    )
    assert v2.status == "failed"
    assert v2.is_latest is False
    assert "Simulated embedding failure" in (v2.error_message or "")

    # Crucial consistency assertion: v1 MUST remain latest and searchable in ChromaDB!
    db.refresh(v1)
    assert v1.is_latest is True
    assert v1.status == "indexed"
    assert len(store.get_ids_by_document(org.id, v1.id)) >= 1
    assert len(store.get_ids_by_document(org.id, v2.id)) == 0

    hits = store.query(
        organization_id=org.id,
        query_embedding=embedder.embed_query("return items 30 days"),
        top_k=5,
    )
    assert any(h.document_id == v1.id for h in hits)

    # Restore working embedder: v3 succeeds, promotes to latest, and cleans up v1 vectors
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)
    v3 = document_service.index_document_bytes(
        db,
        organization_id=org.id,
        filename="policy_v3.md",
        content=b"# Return Policy\n\nCustomers may return items within 60 days.",
        title="Return Policy",
        category="returns",
        visibility="public",
    )
    assert v3.status == "indexed"
    assert v3.is_latest is True
    db.refresh(v1)
    assert v1.is_latest is False
    assert len(store.get_ids_by_document(org.id, v1.id)) == 0
    assert len(store.get_ids_by_document(org.id, v3.id)) >= 1
    db.close()
    get_settings.cache_clear()
    reset_rag_singletons()


def test_document_service_rolls_back_on_upsert_failure(tmp_path: Path, monkeypatch):
    db, org = _make_isolated_db(tmp_path)
    real_store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="safe_reprocess")
    embedder = LocalHashedEmbeddingProvider(dim=384)

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(document_service, "get_vector_store", lambda: real_store)
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)

    doc = document_service.index_document_bytes(
        db,
        organization_id=org.id,
        filename="guide.md",
        content=b"# Guide\n\n" + (b"NovaTech troubleshooting step. " * 40),
        title="Guide",
        category="support",
    )
    assert doc.status == "indexed"
    orig_chunk_count = doc.chunk_count
    orig_vec_ids = set(real_store.get_ids_by_document(org.id, doc.id))
    assert orig_chunk_count >= 1
    assert len(orig_vec_ids) == orig_chunk_count

    class _FailingUpsertStore:
        def get_ids_by_document(self, org_id, doc_id):
            return real_store.get_ids_by_document(org_id, doc_id)

        def upsert(self, records):
            raise VectorStoreError("Simulated disk write failure")

        def delete_by_ids(self, ids):
            real_store.delete_by_ids(ids)

        def delete_by_document(self, org_id, doc_id):
            real_store.delete_by_document(org_id, doc_id)

    monkeypatch.setattr(document_service, "get_vector_store", lambda: _FailingUpsertStore())
    res = document_service.reprocess_document(db, doc)
    assert "Simulated disk write failure" in (res.error_message or "")
    # Existing chunks and vectors must remain intact!
    assert res.status == "indexed"
    assert res.chunk_count == orig_chunk_count
    db_chunks = list(db.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc.id)).scalars().all())
    assert len(db_chunks) == orig_chunk_count
    assert set(real_store.get_ids_by_document(org.id, doc.id)) == orig_vec_ids

    db.close()
    get_settings.cache_clear()
    reset_rag_singletons()
