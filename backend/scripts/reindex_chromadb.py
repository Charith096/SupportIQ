"""Non-destructive re-indexing script: populates persistent ChromaDB from existing SQLite chunks.

Safety guarantees:
- Reads SQLite documents & document_chunks in READ-ONLY fashion (never mutates DB rows).
- Never deletes, modifies, or overwrites `data/chroma/local_cosine/` or uploaded files.
- Uses a dedicated persistent ChromaDB collection (`supportiq_chunks` by default) for
  384-dim `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Uses deterministic vector IDs (`org:doc:v{version}:{chunk_index}`) so re-running is idempotent.
- Verifies counts, metadata, tenant isolation, visibility filtering, and persistence across reopen.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("EMBEDDING_BACKEND", "sentence_transformers")
os.environ.setdefault("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
os.environ.setdefault("EMBEDDING_DEVICE", "cpu")
os.environ.setdefault("VECTOR_STORE_BACKEND", "chromadb")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import select

from app.core.config import get_settings
from app.database.session import SessionLocal
from app.models.entities import Document, DocumentChunk
from app.rag.embeddings import (
    ChromaVectorStore,
    SentenceTransformerEmbeddingProvider,
    VectorRecord,
    make_vector_id,
)


def main() -> int:
    settings = get_settings()
    persist_dir = settings.resolved_chroma_persist_dir
    collection_name = settings.chroma_collection_name

    # Confirm legacy local_cosine index is untouched before we begin
    legacy_dir = Path(persist_dir) / "local_cosine"
    legacy_before = {
        p.name: (p.stat().st_size, p.stat().st_mtime)
        for p in sorted(legacy_dir.glob("*.json"))
    } if legacy_dir.exists() else {}

    t0 = time.perf_counter()
    embedder = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    embed_init_ms = round((time.perf_counter() - t0) * 1000, 1)

    t_store = time.perf_counter()
    store = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        expected_dim=embedder.embedding_dim,
    )
    chroma_init_ms = round((time.perf_counter() - t_store) * 1000, 1)

    with SessionLocal() as db:
        rows = list(
            db.execute(
                select(DocumentChunk, Document)
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(
                    Document.is_latest.is_(True),
                    Document.status == "indexed",
                )
                .order_by(Document.organization_id, Document.title, DocumentChunk.chunk_index)
            ).all()
        )

    if not rows:
        print("ERROR: No indexed latest documents found in SQLite.")
        return 1

    texts = [chunk.content for chunk, _doc in rows]
    t_emb = time.perf_counter()
    embeddings = embedder.embed_documents(texts, batch_size=settings.embedding_batch_size)
    embed_ms = round((time.perf_counter() - t_emb) * 1000, 1)

    records: list[VectorRecord] = []
    org_ids: set[str] = set()
    doc_ids: set[str] = set()
    for (chunk, doc), emb in zip(rows, embeddings):
        org_ids.add(doc.organization_id)
        doc_ids.add(doc.id)
        vec_id = make_vector_id(doc.organization_id, doc.id, chunk.version, chunk.chunk_index)
        records.append(
            VectorRecord(
                chunk_id=chunk.id,
                vector_id=vec_id,
                organization_id=doc.organization_id,
                document_id=doc.id,
                document_name=doc.title,
                content=chunk.content,
                embedding=emb,
                metadata={
                    "page_number": chunk.page_number,
                    "section_heading": chunk.section_heading,
                    "version": chunk.version,
                    "document_version": chunk.version,
                    "chunk_index": chunk.chunk_index,
                    "source_filename": doc.filename,
                    "category": doc.category,
                    "visibility": doc.visibility,
                    "tenant_id": doc.organization_id,
                    "embedding_model": embedder.model_name,
                },
            )
        )

    t_up = time.perf_counter()
    store.upsert(records)
    upsert_ms = round((time.perf_counter() - t_up) * 1000, 1)

    # Re-run idempotency check: re-upsert first 3 records and ensure count does not increase
    count_after_first = store.health_check()["vector_count"]
    store.upsert(records[:3])
    count_after_idempotent = store.health_check()["vector_count"]

    # Persistence check: open a fresh ChromaVectorStore instance pointed at the same directory
    reopened = ChromaVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        expected_dim=embedder.embedding_dim,
    )
    stats = reopened.stats()
    primary_org = sorted(org_ids)[0]

    # Verification queries (warm)
    q_text = "What is the return policy for NovaTech products?"
    t_q = time.perf_counter()
    q_emb = embedder.embed_query(q_text)
    q_embed_ms = round((time.perf_counter() - t_q) * 1000, 1)

    t_s = time.perf_counter()
    pub_hits = reopened.query(
        organization_id=primary_org,
        query_embedding=q_emb,
        top_k=5,
        filters={"visibility": "public"},
    )
    chroma_query_ms = round((time.perf_counter() - t_s) * 1000, 1)

    # Tenant isolation check with non-existent org
    other_org_hits = reopened.query(
        organization_id="00000000-0000-0000-0000-000000000000",
        query_embedding=q_emb,
        top_k=5,
    )

    # Visibility check: query internal-only playbook topic as customer vs agent
    q_int = embedder.embed_query("internal agent courtesy credit FIN-ESC-300 escalation playbook")
    cust_int_hits = reopened.query(
        organization_id=primary_org,
        query_embedding=q_int,
        top_k=5,
        filters={"visibility": "public"},
    )
    agent_int_hits = reopened.query(
        organization_id=primary_org,
        query_embedding=q_int,
        top_k=5,
    )

    # Verify legacy local_cosine files remain unchanged
    legacy_after = {
        p.name: (p.stat().st_size, p.stat().st_mtime)
        for p in sorted(legacy_dir.glob("*.json"))
    } if legacy_dir.exists() else {}

    summary = {
        "embedding_backend": embedder.backend_name,
        "embedding_model": embedder.model_name,
        "embedding_dim": embedder.embedding_dim,
        "persist_dir": str(Path(persist_dir).resolve()),
        "collection_name": collection_name,
        "sql_documents": len(doc_ids),
        "sql_chunks": len(records),
        "count_after_first_upsert": count_after_first,
        "count_after_idempotent_reupsert": count_after_idempotent,
        "stats_after_reopen": stats,
        "timings_ms": {
            "embedder_init_ms": embed_init_ms,
            "chroma_init_ms": chroma_init_ms,
            "doc_batch_embed_ms": embed_ms,
            "doc_throughput_chunks_per_sec": round(len(records) / max(0.001, embed_ms / 1000), 1),
            "chroma_upsert_ms": upsert_ms,
            "query_embed_ms": q_embed_ms,
            "chroma_query_ms": chroma_query_ms,
        },
        "checks": {
            "count_matches_sql": stats["total_vectors"] == len(records),
            "distinct_docs_match": stats["distinct_documents"] == len(doc_ids),
            "idempotent_upsert_ok": count_after_first == count_after_idempotent == len(records),
            "public_query_top1": {
                "doc": pub_hits[0].document_name if pub_hits else None,
                "score": pub_hits[0].score if pub_hits else None,
                "chunk_id_matches_sql": (pub_hits[0].chunk_id in {r.chunk_id for r in records}) if pub_hits else False,
            },
            "tenant_isolation_ok": len(other_org_hits) == 0,
            "customer_excludes_internal": all(h.metadata.get("visibility") == "public" for h in cust_int_hits),
            "agent_retrieves_internal": any(h.metadata.get("visibility") == "internal" for h in agent_int_hits),
            "legacy_local_cosine_untouched": legacy_before == legacy_after,
        },
    }
    print(json.dumps(summary, indent=2))
    failed = [k for k, v in summary["checks"].items() if v is False]
    if failed:
        print(f"VERIFICATION FAILED: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
