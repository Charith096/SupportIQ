"""Document ingestion, versioning, chunking, embedding, and vector indexing service."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.orchestrator import get_or_create_kb_settings
from app.core.logging import get_logger
from app.models.entities import Document, DocumentChunk
from app.rag.chunking import chunk_sections
from app.rag.embeddings import (
    VectorRecord,
    get_embedding_provider,
    get_vector_store,
    make_vector_id,
    validate_and_normalize_embedding,
)
from app.rag.ingestion import (
    IngestionError,
    extract_document,
    save_upload_bytes,
)

logger = get_logger(__name__)


class DuplicateDocumentError(IngestionError):
    """Raised when an identical document hash is already indexed for this organization."""


def index_document_bytes(
    db: Session,
    *,
    organization_id: str,
    filename: str,
    content: bytes,
    title: Optional[str] = None,
    category: str = "general",
    visibility: str = "public",
    tags: Optional[list[str]] = None,
    uploaded_by: Optional[str] = None,
    allow_duplicate: bool = False,
) -> Document:
    """Validate, persist, chunk, embed, and safely index an uploaded document.

    Old document versions remain `is_latest=True` and searchable until the replacement
    version's vectors are embedded, validated, upserted, and verified.
    """
    extracted = extract_document(filename, content)

    if not allow_duplicate:
        existing_same_hash = db.execute(
            select(Document).where(
                Document.organization_id == organization_id,
                Document.sha256_hash == extracted.sha256_hash,
                Document.is_latest.is_(True),
            )
        ).scalar_one_or_none()
        if existing_same_hash:
            raise DuplicateDocumentError(
                f"Duplicate document detected: identical content already exists as '{existing_same_hash.title}' (v{existing_same_hash.version})."
            )

    doc_title = (title or extracted.title_hint).strip()[:255]
    ext = Path(extracted.filename).suffix.lower()
    storage_path = save_upload_bytes(content, ext, organization_id)

    prev_max = db.execute(
        select(func.max(Document.version)).where(
            Document.organization_id == organization_id,
            Document.title == doc_title,
        )
    ).scalar_one_or_none()
    next_version = (int(prev_max) + 1) if prev_max else 1

    old_docs = list(
        db.execute(
            select(Document).where(
                Document.organization_id == organization_id,
                Document.title == doc_title,
                Document.is_latest.is_(True),
            )
        ).scalars().all()
    )

    # Keep new version non-latest until embedding, upsert, and verification succeed.
    doc = Document(
        organization_id=organization_id,
        title=doc_title,
        filename=extracted.filename,
        storage_path=storage_path,
        mime_type=extracted.mime_type,
        file_size=extracted.file_size,
        sha256_hash=extracted.sha256_hash,
        version=next_version,
        is_latest=False,
        status="processing",
        visibility=visibility,
        category=category or "general",
        tags_json=tags or [],
        uploaded_by=uploaded_by,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        _chunk_and_index(
            db,
            doc,
            extracted.sections,
            promote_as_latest=True,
            old_docs=old_docs,
        )
    except Exception as exc:
        logger.exception("Document indexing failed for %s; previous versions preserved.", doc.id)
        db.rollback()
        failed_doc = db.get(Document, doc.id)
        if failed_doc is not None:
            failed_doc.status = "failed"
            failed_doc.is_latest = False
            failed_doc.error_message = str(exc)
            db.commit()
            db.refresh(failed_doc)
            return failed_doc
        raise

    return doc


def _chunk_and_index(
    db: Session,
    doc: Document,
    sections,  # type: ignore[no-untyped-def]
    *,
    promote_as_latest: bool = False,
    old_docs: Optional[list[Document]] = None,
) -> None:
    """Safely replace chunks and vectors: prepare -> embed & validate -> upsert & verify -> DB commit -> cleanup."""
    kb_settings = get_or_create_kb_settings(db, doc.organization_id)
    embedder = get_embedding_provider()
    vector_store = get_vector_store()

    # Stage 1: Chunking (do not touch existing DB chunks or vectors yet)
    chunk_payloads = chunk_sections(
        sections,
        document_id=doc.id,
        document_name=doc.title,
        organization_id=doc.organization_id,
        version=doc.version,
        strategy=kb_settings.chunk_strategy,
        chunk_size=kb_settings.chunk_size,
        chunk_overlap=kb_settings.chunk_overlap,
        category=doc.category,
        visibility=doc.visibility,
    )
    if not chunk_payloads:
        raise IngestionError("Chunking produced zero usable chunks.")

    # Stage 2: Embed & validate vectors before any destructive change
    texts = [cp.content for cp in chunk_payloads]
    raw_embeddings = embedder.embed_documents(texts)
    if len(raw_embeddings) != len(chunk_payloads):
        raise IngestionError(
            f"Embedding count mismatch: expected {len(chunk_payloads)}, got {len(raw_embeddings)}."
        )
    expected_dim = getattr(embedder, "embedding_dim", None)
    validated_embeddings = [
        validate_and_normalize_embedding(emb, expected_dim=expected_dim)
        for emb in raw_embeddings
    ]

    # Snapshot existing vector IDs so stale slots can be removed ONLY after DB commit
    previous_vec_ids = set(vector_store.get_ids_by_document(doc.organization_id, doc.id))

    chunk_rows: list[DocumentChunk] = []
    vector_records: list[VectorRecord] = []
    new_vec_ids: list[str] = []

    for cp, emb in zip(chunk_payloads, validated_embeddings):
        chunk_id = str(uuid.uuid4())
        vec_id = make_vector_id(doc.organization_id, doc.id, doc.version, cp.chunk_index)
        chunk_rows.append(
            DocumentChunk(
                id=chunk_id,
                organization_id=doc.organization_id,
                document_id=doc.id,
                chunk_index=cp.chunk_index,
                content=cp.content,
                page_number=cp.page_number,
                section_heading=cp.section_heading,
                token_count=cp.token_count,
                version=doc.version,
                metadata_json=cp.metadata,
            )
        )
        vector_records.append(
            VectorRecord(
                chunk_id=chunk_id,
                vector_id=vec_id,
                organization_id=doc.organization_id,
                document_id=doc.id,
                document_name=doc.title,
                content=cp.content,
                embedding=emb,
                metadata={
                    "page_number": cp.page_number,
                    "section_heading": cp.section_heading,
                    "version": doc.version,
                    "document_version": doc.version,
                    "chunk_index": cp.chunk_index,
                    "source_filename": doc.filename,
                    "category": doc.category,
                    "visibility": doc.visibility,
                    "tenant_id": doc.organization_id,
                    "embedding_model": getattr(embedder, "model_name", embedder.backend_name),
                },
            )
        )
        new_vec_ids.append(vec_id)

    new_vec_id_set = set(new_vec_ids)
    newly_added_vec_ids = list(new_vec_id_set - previous_vec_ids)

    # Stage 3: Upsert and verify replacement vectors BEFORE mutating SQL rows or deleting old versions
    try:
        vector_store.upsert(vector_records)
        stored_ids = set(vector_store.get_ids_by_document(doc.organization_id, doc.id))
        missing = new_vec_id_set - stored_ids
        if missing:
            raise IngestionError(
                f"Vector verification failed: {len(missing)} of {len(new_vec_ids)} vectors missing after upsert."
            )
    except Exception:
        if newly_added_vec_ids:
            try:
                vector_store.delete_by_ids(newly_added_vec_ids)
            except Exception as cleanup_exc:
                logger.warning("Failed to roll back partial vectors for %s: %s", doc.id, cleanup_exc)
        raise

    # Stage 4: Commit SQL state atomically (swap chunks + promote latest version)
    try:
        existing_chunks = list(
            db.execute(select(DocumentChunk).where(DocumentChunk.document_id == doc.id)).scalars().all()
        )
        for existing_chunk in existing_chunks:
            db.delete(existing_chunk)
        db.flush()

        for row in chunk_rows:
            db.add(row)

        doc.chunk_count = len(vector_records)
        doc.status = "indexed"
        doc.error_message = None

        if promote_as_latest:
            if old_docs:
                for old_doc in old_docs:
                    if old_doc.id != doc.id:
                        old_doc.is_latest = False
            doc.is_latest = True

        db.commit()
        db.refresh(doc)
    except Exception:
        db.rollback()
        if newly_added_vec_ids:
            try:
                vector_store.delete_by_ids(newly_added_vec_ids)
            except Exception as cleanup_exc:
                logger.warning("Failed to clean up uncommitted vectors for %s: %s", doc.id, cleanup_exc)
        raise

    # Stage 5: Post-commit cleanup of stale chunks & superseded document vectors
    stale_vec_ids = list(previous_vec_ids - new_vec_id_set)
    if stale_vec_ids:
        try:
            vector_store.delete_by_ids(stale_vec_ids)
        except Exception as exc:
            logger.warning("Post-commit stale vector cleanup failed for %s: %s", doc.id, exc)

    if old_docs:
        for old_doc in old_docs:
            if old_doc.id != doc.id:
                try:
                    vector_store.delete_by_document(doc.organization_id, old_doc.id)
                except Exception as exc:
                    logger.warning(
                        "Post-commit vector cleanup failed for superseded doc %s: %s",
                        old_doc.id,
                        exc,
                    )


def reprocess_document(db: Session, doc: Document) -> Document:
    """Re-extract, re-chunk, and re-embed an existing document safely without wiping active data on failure."""
    path = Path(doc.storage_path)
    if not path.exists():
        doc.status = "failed"
        doc.error_message = "Source file is missing from storage."
        db.commit()
        return doc

    prev_status = doc.status
    try:
        extracted = extract_document(doc.filename, path.read_bytes())
        _chunk_and_index(db, doc, extracted.sections, promote_as_latest=False, old_docs=None)
    except Exception as exc:
        logger.exception("Document reprocess failed for %s; preserving prior chunk rows if present.", doc.id)
        db.rollback()
        refreshed = db.get(Document, doc.id)
        if refreshed is not None:
            refreshed.error_message = str(exc)
            # Only mark failed if no indexed chunks remain; otherwise surface error clearly while keeping prior state traceable.
            refreshed.status = "failed" if prev_status != "indexed" or refreshed.chunk_count == 0 else prev_status
            db.commit()
            db.refresh(refreshed)
            return refreshed
    return doc


def delete_document(db: Session, doc: Document) -> None:
    """Delete document row, relational chunks, vectors, and stored source file."""
    vector_store = get_vector_store()
    vector_store.delete_by_document(doc.organization_id, doc.id)
    path = Path(doc.storage_path)
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass
    db.delete(doc)
    db.commit()
