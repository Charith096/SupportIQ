"""Knowledge base document upload, management, reprocessing, and search endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import AuthContext, get_current_auth, record_audit_log, require_roles
from app.database.session import get_db
from app.models.entities import Document, DocumentChunk
from app.rag.ingestion import IngestionError
from app.rag.retrieval import retrieve_context
from app.schemas import (
    DocumentChunkOut,
    DocumentOut,
    DocumentUpdateRequest,
    KBSearchHit,
    KBSearchRequest,
)
from app.services.document_service import (
    DuplicateDocumentError,
    delete_document,
    index_document_bytes,
    reprocess_document,
)

router = APIRouter(prefix="/documents", tags=["Knowledge Base"])


@router.get("", response_model=list[DocumentOut])
def list_documents(
    category: str | None = None,
    status_filter: str | None = None,
    include_older_versions: bool = False,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    stmt = select(Document).where(Document.organization_id == auth.organization_id)
    if not include_older_versions:
        stmt = stmt.where(Document.is_latest.is_(True))
    if category:
        stmt = stmt.where(Document.category == category)
    if status_filter:
        stmt = stmt.where(Document.status == status_filter)
    docs = list(db.execute(stmt.order_by(Document.updated_at.desc())).scalars().all())
    return [DocumentOut.model_validate(d) for d in docs]


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    category: str = Form(default="general"),
    visibility: str = Form(default="public"),
    tags: str = Form(default=""),
    allow_duplicate: bool = Form(default=False),
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> DocumentOut:
    if visibility not in ("public", "internal"):
        raise HTTPException(status_code=400, detail="Visibility must be 'public' or 'internal'.")
    content = await file.read()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    try:
        doc = index_document_bytes(
            db,
            organization_id=auth.organization_id,
            filename=file.filename or "document.txt",
            content=content,
            title=title,
            category=category,
            visibility=visibility,
            tags=tag_list,
            uploaded_by=auth.user_id,
            allow_duplicate=allow_duplicate,
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="document.upload",
        resource_type="document",
        resource_id=doc.id,
        details={"title": doc.title, "version": doc.version, "status": doc.status, "chunks": doc.chunk_count},
    )
    return DocumentOut.model_validate(doc)


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: str,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.organization_id == auth.organization_id)
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentOut.model_validate(doc)


@router.patch("/{document_id}", response_model=DocumentOut)
def update_document_metadata(
    document_id: str,
    payload: DocumentUpdateRequest,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.organization_id == auth.organization_id)
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    re_index_needed = False
    if payload.title is not None:
        doc.title = payload.title.strip()
    if payload.category is not None and payload.category != doc.category:
        doc.category = payload.category.strip()
        re_index_needed = True
    if payload.visibility is not None and payload.visibility != doc.visibility:
        doc.visibility = payload.visibility
        re_index_needed = True
    if payload.tags is not None:
        doc.tags_json = payload.tags
    db.commit()
    if re_index_needed:
        doc = reprocess_document(db, doc)
    else:
        db.refresh(doc)

    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="document.update",
        resource_type="document",
        resource_id=doc.id,
    )
    return DocumentOut.model_validate(doc)


@router.post("/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_doc(
    document_id: str,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.organization_id == auth.organization_id)
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    updated = reprocess_document(db, doc)
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="document.reprocess",
        resource_type="document",
        resource_id=doc.id,
        details={"status": updated.status, "chunks": updated.chunk_count},
    )
    return DocumentOut.model_validate(updated)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    document_id: str,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> None:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.organization_id == auth.organization_id)
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    title = doc.title
    delete_document(db, doc)
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="document.delete",
        resource_type="document",
        resource_id=document_id,
        details={"title": title},
    )


@router.get("/{document_id}/chunks", response_model=list[DocumentChunkOut])
def list_document_chunks(
    document_id: str,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[DocumentChunkOut]:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.organization_id == auth.organization_id)
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = list(
        db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id, DocumentChunk.organization_id == auth.organization_id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).scalars().all()
    )
    return [DocumentChunkOut.model_validate(c) for c in chunks]


@router.post("/search", response_model=list[KBSearchHit])
def search_indexed_documents(
    payload: KBSearchRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> list[KBSearchHit]:
    result = retrieve_context(
        db,
        organization_id=auth.organization_id,
        query=payload.query,
        role=auth.role,
        mode=payload.mode,
        top_k_final=payload.top_k,
        category=payload.category,
        document_id=payload.document_id,
        min_relevance_score=0.05,
    )
    return [
        KBSearchHit(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_name=c.document_name,
            section_heading=c.section_heading,
            page_number=c.page_number,
            content=c.content,
            dense_score=c.dense_score,
            bm25_score=c.bm25_score,
            rrf_score=c.rrf_score,
            rerank_score=c.rerank_score,
            version=c.version,
            category=c.category,
        )
        for c in result.chunks
    ]
