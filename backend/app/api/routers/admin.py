"""Admin analytics, settings, audit logs, tool logs, catalog, and RAG evaluation endpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.orchestrator import get_or_create_kb_settings
from app.api.deps import AuthContext, get_current_auth, record_audit_log, require_roles
from app.core.cache import get_cache
from app.core.config import get_settings
from app.core.security import mask_secret_status
from app.database.session import get_db
from app.models.entities import (
    AuditLog,
    Conversation,
    CustomerFeedback,
    Document,
    EvaluationRun,
    Message,
    Order,
    Product,
    SupportTicket,
    ToolExecutionLog,
)
from app.rag.embeddings import get_embedding_provider, get_vector_store
from app.rag.evaluation import run_rag_evaluation
from app.rag.generation import get_llm_status
from app.rag.reranking import get_reranker
from app.schemas import (
    EvaluationRunOut,
    EvaluationRunRequest,
    KBSettingsOut,
    KBSettingsUpdateRequest,
    OrderOut,
    ProductOut,
)

router = APIRouter(tags=["Admin, Analytics & Evaluation"])


# ---------- Analytics ----------

@router.get("/analytics/overview")
def analytics_overview(
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    org_id = auth.organization_id
    total_conversations = int(
        db.execute(select(func.count(Conversation.id)).where(Conversation.organization_id == org_id)).scalar_one() or 0
    )
    total_messages = int(
        db.execute(select(func.count(Message.id)).where(Message.organization_id == org_id)).scalar_one() or 0
    )
    escalated_conversations = int(
        db.execute(
            select(func.count(Conversation.id)).where(
                Conversation.organization_id == org_id,
                Conversation.escalated.is_(True),
            )
        ).scalar_one() or 0
    )
    ai_resolved = max(0, total_conversations - escalated_conversations)
    open_tickets = int(
        db.execute(
            select(func.count(SupportTicket.id)).where(
                SupportTicket.organization_id == org_id,
                SupportTicket.status.notin_(("resolved", "closed")),
            )
        ).scalar_one() or 0
    )
    avg_latency = db.execute(
        select(func.avg(Message.latency_ms)).where(
            Message.organization_id == org_id,
            Message.role == "assistant",
            Message.latency_ms.is_not(None),
        )
    ).scalar_one()
    fb_pos = int(
        db.execute(
            select(func.count(CustomerFeedback.id)).where(
                CustomerFeedback.organization_id == org_id,
                CustomerFeedback.rating == 1,
            )
        ).scalar_one() or 0
    )
    fb_total = int(
        db.execute(
            select(func.count(CustomerFeedback.id)).where(CustomerFeedback.organization_id == org_id)
        ).scalar_one() or 0
    )
    indexed_docs = int(
        db.execute(
            select(func.count(Document.id)).where(
                Document.organization_id == org_id,
                Document.is_latest.is_(True),
                Document.status == "indexed",
            )
        ).scalar_one() or 0
    )
    csat = round((fb_pos / fb_total) * 100, 1) if fb_total > 0 else 0.0
    ai_resolution_rate = round((ai_resolved / total_conversations) * 100, 1) if total_conversations > 0 else 0.0
    escalation_rate = round((escalated_conversations / total_conversations) * 100, 1) if total_conversations > 0 else 0.0

    return {
        "total_conversations": total_conversations,
        "total_messages": total_messages,
        "ai_resolved_conversations": ai_resolved,
        "human_escalated_conversations": escalated_conversations,
        "open_support_tickets": open_tickets,
        "avg_response_time_ms": round(float(avg_latency or 0), 1),
        "csat_score": csat,
        "ai_resolution_rate": ai_resolution_rate,
        "escalation_rate": escalation_rate,
        "indexed_documents": indexed_docs,
        "feedback_count": fb_total,
    }


@router.get("/analytics/timeseries")
def analytics_timeseries(
    days: int = 14,
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    days = max(3, min(days, 90))
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days - 1)
    convs = list(
        db.execute(
            select(Conversation).where(
                Conversation.organization_id == auth.organization_id,
                Conversation.created_at >= start.replace(hour=0, minute=0, second=0, microsecond=0),
            )
        ).scalars().all()
    )
    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"conversations": 0, "escalated": 0, "ai_resolved": 0})
    for i in range(days):
        day_str = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        buckets[day_str] = {"conversations": 0, "escalated": 0, "ai_resolved": 0}
    for c in convs:
        key = c.created_at.strftime("%Y-%m-%d")
        if key in buckets:
            buckets[key]["conversations"] += 1
            if c.escalated:
                buckets[key]["escalated"] += 1
            else:
                buckets[key]["ai_resolved"] += 1
    return [{"date": day, **vals} for day, vals in sorted(buckets.items())]


@router.get("/analytics/intents")
def analytics_intents(
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.execute(
        select(Message.intent).where(
            Message.organization_id == auth.organization_id,
            Message.role == "assistant",
            Message.intent.is_not(None),
        )
    ).scalars().all()
    counter = Counter(rows)
    return [{"intent": k, "count": v} for k, v in counter.most_common(12)]


@router.get("/analytics/faqs")
def analytics_faqs(
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.execute(
        select(Message.content).where(
            Message.organization_id == auth.organization_id,
            Message.role == "user",
        )
    ).scalars().all()
    counter = Counter(" ".join(r.strip().split()) for r in rows if r and len(r.strip()) > 6)
    return [{"question": q, "count": c} for q, c in counter.most_common(10)]


@router.get("/analytics/unanswered")
def analytics_unanswered(
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    assistant_msgs = list(
        db.execute(
            select(Message)
            .where(
                Message.organization_id == auth.organization_id,
                Message.role == "assistant",
                Message.unanswered.is_(True),
            )
            .order_by(Message.created_at.desc())
            .limit(25)
        ).scalars().all()
    )
    items: list[dict[str, Any]] = []
    for am in assistant_msgs:
        prev_q = db.execute(
            select(Message.content)
            .where(
                Message.conversation_id == am.conversation_id,
                Message.role == "user",
                Message.created_at <= am.created_at,
            )
            .order_by(Message.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        items.append({
            "message_id": am.id,
            "conversation_id": am.conversation_id,
            "question": prev_q or "Unknown question",
            "confidence": am.rag_confidence,
            "created_at": am.created_at,
        })
    return items


@router.get("/analytics/feedback")
def analytics_feedback(
    auth: AuthContext = Depends(require_roles("agent", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.execute(
        select(CustomerFeedback.rating).where(CustomerFeedback.organization_id == auth.organization_id)
    ).scalars().all()
    positive = sum(1 for r in rows if r == 1)
    negative = sum(1 for r in rows if r == -1)
    return {
        "positive": positive,
        "negative": negative,
        "total": len(rows),
        "distribution": [
            {"label": "Helpful", "count": positive},
            {"label": "Needs Improvement", "count": negative},
        ],
    }


# ---------- Settings (secrets never exposed) ----------

def _serialize_settings(row) -> KBSettingsOut:  # type: ignore[no-untyped-def]
    app_settings = get_settings()
    llm_info = get_llm_status()
    return KBSettingsOut(
        llm_provider=row.llm_provider,
        llm_model=row.llm_model,
        embedding_provider=row.embedding_provider,
        chunk_strategy=row.chunk_strategy,
        chunk_size=row.chunk_size,
        chunk_overlap=row.chunk_overlap,
        top_k_dense=row.top_k_dense,
        top_k_bm25=row.top_k_bm25,
        top_k_final=row.top_k_final,
        hybrid_alpha=row.hybrid_alpha,
        min_relevance_score=row.min_relevance_score,
        escalation_confidence_threshold=row.escalation_confidence_threshold,
        max_unanswered_before_escalation=row.max_unanswered_before_escalation,
        auto_escalate_complaints=row.auto_escalate_complaints,
        auto_escalate_negative_feedback=row.auto_escalate_negative_feedback,
        gemini_api_key_status=mask_secret_status(app_settings.gemini_api_key),
        active_llm_mode=llm_info["llm_mode"],
        active_embedding_backend=get_embedding_provider().backend_name,
        active_vector_store=get_vector_store().backend_name,
        active_reranker_backend=get_reranker().backend_name,
        cache_backend=get_cache().backend_name,
        updated_at=row.updated_at,
    )


@router.get("/settings", response_model=KBSettingsOut)
def get_kb_settings(
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> KBSettingsOut:
    row = get_or_create_kb_settings(db, auth.organization_id)
    return _serialize_settings(row)


@router.patch("/settings", response_model=KBSettingsOut)
def update_kb_settings(
    payload: KBSettingsUpdateRequest,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> KBSettingsOut:
    row = get_or_create_kb_settings(db, auth.organization_id)
    updates = payload.model_dump(exclude_none=True)
    for field_name, val in updates.items():
        setattr(row, field_name, val)
    db.commit()
    db.refresh(row)
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="settings.update",
        resource_type="kb_settings",
        resource_id=row.id,
        details={"fields": list(updates.keys())},
    )
    return _serialize_settings(row)


# ---------- Logs & Business Records ----------

@router.get("/audit-logs")
def list_audit_logs(
    limit: int = 50,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.execute(
        select(AuditLog)
        .where(AuditLog.organization_id == auth.organization_id)
        .order_by(AuditLog.created_at.desc())
        .limit(min(limit, 200))
    ).scalars().all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "action": r.action,
            "resource_type": r.resource_type,
            "resource_id": r.resource_id,
            "details": r.details_json,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/tool-logs")
def list_tool_logs(
    limit: int = 50,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.execute(
        select(ToolExecutionLog)
        .where(ToolExecutionLog.organization_id == auth.organization_id)
        .order_by(ToolExecutionLog.created_at.desc())
        .limit(min(limit, 200))
    ).scalars().all()
    return [
        {
            "id": r.id,
            "tool_name": r.tool_name,
            "arguments": r.arguments_json,
            "result_summary": r.result_summary_json,
            "status": r.status,
            "latency_ms": r.latency_ms,
            "requires_confirmation": r.requires_confirmation,
            "confirmed": r.confirmed,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/products", response_model=list[ProductOut])
def list_products(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> list[ProductOut]:
    rows = db.execute(
        select(Product).where(Product.organization_id == auth.organization_id).order_by(Product.name.asc())
    ).scalars().all()
    return [ProductOut.model_validate(r) for r in rows]


@router.get("/orders/{order_number}", response_model=OrderOut)
def get_order(
    order_number: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> OrderOut:
    norm = order_number.strip().upper()
    order = db.execute(
        select(Order).where(Order.organization_id == auth.organization_id, Order.order_number == norm)
    ).scalar_one_or_none()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    if auth.role == "customer" and order.customer_id != auth.user_id and order.customer_email.lower() != auth.email.lower():
        raise HTTPException(status_code=403, detail="You do not have access to this order.")
    return OrderOut.model_validate(order)


# ---------- Evaluation ----------

@router.post("/evaluation/run", response_model=EvaluationRunOut)
def trigger_evaluation(
    payload: EvaluationRunRequest,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> EvaluationRunOut:
    try:
        run = run_rag_evaluation(
            db,
            organization_id=auth.organization_id,
            run_name=payload.run_name,
            mode=payload.mode,
            top_k=payload.top_k,
            created_by=auth.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    record_audit_log(
        db,
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        action="evaluation.run",
        resource_type="evaluation_run",
        resource_id=run.id,
        details={"mode": run.mode, "pass_rate": run.metrics_json.get("pass_rate")},
    )
    return EvaluationRunOut.model_validate(run)


@router.get("/evaluation/runs", response_model=list[EvaluationRunOut])
def list_evaluation_runs(
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> list[EvaluationRunOut]:
    rows = db.execute(
        select(EvaluationRun)
        .where(EvaluationRun.organization_id == auth.organization_id)
        .order_by(EvaluationRun.created_at.desc())
        .limit(20)
    ).scalars().all()
    return [EvaluationRunOut.model_validate(r) for r in rows]


@router.get("/evaluation/runs/{run_id}", response_model=EvaluationRunOut)
def get_evaluation_run(
    run_id: str,
    auth: AuthContext = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> EvaluationRunOut:
    run = db.execute(
        select(EvaluationRun).where(
            EvaluationRun.id == run_id,
            EvaluationRun.organization_id == auth.organization_id,
        )
    ).scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return EvaluationRunOut.model_validate(run)
