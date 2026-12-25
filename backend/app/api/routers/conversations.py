"""Conversation management, chat turn execution, regenerate, clear, and feedback endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.orchestrator import get_or_create_kb_settings, run_chat_turn
from app.api.deps import AuthContext, enforce_rate_limit, get_current_auth
from app.core.config import get_settings
from app.database.session import get_db
from app.escalation.engine import create_escalation_ticket
from app.models.entities import Conversation, CustomerFeedback, Message
from app.rag.generation import LLMProviderError
from app.schemas import (
    ChatTurnResponse,
    ConversationCreateRequest,
    ConversationDetailOut,
    ConversationOut,
    ConversationUpdateRequest,
    FeedbackRequest,
    MessageOut,
    MessageSendRequest,
)

router = APIRouter(prefix="/conversations", tags=["Conversations & Chat"])
_settings = get_settings()


def _get_authorized_conversation(db: Session, auth: AuthContext, conversation_id: str) -> Conversation:
    conv = db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.organization_id == auth.organization_id,
        )
    ).scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if auth.role == "customer" and conv.user_id != auth.user_id:
        raise HTTPException(status_code=403, detail="You do not have access to this conversation.")
    return conv


def _serialize_conversation(db: Session, conv: Conversation) -> ConversationOut:
    count = db.execute(select(func.count(Message.id)).where(Message.conversation_id == conv.id)).scalar_one() or 0
    return ConversationOut(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        summary=conv.summary,
        status=conv.status,
        unanswered_streak=conv.unanswered_streak,
        escalated=conv.escalated,
        last_intent=conv.last_intent,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        message_count=int(count),
    )


def _serialize_messages(db: Session, auth: AuthContext, messages: list[Message]) -> list[MessageOut]:
    if not messages:
        return []
    msg_ids = [m.id for m in messages]
    fb_rows = db.execute(
        select(CustomerFeedback.message_id, CustomerFeedback.rating).where(
            CustomerFeedback.message_id.in_(msg_ids),
            CustomerFeedback.user_id == auth.user_id,
        )
    ).all()
    fb_map = {mid: rating for mid, rating in fb_rows}
    out: list[MessageOut] = []
    for m in messages:
        item = MessageOut.model_validate(m)
        item.user_feedback = fb_map.get(m.id)
        out.append(item)
    return out


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> list[ConversationOut]:
    stmt = select(Conversation).where(Conversation.organization_id == auth.organization_id)
    if auth.role == "customer":
        stmt = stmt.where(Conversation.user_id == auth.user_id)
    convs = list(db.execute(stmt.order_by(Conversation.updated_at.desc()).limit(100)).scalars().all())
    return [_serialize_conversation(db, c) for c in convs]


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: ConversationCreateRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = Conversation(
        organization_id=auth.organization_id,
        user_id=auth.user_id,
        title=(payload.title or "New Conversation").strip(),
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return _serialize_conversation(db, conv)


@router.get("/{conversation_id}", response_model=ConversationDetailOut)
def get_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> ConversationDetailOut:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    messages = list(
        db.execute(
            select(Message)
            .where(Message.conversation_id == conv.id, Message.organization_id == auth.organization_id)
            .order_by(Message.created_at.asc())
        ).scalars().all()
    )
    base = _serialize_conversation(db, conv)
    return ConversationDetailOut(**base.model_dump(), messages=_serialize_messages(db, auth, messages))


@router.patch("/{conversation_id}", response_model=ConversationOut)
def update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    if payload.title is not None:
        conv.title = payload.title.strip()
    if payload.status is not None:
        conv.status = payload.status
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conv)
    return _serialize_conversation(db, conv)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> None:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    db.delete(conv)
    db.commit()


@router.post("/{conversation_id}/clear", response_model=ConversationOut)
def clear_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    for msg in list(conv.messages):
        db.delete(msg)
    conv.summary = ""
    conv.unanswered_streak = 0
    conv.escalated = False
    conv.status = "active"
    conv.last_intent = None
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conv)
    return _serialize_conversation(db, conv)


@router.post(
    "/{conversation_id}/messages",
    response_model=ChatTurnResponse,
    dependencies=[Depends(enforce_rate_limit("chat", _settings.rate_limit_chat_per_minute))],
)
def send_message(
    conversation_id: str,
    payload: MessageSendRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> ChatTurnResponse:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    user_text = payload.content.strip()

    user_msg = Message(
        organization_id=auth.organization_id,
        conversation_id=conv.id,
        role="user",
        content=user_text,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    try:
        outcome = run_chat_turn(
            db,
            conversation=conv,
            user_query=user_text,
            user_id=auth.user_id,
            user_email=auth.email,
            role=auth.role,
            confirm_action=payload.confirm_action,
            current_user_message_id=user_msg.id,
        )
    except LLMProviderError as exc:
        db.delete(user_msg)
        db.commit()
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc

    # Stamp detected intent onto the user message too for clean analytics
    user_msg.intent = outcome.intent
    user_msg.intent_confidence = outcome.intent_confidence

    assistant_msg = Message(
        organization_id=auth.organization_id,
        conversation_id=conv.id,
        role="assistant",
        content=outcome.answer,
        intent=outcome.intent,
        intent_confidence=outcome.intent_confidence,
        rewritten_query=outcome.rewritten_query,
        rag_confidence=outcome.rag_confidence,
        generation_mode=outcome.generation_mode,
        citations_json=outcome.citations,
        retrieval_trace_json=outcome.retrieval_trace,
        latency_ms=outcome.latency_ms,
        escalated=outcome.escalated,
        unanswered=outcome.unanswered,
    )
    db.add(assistant_msg)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)
    db.refresh(conv)

    return ChatTurnResponse(
        user_message=MessageOut.model_validate(user_msg),
        assistant_message=MessageOut.model_validate(assistant_msg),
        conversation=_serialize_conversation(db, conv),
        escalated_ticket_code=outcome.escalated_ticket_code,
    )


@router.post("/{conversation_id}/messages/{message_id}/regenerate", response_model=MessageOut)
def regenerate_message(
    conversation_id: str,
    message_id: str,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> MessageOut:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    target = db.execute(
        select(Message).where(
            Message.id == message_id,
            Message.conversation_id == conv.id,
            Message.organization_id == auth.organization_id,
            Message.role == "assistant",
        )
    ).scalar_one_or_none()
    if not target:
        raise HTTPException(status_code=404, detail="Assistant message not found.")

    # Find immediately preceding user message
    prev_user = db.execute(
        select(Message)
        .where(
            Message.conversation_id == conv.id,
            Message.role == "user",
            Message.created_at <= target.created_at,
        )
        .order_by(Message.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if not prev_user:
        raise HTTPException(status_code=400, detail="Could not locate the customer prompt to regenerate.")

    try:
        outcome = run_chat_turn(
            db,
            conversation=conv,
            user_query=prev_user.content,
            user_id=auth.user_id,
            user_email=auth.email,
            role=auth.role,
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    target.content = outcome.answer
    target.intent = outcome.intent
    target.intent_confidence = outcome.intent_confidence
    target.rewritten_query = outcome.rewritten_query
    target.rag_confidence = outcome.rag_confidence
    target.generation_mode = outcome.generation_mode
    target.citations_json = outcome.citations
    target.retrieval_trace_json = outcome.retrieval_trace
    target.latency_ms = outcome.latency_ms
    target.unanswered = outcome.unanswered
    db.commit()
    db.refresh(target)
    return MessageOut.model_validate(target)


@router.post("/{conversation_id}/messages/{message_id}/feedback", status_code=status.HTTP_201_CREATED)
def submit_feedback(
    conversation_id: str,
    message_id: str,
    payload: FeedbackRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    conv = _get_authorized_conversation(db, auth, conversation_id)
    msg = db.execute(
        select(Message).where(
            Message.id == message_id,
            Message.conversation_id == conv.id,
            Message.organization_id == auth.organization_id,
        )
    ).scalar_one_or_none()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found.")

    existing = db.execute(
        select(CustomerFeedback).where(
            CustomerFeedback.message_id == message_id,
            CustomerFeedback.user_id == auth.user_id,
        )
    ).scalar_one_or_none()
    if existing:
        existing.rating = payload.rating
        existing.comment = payload.comment
    else:
        db.add(
            CustomerFeedback(
                organization_id=auth.organization_id,
                message_id=message_id,
                conversation_id=conv.id,
                user_id=auth.user_id,
                rating=payload.rating,
                comment=payload.comment,
            )
        )
    db.commit()

    ticket_code = None
    kb_settings = get_or_create_kb_settings(db, auth.organization_id)
    if payload.rating == -1 and kb_settings.auto_escalate_negative_feedback and not conv.escalated:
        ticket = create_escalation_ticket(
            db,
            organization_id=auth.organization_id,
            customer_id=conv.user_id,
            conversation_id=conv.id,
            subject=f"Negative feedback review: {conv.title}",
            escalation_reason="Negative customer feedback on AI response",
            priority="high",
            ai_summary=payload.comment or "Customer submitted thumbs-down feedback.",
            attempted_solutions=[msg.content[:280]],
            retrieved_sources=msg.citations_json or [],
        )
        ticket_code = ticket.ticket_code

    return {"status": "recorded", "rating": payload.rating, "escalated_ticket_code": ticket_code}
