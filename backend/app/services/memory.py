"""Token-aware conversation memory manager with short-term window and rolling summaries."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import Conversation, Message
from app.rag.chunking import estimate_tokens

SHORT_TERM_TOKEN_BUDGET = 1400
SUMMARY_TRIGGER_MESSAGES = 8


def generate_conversation_title(first_message: str) -> str:
    cleaned = " ".join((first_message or "").strip().split())
    if not cleaned:
        return "New Conversation"
    if len(cleaned) <= 56:
        return cleaned[0].upper() + cleaned[1:]
    truncated = cleaned[:53].rsplit(" ", 1)[0]
    return f"{truncated[0].upper() + truncated[1:]}..."


def load_memory_context(
    db: Session,
    *,
    conversation: Conversation,
    token_budget: int = SHORT_TERM_TOKEN_BUDGET,
) -> tuple[str, list[dict[str, str]]]:
    """Return (long_term_summary, short_term_recent_messages) respecting a strict token budget."""
    stmt = (
        select(Message)
        .where(
            Message.organization_id == conversation.organization_id,
            Message.conversation_id == conversation.id,
        )
        .order_by(Message.created_at.desc())
        .limit(24)
    )
    rows = list(db.execute(stmt).scalars().all())
    rows.reverse()

    selected: list[dict[str, str]] = []
    running_tokens = 0
    for msg in reversed(rows):
        cost = estimate_tokens(msg.content) + 8
        if selected and running_tokens + cost > token_budget:
            break
        selected.append({"role": msg.role, "content": msg.content})
        running_tokens += cost
    selected.reverse()

    return (conversation.summary or "").strip(), selected


def refresh_conversation_summary(db: Session, conversation: Conversation) -> str:
    """Build a compact extractive rolling summary once older messages exit the immediate window."""
    stmt = (
        select(Message)
        .where(
            Message.organization_id == conversation.organization_id,
            Message.conversation_id == conversation.id,
        )
        .order_by(Message.created_at.asc())
    )
    all_messages = list(db.execute(stmt).scalars().all())
    if len(all_messages) < SUMMARY_TRIGGER_MESSAGES:
        return conversation.summary or ""

    older = all_messages[:-4]
    topics: list[str] = []
    intents_seen: list[str] = []
    escalated_note = "Escalated to human support queue." if conversation.escalated else ""

    for msg in older:
        if msg.role == "user":
            snippet = " ".join(msg.content.split())[:110]
            if snippet:
                topics.append(snippet)
        if msg.intent and msg.intent not in intents_seen and msg.intent != "greeting":
            intents_seen.append(msg.intent)

    parts: list[str] = []
    if intents_seen:
        parts.append(f"Intents discussed: {', '.join(intents_seen[-5:])}.")
    if topics:
        parts.append("Key customer requests: " + " | ".join(topics[-4:]))
    if escalated_note:
        parts.append(escalated_note)

    summary = " ".join(parts)[:1000]
    conversation.summary = summary
    db.commit()
    return summary
