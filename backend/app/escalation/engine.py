"""Automatic human escalation evaluation and support ticket creation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.entities import Conversation, KBSettings, SupportTicket


@dataclass
class EscalationDecision:
    should_escalate: bool
    reason: str = ""
    priority: str = "medium"


_SENSITIVE_ACCOUNT_RE = re.compile(
    r"\b(unauthorized|hacked|stolen|fraud|identity theft|compromised|double charged twice|chargeback|legal|lawyer)\b",
    re.I,
)


def evaluate_escalation_rules(
    *,
    query: str,
    intent: str,
    sentiment: str,
    rag_confidence: float,
    unanswered: bool,
    unanswered_streak: int,
    tool_failed: bool,
    kb_settings: KBSettings,
    has_negative_feedback: bool = False,
    tool_succeeded: bool = False,
    partially_answered: bool = False,
) -> EscalationDecision:
    """Evaluate all 8 configured escalation conditions deterministically."""
    # 1. Explicit human agent request
    if intent == "human_agent_request":
        return EscalationDecision(True, "Explicit human agent request", "high")

    # 2. Sensitive account / fraud / legal issues
    if _SENSITIVE_ACCOUNT_RE.search(query or ""):
        return EscalationDecision(True, "Sensitive account, fraud, or legal concern", "urgent")

    # 3. Failed tool execution
    if tool_failed:
        return EscalationDecision(True, "Automated business tool execution failed", "high")

    # 4. Complex / urgent complaints
    if kb_settings.auto_escalate_complaints and intent == "complaint" and sentiment in ("urgent", "negative"):
        prio = "urgent" if sentiment == "urgent" else "high"
        return EscalationDecision(True, "Customer complaint with negative/urgent sentiment", prio)

    # 5. Repeated negative customer feedback
    if kb_settings.auto_escalate_negative_feedback and has_negative_feedback:
        return EscalationDecision(True, "Negative customer feedback on previous AI response", "high")

    # 6. Repeated unanswered questions
    projected_streak = unanswered_streak + (1 if unanswered else 0)
    if projected_streak >= kb_settings.max_unanswered_before_escalation:
        return EscalationDecision(
            True,
            f"Repeated unanswered questions ({projected_streak} consecutive turns)",
            "high",
        )

    # 7. Low retrieval confidence on non-greeting knowledge queries.
    # Batch 1B: Intent exemptions for order/shipping/return apply ONLY when a tool
    # actually succeeded, so unanswered policy queries never bypass escalation.
    # Batch 1A: Partially answerable compound queries offer escalation first instead
    # of auto-creating a ticket without customer consent.
    tool_exempt = intent in ("order_inquiry", "shipping_inquiry", "return_request") and tool_succeeded
    if (
        intent != "greeting"
        and not tool_exempt
        and not partially_answered
        and rag_confidence < kb_settings.escalation_confidence_threshold
        and unanswered
    ):
        return EscalationDecision(
            True,
            f"Low RAG confidence ({rag_confidence:.2f} < {kb_settings.escalation_confidence_threshold:.2f})",
            "medium",
        )

    return EscalationDecision(False)


def _next_ticket_code(db: Session) -> str:
    count = db.execute(select(func.count(SupportTicket.id))).scalar_one() or 0
    return f"TKT-{1001 + int(count)}"


def create_escalation_ticket(
    db: Session,
    *,
    organization_id: str,
    customer_id: str,
    conversation_id: Optional[str],
    subject: str,
    escalation_reason: str,
    priority: str = "medium",
    ai_summary: str = "",
    attempted_solutions: list[str] | None = None,
    retrieved_sources: list[dict[str, Any]] | None = None,
) -> SupportTicket:
    """Create a queued (unassigned) support ticket and mark conversation as escalated."""
    # Ensure ticket code uniqueness even after deletions
    code = _next_ticket_code(db)
    suffix = 0
    while db.execute(select(SupportTicket.id).where(SupportTicket.ticket_code == code)).first():
        suffix += 1
        code = f"TKT-{int(code.split('-')[1]) + suffix}"

    ticket = SupportTicket(
        organization_id=organization_id,
        ticket_code=code,
        conversation_id=conversation_id,
        customer_id=customer_id,
        assigned_agent_id=None,  # Honestly queued until a real agent takes assignment
        subject=subject[:255],
        escalation_reason=escalation_reason[:160],
        priority=priority,
        status="open",
        ai_summary=ai_summary,
        attempted_solutions_json=attempted_solutions or [],
        retrieved_sources_json=retrieved_sources or [],
    )
    db.add(ticket)

    if conversation_id:
        conv = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.organization_id == organization_id,
            )
        ).scalar_one_or_none()
        if conv:
            conv.escalated = True
            conv.status = "escalated"

    db.commit()
    db.refresh(ticket)
    return ticket
