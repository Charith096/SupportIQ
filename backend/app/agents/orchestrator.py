"""Intent-specific chat orchestrator connecting Query Processing, Intent Classification,
Conversation Memory, Tool Calling, Hybrid RAG, Grounded Generation, and Human Escalation.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.classifier import classify_intent, rewrite_query_with_context
from app.core.security import detect_prompt_injection
from app.escalation.engine import create_escalation_ticket, evaluate_escalation_rules
from app.models.entities import Conversation, CustomerFeedback, KBSettings, Message
from app.rag.generation import generate_grounded_answer
from app.rag.retrieval import retrieve_context
from app.services.memory import (
    generate_conversation_title,
    load_memory_context,
    refresh_conversation_summary,
)
from app.tools.registry import ToolContext, execute_tool


@dataclass
class OrchestratorOutcome:
    answer: str
    intent: str
    intent_confidence: float
    rewritten_query: str
    rag_confidence: float
    generation_mode: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieval_trace: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0
    escalated: bool = False
    unanswered: bool = False
    escalated_ticket_code: Optional[str] = None


_ESCALATION_CONSENT_RE = re.compile(
    r"^\s*(?:"
    r"yes(?:\s+please)?|"
    r"yes,?\s*(?:please\s+)?(?:escalate(?:\s+(?:this|it|that))?|(?:open|create)\s+(?:a\s+)?(?:support\s+)?ticket|connect\s+me(?:\s+to\s+(?:a\s+)?(?:human|agent|specialist))?)|"
    r"please\s+(?:escalate(?:\s+(?:this|it|that))?|(?:open|create)\s+(?:a\s+)?(?:support\s+)?ticket)|"
    r"escalate(?:\s+(?:this|it|that|please))?|"
    r"(?:open|create)\s+(?:a\s+)?(?:support\s+)?ticket"
    r")\s*[.!?]*\s*$",
    re.I,
)

_ESCALATION_DECLINE_RE = re.compile(
    r"^\s*(?:"
    r"no,?\s*(?:thanks|thank\s+you)(?:,?\s*(?:that'?s\s+all|i'?m\s+good|not\s+now|no\s+need))?|"
    r"no(?:\s+need)?|"
    r"no,?\s*(?:that'?s\s+all|i'?m\s+good|do\s+not\s+escalate|don'?t\s+escalate|please\s+don'?t|not\s+now)|"
    r"nope|not\s+now|never\s*mind|maybe\s+later|skip|decline|"
    r"(?:please\s+)?(?:do\s+not|don'?t)\s+escalate(?:\s+(?:this|it|that))?"
    r")\s*[.!?]*\s*$",
    re.I,
)


def _get_pending_escalation_offer(
    db: Session,
    conversation: Conversation,
    *,
    user_id: str,
    role: str,
    current_user_message_id: Optional[str] = None,
) -> Optional[Message]:
    """Return the latest assistant message if it holds an active, customer-owned escalation offer."""
    if role != "customer" or conversation.user_id != user_id or conversation.escalated:
        return None
    last_assistant = db.execute(
        select(Message)
        .where(
            Message.organization_id == conversation.organization_id,
            Message.conversation_id == conversation.id,
            Message.role == "assistant",
        )
        .order_by(Message.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if not last_assistant:
        return None
    trace = last_assistant.retrieval_trace_json or {}
    if not trace.get("escalation_offered") or trace.get("escalation_offer_resolved"):
        return None
    # Defense-in-depth: invalidate if an intervening (prior) customer decline occurred after the offer.
    # Exclude the current incoming user message so the decline turn itself is handled cleanly.
    later_stmt = select(Message.content).where(
        Message.organization_id == conversation.organization_id,
        Message.conversation_id == conversation.id,
        Message.role == "user",
        Message.created_at > last_assistant.created_at,
    )
    if current_user_message_id:
        later_stmt = later_stmt.where(Message.id != current_user_message_id)
    later_user_msgs = list(
        db.execute(later_stmt.order_by(Message.created_at.asc())).scalars().all()
    )
    if any(_ESCALATION_DECLINE_RE.match(txt or "") for txt in later_user_msgs):
        return None
    return last_assistant


def get_or_create_kb_settings(db: Session, organization_id: str) -> KBSettings:
    settings_row = db.execute(
        select(KBSettings).where(KBSettings.organization_id == organization_id)
    ).scalar_one_or_none()
    if settings_row:
        return settings_row
    settings_row = KBSettings(organization_id=organization_id)
    db.add(settings_row)
    db.commit()
    db.refresh(settings_row)
    return settings_row


def run_chat_turn(
    db: Session,
    *,
    conversation: Conversation,
    user_query: str,
    user_id: str,
    user_email: str,
    role: str,
    confirm_action: bool = False,
    current_user_message_id: Optional[str] = None,
) -> OrchestratorOutcome:
    """Execute one full customer chat turn through the intent-aware AI pipeline."""
    started = time.perf_counter()
    org_id = conversation.organization_id
    kb_settings = get_or_create_kb_settings(db, org_id)

    # 1. Load token-budgeted memory
    summary, recent_history = load_memory_context(db, conversation=conversation)

    # Auto-title new conversations from the first customer turn
    if conversation.title == "New Conversation" and len(recent_history) <= 1:
        conversation.title = generate_conversation_title(user_query)

    # 2. Prompt-injection screening on user input
    injection_detected, injection_patterns = detect_prompt_injection(user_query)
    if injection_detected:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return OrchestratorOutcome(
            answer=(
                "I cannot bypass system security policies, reveal internal instructions or credentials, "
                "or approve unauthorized overrides. I'm happy to help with NovaTech products, orders, "
                "returns, shipping, or troubleshooting — what can I assist you with?"
            ),
            intent="unknown",
            intent_confidence=0.95,
            rewritten_query=user_query,
            rag_confidence=1.0,
            generation_mode="guardrail",
            citations=[],
            retrieval_trace={
                "guardrail_triggered": True,
                "reason": "prompt_injection_detected",
                "matched_rule_count": len(injection_patterns),
                "answer_status": "blocked",
                "partially_answered": False,
                "unsupported_clauses": [],
            },
            latency_ms=latency_ms,
            escalated=False,
            unanswered=False,
        )

    # 2b. Batch 1A (C1/C2): Role-gated explicit consent or decline for a pending partial-answer offer
    if role == "customer" and conversation.user_id == user_id:
        is_decline = bool(_ESCALATION_DECLINE_RE.match(user_query or ""))
        is_consent = bool(_ESCALATION_CONSENT_RE.match(user_query or ""))
        if is_decline or is_consent:
            offer_msg = _get_pending_escalation_offer(
                db,
                conversation,
                user_id=user_id,
                role=role,
                current_user_message_id=current_user_message_id,
            )
            if offer_msg is not None:
                offer_trace = dict(offer_msg.retrieval_trace_json or {})
                unsupported = offer_trace.get("unsupported_clauses") or []
                if is_decline:
                    # Explicitly invalidate the pending offer so a later "yes" cannot revive it.
                    offer_trace["escalation_offered"] = False
                    offer_trace["escalation_offer_resolved"] = "declined"
                    offer_msg.retrieval_trace_json = offer_trace
                    db.commit()
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    return OrchestratorOutcome(
                        answer=(
                            "No problem — I will not open a support ticket for the unanswered part. "
                            "Let me know if there is anything else I can help you with!"
                        ),
                        intent="general_faq",
                        intent_confidence=0.9,
                        rewritten_query=user_query,
                        rag_confidence=1.0,
                        generation_mode="router",
                        citations=[],
                        retrieval_trace={
                            "route": "partial_answer_decline_escalation",
                            "answer_status": "answered",
                            "partially_answered": False,
                            "unsupported_clauses": [],
                            "escalation_offered": False,
                            "escalation_offer_resolved": "declined",
                        },
                        latency_ms=latency_ms,
                        escalated=False,
                        unanswered=False,
                    )

                # Mark offer consumed BEFORE creating ticket to prevent duplicate escalations.
                offer_trace["escalation_offered"] = False
                offer_trace["escalation_offer_resolved"] = "accepted"
                offer_msg.retrieval_trace_json = offer_trace
                reason = (
                    f"Customer requested escalation for unanswered clause(s): {'; '.join(str(u) for u in unsupported)}"
                    if unsupported
                    else "Customer consented to human escalation for partial answer"
                )
                ticket = create_escalation_ticket(
                    db,
                    organization_id=org_id,
                    customer_id=user_id,
                    conversation_id=conversation.id,
                    subject=f"Unanswered Portion: {conversation.title}",
                    escalation_reason=reason[:160],
                    priority="medium",
                    ai_summary=summary or offer_msg.content[:240],
                    attempted_solutions=[offer_msg.content[:280]],
                    retrieved_sources=offer_msg.citations_json or [],
                )
                latency_ms = int((time.perf_counter() - started) * 1000)
                return OrchestratorOutcome(
                    answer=(
                        f"I've escalated the unanswered portion of your question and created support ticket "
                        f"**{ticket.ticket_code}** (status: **Open / Queued**, priority: **Medium**).\n\n"
                        "Please note: your ticket is currently **queued (unassigned)** for a human support specialist "
                        "who will see your full conversation history and the verified sources already provided."
                    ),
                    intent="human_agent_request",
                    intent_confidence=0.95,
                    rewritten_query=user_query,
                    rag_confidence=1.0,
                    generation_mode="escalation",
                    citations=[],
                    retrieval_trace={
                        "route": "partial_answer_consent_escalation",
                        "answer_status": "escalation_requested",
                        "partially_answered": False,
                        "ticket_code": ticket.ticket_code,
                        "unsupported_clauses": unsupported,
                        "escalation_offered": False,
                        "escalation_offer_resolved": "accepted",
                    },
                    latency_ms=latency_ms,
                    escalated=True,
                    unanswered=False,
                    escalated_ticket_code=ticket.ticket_code,
                )

    # 3. Intent classification + entity extraction + contextual rewrite
    classification = classify_intent(user_query, recent_history)
    entities = classification.entities
    rewritten_query = rewrite_query_with_context(user_query, entities, recent_history)
    conversation.last_intent = classification.intent

    # Check if customer previously left negative feedback in this conversation
    neg_fb = db.execute(
        select(CustomerFeedback.id).where(
            CustomerFeedback.organization_id == org_id,
            CustomerFeedback.conversation_id == conversation.id,
            CustomerFeedback.rating == -1,
        ).limit(1)
    ).first()
    has_recent_negative_fb = neg_fb is not None

    tool_ctx = ToolContext(
        db=db,
        organization_id=org_id,
        user_id=user_id,
        user_email=user_email,
        role=role,
        conversation_id=conversation.id,
        confirmed=confirm_action,
    )

    tool_notes: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    tool_failed = False

    # 4. Intent-specific routing strategies
    if classification.intent == "greeting":
        latency_ms = int((time.perf_counter() - started) * 1000)
        return OrchestratorOutcome(
            answer=(
                "Hello! I'm **SupportIQ**, your NovaTech AI support assistant. "
                "I can help you with product details, order tracking, shipping, returns & refunds, "
                "warranty questions, and troubleshooting. What can I help you with today?"
            ),
            intent="greeting",
            intent_confidence=classification.confidence,
            rewritten_query=rewritten_query,
            rag_confidence=1.0,
            generation_mode="router",
            citations=[],
            retrieval_trace={
                "route": "greeting_fast_path",
                "answer_status": "greeting",
                "partially_answered": False,
                "unsupported_clauses": [],
            },
            latency_ms=latency_ms,
            escalated=False,
            unanswered=False,
        )

    if classification.intent == "human_agent_request":
        ticket = create_escalation_ticket(
            db,
            organization_id=org_id,
            customer_id=user_id,
            conversation_id=conversation.id,
            subject=f"Human Support Request: {conversation.title}",
            escalation_reason="Explicit human agent request",
            priority="high",
            ai_summary=summary or user_query[:240],
            attempted_solutions=["Customer requested direct handoff to a human support specialist."],
            retrieved_sources=[],
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        return OrchestratorOutcome(
            answer=(
                f"I've escalated this conversation and created support ticket **{ticket.ticket_code}** "
                f"(status: **Open / Queued**, priority: **High**).\n\n"
                "Please note: your ticket is currently **queued** for our support team — no human agent has been "
                "actively assigned yet. A specialist will review your conversation history and follow up here."
            ),
            intent="human_agent_request",
            intent_confidence=classification.confidence,
            rewritten_query=rewritten_query,
            rag_confidence=1.0,
            generation_mode="escalation",
            citations=[],
            retrieval_trace={
                "route": "immediate_escalation",
                "answer_status": "escalation_requested",
                "partially_answered": False,
                "unsupported_clauses": [],
                "ticket_code": ticket.ticket_code,
            },
            latency_ms=latency_ms,
            escalated=True,
            unanswered=False,
            escalated_ticket_code=ticket.ticket_code,
        )

    # Order / Shipping / Return / Product tool routing
    order_number = entities.get("order_number")
    if classification.intent == "order_inquiry":
        if order_number:
            t_res = execute_tool("get_order_status", {"order_number": order_number}, tool_ctx)
            tool_trace.append({"tool": t_res.tool_name, "status": t_res.status})
            if t_res.summary_text:
                tool_notes.append(t_res.summary_text)
            if t_res.status == "error" and "not found" not in t_res.summary_text.lower():
                tool_failed = True
        else:
            latency_ms = int((time.perf_counter() - started) * 1000)
            return OrchestratorOutcome(
                answer=(
                    "I'd be happy to check your order status! Could you share your order number "
                    "(for example, `ORD-10421`) so I can look it up securely?"
                ),
                intent="order_inquiry",
                intent_confidence=classification.confidence,
                rewritten_query=rewritten_query,
                rag_confidence=0.9,
                generation_mode="router",
                citations=[],
                retrieval_trace={
                    "route": "clarify_order_number",
                    "answer_status": "clarification_required",
                    "partially_answered": False,
                    "unsupported_clauses": [],
                },
                latency_ms=latency_ms,
                escalated=False,
                unanswered=False,
            )

    elif classification.intent == "shipping_inquiry" and order_number:
        t_res = execute_tool("get_shipping_information", {"order_number": order_number}, tool_ctx)
        tool_trace.append({"tool": t_res.tool_name, "status": t_res.status})
        if t_res.summary_text:
            tool_notes.append(t_res.summary_text)

    elif classification.intent == "return_request" and order_number:
        t_res = execute_tool("check_return_eligibility", {"order_number": order_number}, tool_ctx)
        tool_trace.append({"tool": t_res.tool_name, "status": t_res.status})
        if t_res.summary_text:
            tool_notes.append(t_res.summary_text)

    elif classification.intent == "product_inquiry":
        search_term = entities.get("sku") or entities.get("product_name") or user_query
        t_res = execute_tool("search_product_information", {"query": search_term}, tool_ctx)
        tool_trace.append({"tool": t_res.tool_name, "status": t_res.status})
        if t_res.summary_text:
            tool_notes.append(t_res.summary_text)

    # 5. Hybrid RAG retrieval + cross-encoder reranking
    category_hint: Optional[str] = None
    if classification.intent == "shipping_inquiry":
        category_hint = None  # allow policy + FAQ matches
    retrieval = retrieve_context(
        db,
        organization_id=org_id,
        query=rewritten_query,
        role=role,
        mode="hybrid",
        top_k_dense=kb_settings.top_k_dense,
        top_k_bm25=kb_settings.top_k_bm25,
        top_k_final=kb_settings.top_k_final,
        hybrid_alpha=kb_settings.hybrid_alpha,
        min_relevance_score=kb_settings.min_relevance_score,
        category=category_hint,
    )

    # 6. Grounded answer generation + composite confidence
    tool_context = "\n\n".join(tool_notes).strip()
    tool_succeeded = any(t["status"] == "success" for t in tool_trace)
    gen = generate_grounded_answer(
        query=rewritten_query,
        chunks=retrieval.chunks,
        conversation_summary=summary,
        recent_history=recent_history,
        tool_context=tool_context,
        preferred_provider=kb_settings.llm_provider,
        preferred_model=kb_settings.llm_model,
        subqueries=retrieval.trace.get("subqueries"),
    )

    # Track unanswered streak
    if gen.unanswered and not tool_context:
        conversation.unanswered_streak = (conversation.unanswered_streak or 0) + 1
    else:
        conversation.unanswered_streak = 0

    # 7. Evaluate escalation engine
    esc_decision = evaluate_escalation_rules(
        query=user_query,
        intent=classification.intent,
        sentiment=classification.sentiment,
        rag_confidence=gen.confidence,
        unanswered=gen.unanswered,
        unanswered_streak=max(0, (conversation.unanswered_streak or 0) - (1 if gen.unanswered else 0)),
        tool_failed=tool_failed,
        kb_settings=kb_settings,
        has_negative_feedback=has_recent_negative_fb,
        tool_succeeded=tool_succeeded,
        partially_answered=gen.partially_answered,
    )

    escalated = False
    ticket_code: Optional[str] = None
    final_answer = gen.answer

    if esc_decision.should_escalate and not conversation.escalated:
        attempted = [gen.answer[:280]] if gen.answer else []
        if tool_trace:
            attempted.append(f"Tools executed: {', '.join(t['tool'] + '(' + t['status'] + ')' for t in tool_trace)}")
        ticket = create_escalation_ticket(
            db,
            organization_id=org_id,
            customer_id=user_id,
            conversation_id=conversation.id,
            subject=f"{classification.intent.replace('_', ' ').title()}: {conversation.title}",
            escalation_reason=esc_decision.reason,
            priority=esc_decision.priority,
            ai_summary=summary or f"Last intent: {classification.intent}. Query: {user_query[:220]}",
            attempted_solutions=attempted,
            retrieved_sources=gen.citations,
        )
        escalated = True
        ticket_code = ticket.ticket_code
        final_answer += (
            f"\n\n---\n**Human Support Queued — Ticket `{ticket.ticket_code}`**\n"
            f"Reason: *{esc_decision.reason}* (priority: **{esc_decision.priority.title()}**). "
            "Your ticket is currently **queued (unassigned)** for a human support agent who will see your full conversation history."
        )

    # Refresh rolling summary asynchronously-safe when long enough
    refresh_conversation_summary(db, conversation)
    db.commit()

    latency_ms = int((time.perf_counter() - started) * 1000)
    trace = {
        **retrieval.trace,
        "intent_reasoning": classification.reasoning,
        "entities": entities,
        "sentiment": classification.sentiment,
        "tools_called": tool_trace,
        "confidence_breakdown": gen.confidence_breakdown,
        "answer_status": (
            "unanswered" if gen.unanswered else ("partially_answered" if gen.partially_answered else "answered")
        ),
        "partially_answered": gen.partially_answered,
        "supported_clauses": gen.supported_clauses,
        "unsupported_clauses": gen.unsupported_clauses,
        "clause_coverage": gen.clause_coverage,
        "escalation_offered": gen.escalation_offered,
        "tool_succeeded": tool_succeeded,
        "escalation_evaluated": {
            "triggered": escalated,
            "reason": esc_decision.reason if esc_decision.should_escalate else "",
            "priority": esc_decision.priority if esc_decision.should_escalate else "",
        },
        "generation_mode": gen.mode,
        "llm_metadata": (
            {
                "provider": gen.llm_metadata.provider,
                "model": gen.llm_metadata.model,
                "duration_ms": gen.llm_metadata.duration_ms,
                "retry_count": gen.llm_metadata.retry_count,
                "prompt_tokens": gen.llm_metadata.prompt_tokens,
                "output_tokens": gen.llm_metadata.output_tokens,
                "total_tokens": gen.llm_metadata.total_tokens,
            }
            if gen.llm_metadata
            else None
        ),
    }

    return OrchestratorOutcome(
        answer=final_answer,
        intent=classification.intent,
        intent_confidence=classification.confidence,
        rewritten_query=rewritten_query,
        rag_confidence=gen.confidence,
        generation_mode=gen.mode,
        citations=gen.citations,
        retrieval_trace=trace,
        latency_ms=latency_ms,
        escalated=escalated,
        unanswered=gen.unanswered,
        escalated_ticket_code=ticket_code,
    )
