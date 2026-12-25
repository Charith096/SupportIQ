"""Focused regression tests for portfolio targeted fixes:
partial-compound evaluation when product tool context is non-empty,
confidence floor suppression for partial answers, and consent/decline flow.
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.orchestrator import run_chat_turn
from app.core.config import get_settings
from app.database.session import Base
from app.models.entities import Conversation, Message, Organization, SupportTicket, User
from app.rag import retrieval
from app.rag.embeddings import ChromaVectorStore, LocalHashedEmbeddingProvider, reset_rag_singletons
from app.rag.generation import evaluate_clause_coverage, generate_grounded_answer
from app.rag.retrieval import RetrievedChunk
from app.services import document_service


def _warranty_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c-war",
        document_id="d-war",
        document_name="Warranty Information",
        content="NovaSound Pro ANC Headphones include a 24 months (2 years) limited warranty.",
        section_heading="Warranty Coverage Periods",
        page_number=1,
        version=1,
        category="warranty",
        visibility="public",
        dense_score=0.58,
        bm25_score=0.45,
        rrf_score=0.95,
        rerank_score=0.76,
        raw_rerank_score=0.90,
    )


def test_clause_coverage_not_masked_by_non_empty_product_tool_context():
    q = "What is the warranty for NovaSound Pro headphones and what is the wholesale distributor discount rate in Brazil?"
    subqueries = [
        "warranty for NovaSound Pro headphones",
        "what is the wholesale distributor discount rate in Brazil",
    ]
    product_tool = (
        "**Product Lookup Results** *(fictional demo catalog)*:\n"
        "- **NovaSound Pro ANC Headphones (NT-HP-400)**: $249.99 | Warranty: 24 months (2 years) | In Stock"
    )

    # Both empty and non-empty product tool_context must still flag Brazil as unsupported.
    for tool_ctx in ("", product_tool):
        report = evaluate_clause_coverage(subqueries, [_warranty_chunk()], tool_context=tool_ctx)
        assert report.supported_clauses == ["warranty for NovaSound Pro headphones"]
        assert report.unsupported_clauses == ["what is the wholesale distributor discount rate in Brazil"]
        assert report.coverage_ratio == 0.5

        gen = generate_grounded_answer(
            query=q,
            chunks=[_warranty_chunk()],
            tool_context=tool_ctx,
            subqueries=subqueries,
        )
        assert gen.partially_answered is True
        assert gen.unanswered is False
        assert gen.escalation_offered is True
        assert gen.confidence <= 0.425  # 0.82 tool floor must NOT mask unsupported clause
        assert "brazil" in gen.answer.lower()
        assert "escalat" in gen.answer.lower()


def test_transactional_tool_context_still_supports_order_compound_query():
    # Order tool factually supports both clauses even without KB chunks.
    subqueries = ["Where is order ORD-10421", "has it shipped yet"]
    order_tool = "Order ORD-10421 status: shipped. Tracking number TRK-99881."
    report = evaluate_clause_coverage(subqueries, [], tool_context=order_tool)
    assert report.unsupported_clauses == []
    assert report.coverage_ratio == 1.0


def test_orchestrator_product_tool_partial_compound_decline_and_accept(tmp_path: Path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'targeted_fix.db').as_posix()}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = Session()

    org = Organization(name="OrgFix", slug="org-fix")
    db.add(org)
    db.flush()
    cust = User(email="cust@orgfix.example", full_name="Cust Fix", password_hash="x", is_active=True)
    db.add(cust)
    db.commit()
    db.refresh(org)
    db.refresh(cust)

    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="targeted_fix_col")
    embedder = LocalHashedEmbeddingProvider(dim=384)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    monkeypatch.setattr(document_service, "get_vector_store", lambda: store)
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(retrieval, "get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(retrieval, "get_vector_store", lambda: store)

    document_service.index_document_bytes(
        db,
        organization_id=org.id,
        filename="warranty.md",
        content=b"# Warranty\n\nNovaSound Pro ANC Headphones include a 24 months limited warranty.",
        title="Warranty Information",
        category="warranty",
        visibility="public",
    )

    q = "What is the warranty for NovaSound Pro headphones and what is the wholesale distributor discount rate in Brazil?"

    # Conversation 1: product_inquiry triggers search_product_information (non-empty tool_context),
    # MUST still produce partial answer + escalation offer, and "No thanks, that's all." declines cleanly.
    conv1 = Conversation(organization_id=org.id, user_id=cust.id, title="Decline Path")
    db.add(conv1)
    db.commit()
    db.refresh(conv1)
    db.add(Message(organization_id=org.id, conversation_id=conv1.id, role="user", content=q))
    db.commit()

    out1 = run_chat_turn(
        db, conversation=conv1, user_query=q,
        user_id=cust.id, user_email=cust.email, role="customer",
    )
    assert out1.intent == "product_inquiry"
    assert out1.retrieval_trace["partially_answered"] is True
    assert out1.retrieval_trace["escalation_offered"] is True
    assert out1.retrieval_trace["answer_status"] == "partially_answered"
    assert out1.rag_confidence <= 0.425
    assert out1.escalated is False
    assert "brazil" in out1.answer.lower()
    assert db.execute(select(SupportTicket)).scalars().all() == []

    db.add(Message(
        organization_id=org.id, conversation_id=conv1.id, role="assistant",
        content=out1.answer, citations_json=out1.citations, retrieval_trace_json=out1.retrieval_trace,
        escalated=out1.escalated, unanswered=out1.unanswered,
    ))
    db.commit()

    # Persist the incoming decline message BEFORE run_chat_turn() — matching send_message()!
    decline_msg = Message(
        organization_id=org.id,
        conversation_id=conv1.id,
        role="user",
        content="No thanks, that's all.",
    )
    db.add(decline_msg)
    db.commit()
    db.refresh(decline_msg)

    out_dec = run_chat_turn(
        db, conversation=conv1, user_query="No thanks, that's all.",
        user_id=cust.id, user_email=cust.email, role="customer",
        current_user_message_id=decline_msg.id,
    )
    assert out_dec.escalated is False
    assert out_dec.retrieval_trace["route"] == "partial_answer_decline_escalation"
    assert out_dec.retrieval_trace["escalation_offer_resolved"] == "declined"
    assert "will not open a support ticket" in out_dec.answer.lower()
    assert out_dec.citations == []
    assert db.execute(select(SupportTicket)).scalars().all() == []

    # Persist the decline assistant message — matching send_message()!
    db.add(Message(
        organization_id=org.id,
        conversation_id=conv1.id,
        role="assistant",
        content=out_dec.answer,
        citations_json=out_dec.citations,
        retrieval_trace_json=out_dec.retrieval_trace,
        escalated=out_dec.escalated,
        unanswered=out_dec.unanswered,
    ))
    db.commit()

    # Subsequent "yes" (also persisted first) MUST NOT revive the declined offer
    stale_yes = Message(organization_id=org.id, conversation_id=conv1.id, role="user", content="yes")
    db.add(stale_yes)
    db.commit()
    db.refresh(stale_yes)
    out_stale = run_chat_turn(
        db, conversation=conv1, user_query="yes",
        user_id=cust.id, user_email=cust.email, role="customer",
        current_user_message_id=stale_yes.id,
    )
    assert out_stale.retrieval_trace.get("route") != "partial_answer_consent_escalation"
    assert "unanswered clause" not in out_stale.retrieval_trace.get("escalation_evaluated", {}).get("reason", "").lower()

    # Conversation 2: fresh partial answer -> explicit escalation creates exactly 1 queued ticket
    conv2 = Conversation(organization_id=org.id, user_id=cust.id, title="Accept Path")
    db.add(conv2)
    db.commit()
    db.refresh(conv2)
    out2 = run_chat_turn(
        db, conversation=conv2, user_query=q,
        user_id=cust.id, user_email=cust.email, role="customer",
    )
    assert out2.retrieval_trace["escalation_offered"] is True
    db.add(Message(
        organization_id=org.id, conversation_id=conv2.id, role="assistant",
        content=out2.answer, citations_json=out2.citations, retrieval_trace_json=out2.retrieval_trace,
        escalated=out2.escalated, unanswered=out2.unanswered,
    ))
    db.commit()

    out_acc = run_chat_turn(
        db, conversation=conv2, user_query="Yes, please escalate this",
        user_id=cust.id, user_email=cust.email, role="customer",
    )
    assert out_acc.escalated is True
    assert out_acc.escalated_ticket_code is not None
    conv2_tickets = list(
        db.execute(select(SupportTicket).where(SupportTicket.conversation_id == conv2.id)).scalars().all()
    )
    assert len(conv2_tickets) == 1
    assert "brazil" in conv2_tickets[0].escalation_reason.lower()

    db.close()
    engine.dispose()
    get_settings.cache_clear()
    reset_rag_singletons()
