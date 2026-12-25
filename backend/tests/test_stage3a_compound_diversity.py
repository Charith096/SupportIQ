"""Focused regression tests for Stage 3A Approach A (compound evidence diversity) & smoke-test parser."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings
from app.database.session import Base
from app.models.entities import Organization
from app.rag import retrieval
from app.rag.embeddings import ChromaVectorStore, LocalHashedEmbeddingProvider, reset_rag_singletons
from app.rag.generation import _build_citations, generate_grounded_answer
from app.rag.reranking import CrossEncoderReranker, reset_reranker_singleton
from app.rag.retrieval import RetrievedChunk, _select_diverse_top_k, retrieve_context
from app.services import document_service


def _chunk(
    cid: str,
    doc_id: str,
    doc_name: str,
    *,
    section: str = "Sec",
    content: str = "sample",
    blend: float = 0.5,
    rrf: float = 0.5,
    dense: float = 0.4,
    bm25: float = 0.3,
    visibility: str = "public",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=doc_id,
        document_name=doc_name,
        content=content,
        section_heading=section,
        page_number=1,
        version=1,
        category="general",
        visibility=visibility,
        dense_score=dense,
        bm25_score=bm25,
        rrf_score=rrf,
        rerank_score=blend,
        raw_rerank_score=blend,
    )


def test_e16_style_selection_keeps_warranty_duration_and_shipping_rrf_winner():
    w_claim = _chunk("w-claim", "doc-warranty", "Warranty Information", section="How to File", blend=0.7568, rrf=1.0, dense=0.5284, bm25=0.497)
    manual = _chunk("manual-1", "doc-manual", "NovaTech Product Manual", section="NovaSound Pro", blend=0.7301, rrf=0.997, dense=0.4263, bm25=0.5556)
    w_period = _chunk("w-period", "doc-warranty", "Warranty Information", section="Coverage Periods", content="24 months", blend=0.7193, rrf=1.0, dense=0.5756, bm25=0.2193)
    ret_lbl = _chunk("ret-1", "doc-returns", "Return & Refund Policy", section="Return Shipping Labels", blend=0.6424, rrf=0.9914, dense=0.5865, bm25=0.1782)
    catalog = _chunk("cat-1", "doc-catalog", "Product Catalog Specs", section="Rows 1-5", blend=0.5145, rrf=0.3937, dense=0.0, bm25=0.3198)
    shipping = _chunk("ship-1", "doc-shipping", "Shipping & Delivery Policy", section="Domestic Shipping", content="FREE over $75", blend=0.3155, rrf=1.0, dense=0.5778, bm25=0.3779)

    merged = {c.chunk_id: c for c in [w_claim, manual, w_period, ret_lbl, catalog, shipping]}
    sq1 = [manual, ret_lbl, catalog, shipping]
    sq2 = [w_claim, w_period]

    selected = _select_diverse_top_k(merged, [sq1, sq2], min_relevance_score=0.18, top_k_final=5)
    assert len(selected) == 5
    selected_ids = [c.chunk_id for c in selected]
    # Both warranty duration chunk AND shipping RRF-consensus winner must appear!
    assert "w-period" in selected_ids
    assert "ship-1" in selected_ids
    # No duplicate chunk IDs
    assert len(selected_ids) == len(set(selected_ids))
    # Deterministic descending blended order
    assert [c.rerank_score for c in selected] == sorted((c.rerank_score for c in selected), reverse=True)


def test_single_clause_query_behavior_unchanged():
    a = _chunk("a", "d1", "Doc1", blend=0.80, rrf=0.60)
    b = _chunk("b", "d1", "Doc1", blend=0.70, rrf=0.55)
    c = _chunk("c", "d2", "Doc2", blend=0.30, rrf=1.00)
    merged = {x.chunk_id: x for x in [a, b, c]}
    # Single-clause query -> pure blended top-2 (NO RRF reservation triggered)
    selected = _select_diverse_top_k(merged, [[a, b, c]], min_relevance_score=0.18, top_k_final=2)
    assert [x.chunk_id for x in selected] == ["a", "b"]


def test_shipping_only_and_warranty_only_queries_preserve_top_k():
    ship_a = _chunk("s1", "doc-ship", "Shipping & Delivery Policy", blend=0.85, rrf=1.0)
    ship_b = _chunk("s2", "doc-ship", "Shipping & Delivery Policy", blend=0.60, rrf=0.9)
    noise = _chunk("n1", "doc-other", "Other", blend=0.25, rrf=0.5)
    res_ship = _select_diverse_top_k(
        {"s1": ship_a, "s2": ship_b, "n1": noise},
        [[ship_a, ship_b, noise]],
        min_relevance_score=0.18,
        top_k_final=2,
    )
    assert [c.chunk_id for c in res_ship] == ["s1", "s2"]

    war_a = _chunk("w1", "doc-war", "Warranty Information", blend=0.88, rrf=1.0)
    war_b = _chunk("w2", "doc-war", "Warranty Information", blend=0.72, rrf=0.92)
    res_war = _select_diverse_top_k(
        {"w1": war_a, "w2": war_b, "n1": noise},
        [[war_a, war_b, noise]],
        min_relevance_score=0.18,
        top_k_final=2,
    )
    assert [c.chunk_id for c in res_war] == ["w1", "w2"]


def test_duplicate_chunk_same_doc_and_same_rrf_blended_handling():
    c1 = _chunk("c1", "d1", "Doc1", blend=0.90, rrf=1.0)
    c2 = _chunk("c2", "d1", "Doc1", blend=0.75, rrf=0.95)
    c3 = _chunk("c3", "d2", "Doc2", blend=0.60, rrf=0.85)
    merged = {"c1": c1, "c2": c2, "c3": c3}

    # Both subqueries pick same doc & same chunk, and RRF #1 == blended #1
    selected = _select_diverse_top_k(merged, [[c1, c2], [c1, c2, c3]], min_relevance_score=0.18, top_k_final=3)
    ids = [c.chunk_id for c in selected]
    assert len(ids) == len(set(ids)) == 3
    assert ids == ["c1", "c2", "c3"]


def test_below_threshold_never_reserved_and_fewer_candidates_handled():
    good = _chunk("g1", "d1", "Doc1", blend=0.70, rrf=0.80)
    low_rrf_winner = _chunk("bad", "d2", "Doc2", blend=0.17, rrf=1.00)  # strictly below 0.18
    merged = {"g1": good, "bad": low_rrf_winner}

    # Even though bad has rrf=1.0 and distinct doc, it fails min_relevance_score=0.18
    selected = _select_diverse_top_k(
        merged,
        [[good, low_rrf_winner], [low_rrf_winner]],
        min_relevance_score=0.18,
        top_k_final=5,
    )
    assert [c.chunk_id for c in selected] == ["g1"]  # fewer than top_k_final, bad excluded

    # Fully unanswerable compound query (all below 0.18) -> empty
    bad2 = _chunk("bad2", "d3", "Doc3", blend=0.08, rrf=0.90)
    assert _select_diverse_top_k({"bad": low_rrf_winner, "bad2": bad2}, [[low_rrf_winner], [bad2]], min_relevance_score=0.18, top_k_final=5) == []


def test_three_clause_compound_query_respects_top_k_final():
    m1 = _chunk("m1", "d-manual", "Manual", blend=0.82, rrf=0.80)
    s1 = _chunk("s1", "d-ship", "Shipping", blend=0.32, rrf=1.00)
    w1 = _chunk("w1", "d-war", "Warranty", blend=0.78, rrf=1.00)
    p1 = _chunk("p1", "d-pay", "Payments", blend=0.68, rrf=1.00)
    r1 = _chunk("r1", "d-ret", "Returns", blend=0.60, rrf=0.70)
    merged = {c.chunk_id: c for c in [m1, s1, w1, p1, r1]}

    selected = _select_diverse_top_k(
        merged,
        [[m1, s1], [w1], [p1, r1]],
        min_relevance_score=0.18,
        top_k_final=4,
    )
    assert len(selected) == 4  # never exceeds top_k_final
    ids = {c.chunk_id for c in selected}
    assert {"m1", "w1", "p1", "s1"} == ids


def test_one_answerable_and_one_unanswerable_clause():
    war = _chunk("w1", "d-war", "Warranty", content="NovaSound Pro includes a 24-month warranty.", blend=0.78, rrf=1.0)
    bad = _chunk("b1", "d-other", "Other", content="Unrelated text.", blend=0.09, rrf=1.0)
    merged = {"w1": war, "b1": bad}
    selected = _select_diverse_top_k(merged, [[war], [bad]], min_relevance_score=0.18, top_k_final=5)
    assert [c.chunk_id for c in selected] == ["w1"]

    # Out-of-scope clause with zero evidence yields abstention when generating standalone
    gen = generate_grounded_answer(query="What is the wholesale distributor discount rate in Brazil?", chunks=[])
    assert gen.unanswered is True
    assert gen.confidence < 0.45


def test_end_to_end_tenant_visibility_and_citation_integrity(tmp_path: Path, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 's3a.db').as_posix()}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = Session()

    org_a = Organization(name="OrgA", slug="org-a")
    org_b = Organization(name="OrgB", slug="org-b")
    db.add_all([org_a, org_b])
    db.commit()
    db.refresh(org_a)
    db.refresh(org_b)

    store = ChromaVectorStore(str(tmp_path / "chroma"), collection_name="s3a_col")
    embedder = LocalHashedEmbeddingProvider(dim=384)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("HYBRID_RERANK_ENABLED", "true")
    monkeypatch.setenv("COMPOUND_QUERY_DECOMPOSITION_ENABLED", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(document_service, "get_vector_store", lambda: store)
    monkeypatch.setattr(document_service, "get_embedding_provider", lambda: embedder)

    document_service.index_document_bytes(
        db, organization_id=org_a.id, filename="shipping.md",
        content=b"# Shipping\n\nFREE standard shipping over $75 in the United States.",
        title="Shipping & Delivery Policy", category="shipping", visibility="public",
    )
    document_service.index_document_bytes(
        db, organization_id=org_a.id, filename="warranty.md",
        content=b"# Warranty\n\nNovaSound Pro includes a 24 months limited warranty.",
        title="Warranty Information", category="warranty", visibility="public",
    )
    document_service.index_document_bytes(
        db, organization_id=org_a.id, filename="internal.txt",
        content=b"SECRET:\nFIN-ESC-300 internal courtesy credit shipping warranty override.",
        title="Internal Agent Playbook", category="internal", visibility="internal",
    )
    document_service.index_document_bytes(
        db, organization_id=org_b.id, filename="orgb.md",
        content=b"# OrgB\n\nOrgB FREE shipping and 99 months warranty FIN-ESC-300.",
        title="OrgB Policy", category="warranty", visibility="public",
    )

    class _SimpleCE:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [2.0 if "warranty" in q.lower() and "warranty" in d.lower() else 1.5 if "shipping" in q.lower() and "shipping" in d.lower() else -3.0 for q, d in pairs]

    monkeypatch.setattr(retrieval, "get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(retrieval, "get_vector_store", lambda: store)
    monkeypatch.setattr(retrieval, "get_reranker", lambda: CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", model_override=_SimpleCE()))

    # Customer in org_a: gets shipping + warranty, NEVER internal or org_b
    cust_res = retrieve_context(
        db, organization_id=org_a.id,
        query="If I buy NovaSound Pro headphones, do I get free standard shipping and how long is the warranty?",
        role="customer", mode="hybrid", top_k_final=5, min_relevance_score=0.18,
    )
    cust_docs = {c.document_name for c in cust_res.chunks}
    assert "Shipping & Delivery Policy" in cust_docs
    assert "Warranty Information" in cust_docs
    assert "Internal Agent Playbook" not in cust_docs
    assert "OrgB Policy" not in cust_docs

    # Citation integrity: out-of-range citation index [99] dropped, valid [1] kept
    cits = _build_citations(cust_res.chunks, "Answer [1] and bogus [99]", declared_indices=[1, 99])
    assert [c["index"] for c in cits] == [1]

    # Agent in org_a: CAN retrieve internal playbook, never org_b
    agent_res = retrieve_context(
        db, organization_id=org_a.id,
        query="FIN-ESC-300 shipping warranty override",
        role="agent", mode="hybrid", top_k_final=5, min_relevance_score=0.18,
    )
    assert any(c.visibility == "internal" for c in agent_res.chunks)
    assert all(c.document_name != "OrgB Policy" for c in agent_res.chunks)

    db.close()
    get_settings.cache_clear()
    reset_rag_singletons()
    reset_reranker_singleton()


def test_smoke_test_stage2e_parser_matches_message_out_schema():
    env_override = os.environ.get("SUPPORTIQ_SMOKE_TEST_SCRIPT")
    script_path = Path(env_override) if env_override else (BACKEND_ROOT.parent / "scratch" / "smoke_test_stage2e.py")
    if not script_path.exists():
        return
    spec = importlib.util.spec_from_file_location("smoke_test_stage2e", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Full payload with citations_json, rag_confidence, retrieval_trace_json
    full = mod.parse_chat_turn_response(
        "s1",
        "return policy?",
        {
            "assistant_message": {
                "content": "30 days [1].",
                "intent": "return_request",
                "rag_confidence": 0.842,
                "generation_mode": "gemini",
                "latency_ms": 1234,
                "unanswered": False,
                "escalated": False,
                "citations_json": [{"document_name": "Return & Refund Policy"}],
                "retrieval_trace_json": {"decomposition_applied": False, "reranker_is_fallback": False},
            },
            "escalated_ticket_code": "TKT-1099",
        },
        1500.0,
    )
    assert full["citations_count"] == 1
    assert full["cited_docs"] == ["Return & Refund Policy"]
    assert full["confidence"] == 0.842
    assert full["ticket_code"] == "TKT-1099"
    assert full["retrieval_trace"]["decomposition_applied"] is False

    # Minimal payload with missing citations_json, missing rag_confidence, missing trace
    minimal = mod.parse_chat_turn_response(
        "s2",
        "hi",
        {"assistant_message": {"content": "Hello!", "unanswered": False, "escalated": False}},
        50.0,
    )
    assert minimal["citations_count"] == 0
    assert minimal["cited_docs"] == []
    assert minimal["confidence"] is None
    assert minimal["retrieval_trace"] is None
