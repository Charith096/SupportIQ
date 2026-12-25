"""Regression tests for RAG retrieval scoring, evidence sufficiency, and escalation accuracy.

Validates general scoring/grounding fixes without weakening any existing tests.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

_TEST_TMP = Path(tempfile.mkdtemp(prefix="supportiq_rag_reg_"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(_TEST_TMP / 'reg.db').as_posix()}")
os.environ.setdefault("UPLOAD_DIR", str(_TEST_TMP / "uploads"))
os.environ.setdefault("CHROMA_PERSIST_DIR", str(_TEST_TMP / "chroma"))
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-supportiq-rag-regressions-123456")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("EMBEDDING_PROVIDER", "local-tfidf")
os.environ.setdefault("RERANKER_PROVIDER", "lexical")
os.environ.setdefault("SEED_DEMO_DATA", "true")
os.environ.setdefault("GEMINI_API_KEY", "")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient

from app.main import app
from app.rag.generation import compute_composite_confidence
from app.rag.reranking import _keywords as rerank_keywords
from app.rag.retrieval import RetrievedChunk, _bm25_search, _tokenize_bm25
from app.rag.text_utils import keyword_match_score, light_stem


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def _customer_headers(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/v1/auth/login",
        json={"email": "customer@novatech.example.com", "password": "CustomerPass123!"},
    )
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_unanswerable_single_keyword_overlap_triggers_escalation(client: TestClient):
    """E20: Incidental single-word 'rate' match must not produce a US shipping answer."""
    headers = _customer_headers(client)
    conv = client.post("/api/v1/conversations", json={}, headers=headers).json()
    res = client.post(
        f"/api/v1/conversations/{conv['id']}/messages",
        json={"content": "What is the wholesale distributor discount rate in Brazil?"},
        headers=headers,
    )
    assert res.status_code == 200, res.text
    body = res.json()
    am = body["assistant_message"]
    assert am["unanswered"] is True
    assert am["escalated"] is True
    assert body["escalated_ticket_code"] is not None
    assert am["rag_confidence"] < 0.45
    assert "flat rate" not in am["content"].lower()
    assert am["citations_json"] == []


def test_unanswerable_brand_token_only_triggers_escalation(client: TestClient):
    """E18: Incidental brand-token 'novatech' match must not cite Payments FAQ."""
    headers = _customer_headers(client)
    conv = client.post("/api/v1/conversations", json={}, headers=headers).json()
    res = client.post(
        f"/api/v1/conversations/{conv['id']}/messages",
        json={"content": "Does NovaTech manufacture solar-powered agricultural drones?"},
        headers=headers,
    )
    assert res.status_code == 200, res.text
    body = res.json()
    am = body["assistant_message"]
    assert am["unanswered"] is True
    assert am["escalated"] is True
    assert body["escalated_ticket_code"] is not None
    assert am["rag_confidence"] < 0.45
    assert "card numbers" not in am["content"].lower()
    assert am["citations_json"] == []


def test_bm25_coverage_prevents_single_token_inflation():
    """Unified stopwords ignore interrogatives, and a 1/5 token hit must never score 1.0."""
    for word in ("what", "does", "can", "you"):
        assert word not in _tokenize_bm25(f"{word} shipping rate")
        assert word not in rerank_keywords(f"{word} shipping rate")

    def _pair(cid: str, title: str, content: str):
        return (
            SimpleNamespace(id=cid, section_heading="General", content=content),
            SimpleNamespace(title=title),
        )

    corpus = [
        _pair("weak", "Shipping", "Standard flat rate shipping costs $6.99 flat rate."),
        _pair("strong", "Partner Pricing", "Wholesale distributor discount rate in Brazil is 18 percent."),
        _pair("noise", "Warranty", "Battery and display warranty coverage lasts 24 months."),
    ]
    query = "What is the wholesale distributor discount rate in Brazil?"

    # When only the weak 1-of-5 match exists in the corpus:
    weak_only = _bm25_search(query, [corpus[0], corpus[2]], top_k=5)
    assert weak_only["weak"] <= 0.25, f"Single-term BM25 inflated to {weak_only['weak']}"

    # When a real multi-term match exists alongside the 1-of-5 match:
    both = _bm25_search(query, corpus, top_k=5)
    assert both["strong"] > both["weak"] * 3.0


def test_exact_and_stem_not_double_counted_and_low_coverage_confidence():
    """Exact match counts once (1.0, never 1.4+0.7), and low coverage caps composite confidence < 0.45."""
    count, ratio = keyword_match_score(
        ["wholesale", "distributor", "discount", "rate", "brazil"],
        ["standard", "shipping", "flat", "rate", "business", "days"],
    )
    assert count == 1
    assert ratio == pytest.approx(0.2, abs=1e-6)

    # Stem-only match (refunds <-> refund) contributes 0.6 once
    s_count, s_ratio = keyword_match_score(["refunds"], ["refund"])
    assert s_count == 1
    assert s_ratio == pytest.approx(0.6, abs=1e-6)

    # Composite confidence must stay < 0.45 even with inflated bm25 + verbatim extractive copy
    off_topic_chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        document_name="Shipping & Delivery Policy",
        content="Standard Shipping flat rate is $6.99, Express flat rate is $14.99.",
        section_heading="Domestic Shipping Options",
        page_number=None,
        version=1,
        category="shipping",
        visibility="public",
        dense_score=0.1408,
        bm25_score=1.0,
        rrf_score=0.997,
        rerank_score=0.2437,
    )
    conf, breakdown = compute_composite_confidence(
        query="What is the wholesale distributor discount rate in Brazil?",
        chunks=[off_topic_chunk],
        answer="Standard Shipping flat rate is $6.99, Express flat rate is $14.99.",
        citations_count=1,
    )
    assert breakdown["coverage_score"] == pytest.approx(0.2, abs=1e-3)
    assert conf < 0.45, f"Low-coverage confidence should stay below 0.45, got {conf}"


def test_relevant_queries_remain_grounded_and_not_escalated(client: TestClient):
    """Positive controls: genuine supported questions stay answered with citations."""
    headers = _customer_headers(client)
    cases = [
        ("What is the battery life of the NovaSound Pro ANC Headphones with ANC enabled?", "40"),
        ("What is the standard return window at NovaTech?", "30"),
        ("How much does Express 2-Day Shipping cost and when is it free?", "14.99"),
        ("What is the warranty period for the NovaPulse Smartwatch X2?", "18"),
    ]
    for question, expected_fact in cases:
        conv = client.post("/api/v1/conversations", json={}, headers=headers).json()
        res = client.post(
            f"/api/v1/conversations/{conv['id']}/messages",
            json={"content": question},
            headers=headers,
        )
        assert res.status_code == 200, res.text
        am = res.json()["assistant_message"]
        assert am["unanswered"] is False, f"Unexpectedly unanswered for: {question}"
        assert am["escalated"] is False, f"Unexpectedly escalated for: {question}"
        assert expected_fact in am["content"], f"Missing '{expected_fact}' in: {am['content']}"
        assert len(am["citations_json"]) >= 1, f"Missing citations for: {question}"


def test_light_stem_morphological_matching():
    """General English suffix/doubled-consonant stemming handles swim/swimming & shipping/shipments."""
    assert light_stem("swim") == light_stem("swimming") == "swim"
    assert light_stem("ship") == light_stem("shipping") == light_stem("shipments") == "ship"
    assert light_stem("damage") == light_stem("damaged") == "damag"
    # Ensure 'wireless' does not collapse into 'wire'
    assert light_stem("wireless") != light_stem("wire")

    # Non-double-counted stem-only match gives 0.6 once
    mc1, cov1 = keyword_match_score(["swimming"], ["swim"])
    assert mc1 == 1 and cov1 == pytest.approx(0.6, abs=1e-6)
    mc2, cov2 = keyword_match_score(["shipping"], ["shipments"])
    assert mc2 == 1 and cov2 == pytest.approx(0.6, abs=1e-6)


def test_damaged_shipping_package_grounded_e17(client: TestClient):
    """E17: 'damaged during shipping' retrieves and cites Lost or Damaged Packages rule."""
    headers = _customer_headers(client)
    conv = client.post("/api/v1/conversations", json={}, headers=headers).json()
    res = client.post(
        f"/api/v1/conversations/{conv['id']}/messages",
        json={"content": "What happens if my package is damaged during shipping?"},
        headers=headers,
    )
    assert res.status_code == 200, res.text
    am = res.json()["assistant_message"]
    assert am["unanswered"] is False
    assert am["escalated"] is False
    assert "7 calendar days" in am["content"].lower()
    assert "photos" in am["content"].lower()
    assert len(am["citations_json"]) >= 1


def test_smartwatch_swimming_rating_grounded_e08(client: TestClient):
    """E08: 'swim with NovaPulse Smartwatch X2' ranks the 5 ATM pool-swimming sentence first."""
    headers = _customer_headers(client)
    conv = client.post("/api/v1/conversations", json={}, headers=headers).json()
    res = client.post(
        f"/api/v1/conversations/{conv['id']}/messages",
        json={"content": "Can I swim with the NovaPulse Smartwatch X2?"},
        headers=headers,
    )
    assert res.status_code == 200, res.text
    am = res.json()["assistant_message"]
    assert am["unanswered"] is False
    assert am["escalated"] is False
    assert "5 atm" in am["content"].lower()
    assert "pool" in am["content"].lower()
    assert len(am["citations_json"]) >= 1
