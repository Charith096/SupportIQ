"""Intelligent 13-intent classification, entity extraction, and contextual query rewriting."""

from __future__ import annotations

import re
from typing import Any

from app.schemas import IntentClassification

_ORDER_RE = re.compile(r"\b(ORD[-_ ]?\d{4,8})\b", re.I)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SKU_RE = re.compile(r"\b(NT-[A-Z]{2}-\d{3})\b", re.I)
_AMOUNT_RE = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")

_PRODUCT_ALIASES: dict[str, str] = {
    "novasound": "NovaSound Pro ANC Headphones",
    "headphones": "NovaSound Pro ANC Headphones",
    "anc headphones": "NovaSound Pro ANC Headphones",
    "novapulse": "NovaPulse Smartwatch X2",
    "smartwatch": "NovaPulse Smartwatch X2",
    "watch": "NovaPulse Smartwatch X2",
    "novahome": "NovaHome Mini Smart Speaker",
    "speaker": "NovaHome Mini Smart Speaker",
    "smart speaker": "NovaHome Mini Smart Speaker",
    "novabeam": "NovaBeam 4K Portable Projector",
    "projector": "NovaBeam 4K Portable Projector",
    "novacharge": "NovaCharge 100W GaN Charger",
    "charger": "NovaCharge 100W GaN Charger",
    "gan charger": "NovaCharge 100W GaN Charger",
}

# Weighted keyword patterns per intent (checked in order with multi-signal scoring)
_INTENT_RULES: list[tuple[str, list[tuple[str, float]]]] = [
    ("human_agent_request", [
        (r"\b(human|live agent|real person|speak to (a |an )?(agent|representative|manager|supervisor|someone))\b", 1.0),
        (r"\b(talk to support|connect me to|escalate (this|me)|customer service rep)\b", 0.92),
    ]),
    ("greeting", [
        (r"^(hi|hello|hey|good morning|good afternoon|good evening|howdy|greetings)[!.,\s]*$", 1.0),
        (r"^(hi|hello|hey)\s+(there|supportiq|team|bot)[!.,\s]*$", 0.95),
    ]),
    ("complaint", [
        (r"\b(terrible|horrible|worst|unacceptable|scam|furious|angry|disappointed|frustrated|ridiculous|awful|useless|broken promise)\b", 0.72),
        (r"\b(file a complaint|make a complaint|report (this|fraud)|charged twice and no one|still not fixed|third time)\b", 0.85),
        (r"\b(sue|lawyer|chargeback|bbb|fraudulent)\b", 0.9),
    ]),
    ("refund_request", [
        (r"\b(refund|money back|reimburse|reimbursement|credit back)\b", 0.82),
        (r"\b(want my money|cancel and refund|refund policy|refund status)\b", 0.9),
    ]),
    ("return_request", [
        (r"\b(return|send back|rma|exchange|return window|return eligibility|eligible for return|can i return)\b", 0.93),
        (r"\b(return policy|restocking fee|opened box return|return label)\b", 0.94),
    ]),
    ("order_inquiry", [
        (r"\b(order status|where is my order|my order|track order|order number|ord[-_ ]?\d{4,8})\b", 0.85),
        (r"\b(cancel order|order confirmation|when will my order)\b", 0.78),
    ]),
    ("shipping_inquiry", [
        (r"\b(shipping|delivery|ship to|express shipping|overnight|international shipping|free shipping|tracking number|carrier|fedex|ups|dhl|delivered|in transit|lost package|customs)\b", 0.8),
        (r"\b(how long.*ship|arrive|shipping cost|shipping rates|shipping policy)\b", 0.85),
    ]),
    ("payment_issue", [
        (r"\b(payment|billing|charged|charge|invoice|receipt|credit card|declined|double charge|apple pay|paypal|installment|klarna|tax|promo code)\b", 0.78),
    ]),
    ("account_assistance", [
        (r"\b(account|password|reset password|login|log in|sign in|locked out|2fa|two[- ]factor|delete my account|update email|privacy|data deletion|gdpr)\b", 0.82),
    ]),
    ("technical_support", [
        (r"\b(not working|won't turn on|won't charge|bluetooth|pair|pairing|reset|factory reset|firmware|update|crackling|static|buzzing|overheating|blank screen|no sound|troubleshoot|error code|battery drain|sync)\b", 0.82),
        (r"\b(how (do i|to) fix|problem with|issue with|stopped working|keeps disconnecting)\b", 0.72),
    ]),
    ("product_inquiry", [
        (r"\b(price|cost|spec|specs|specification|battery life|waterproof|ipx|lumens|watt|warranty|colors|in stock|compare|difference between|compatible|features)\b", 0.72),
        (r"\b(novasound|novapulse|novahome|novabeam|novacharge|nt-[a-z]{2}-\d{3})\b", 0.55),
    ]),
    ("general_faq", [
        (r"\b(policy|policies|hours|contact|location|store|gift card|student discount|support hours|email address|phone number|faq)\b", 0.68),
    ]),
]

_URGENT_WORDS = re.compile(r"\b(urgent|asap|immediately|emergency|fraud|unauthorized|stolen|hacked|lawyer|chargeback)\b", re.I)
_NEGATIVE_WORDS = re.compile(r"\b(angry|furious|terrible|horrible|worst|frustrated|unacceptable|disappointed|broken|scam|useless|awful|never again)\b", re.I)
_POSITIVE_WORDS = re.compile(r"\b(thanks|thank you|awesome|great|helpful|appreciate|love|perfect)\b", re.I)
_FOLLOWUP_PRONOUNS = re.compile(r"\b(it|its|that|this|they|them|those|same|one|my order|what about|how about)\b", re.I)


def extract_entities(text: str, recent_history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    entities: dict[str, Any] = {}
    order_match = _ORDER_RE.search(text or "")
    if order_match:
        entities["order_number"] = order_match.group(1).upper().replace(" ", "-").replace("_", "-")

    sku_match = _SKU_RE.search(text or "")
    if sku_match:
        entities["sku"] = sku_match.group(1).upper()

    email_match = _EMAIL_RE.search(text or "")
    if email_match:
        entities["email"] = email_match.group(0).lower()

    amount_match = _AMOUNT_RE.search(text or "")
    if amount_match:
        entities["amount"] = float(amount_match.group(1))

    lowered = (text or "").lower()
    for alias, full_name in _PRODUCT_ALIASES.items():
        if alias in lowered:
            entities["product_name"] = full_name
            break

    # Carry forward entities from recent history if query is an elliptical follow-up
    if recent_history and _FOLLOWUP_PRONOUNS.search(text or ""):
        for prev in reversed(recent_history[-4:]):
            prev_text = prev.get("content") or ""
            if "order_number" not in entities:
                m = _ORDER_RE.search(prev_text)
                if m:
                    entities["order_number"] = m.group(1).upper().replace(" ", "-").replace("_", "-")
            if "product_name" not in entities:
                pl = prev_text.lower()
                for alias, full_name in _PRODUCT_ALIASES.items():
                    if alias in pl:
                        entities["product_name"] = full_name
                        break

    return entities


def rewrite_query_with_context(
    original_query: str,
    entities: dict[str, Any],
    recent_history: list[dict[str, str]] | None = None,
) -> str:
    """Resolve pronouns and short follow-ups into a standalone retrieval query."""
    q = (original_query or "").strip()
    if not recent_history or len(q.split()) > 16:
        return q

    has_pronoun = bool(_FOLLOWUP_PRONOUNS.search(q))
    is_short_followup = len(q.split()) <= 6
    if not (has_pronoun or is_short_followup):
        return q

    additions: list[str] = []
    product = entities.get("product_name")
    order_num = entities.get("order_number")
    if product and product.lower() not in q.lower():
        additions.append(product)
    if order_num and order_num.lower() not in q.lower():
        additions.append(f"order {order_num}")

    if not additions:
        # Borrow keywords from most recent user turn if still ambiguous
        for msg in reversed(recent_history[-4:]):
            if msg.get("role") == "user" and msg.get("content") and msg["content"].strip() != q:
                prev_snippet = msg["content"].strip()[:100]
                return f"{q} (context: {prev_snippet})"
        return q

    return f"{q} ({', '.join(additions)})"


def classify_intent(
    query: str,
    recent_history: list[dict[str, str]] | None = None,
) -> IntentClassification:
    """Classify customer query into one of 13 structured intents with Pydantic validation."""
    text = (query or "").strip()
    lowered = text.lower()
    entities = extract_entities(text, recent_history)

    scores: dict[str, float] = {}
    for intent, rules in _INTENT_RULES:
        best = 0.0
        for pattern, weight in rules:
            if re.search(pattern, lowered, re.I):
                best = max(best, weight)
        if best > 0:
            scores[intent] = best

    # Sentiment detection
    if _URGENT_WORDS.search(text):
        sentiment = "urgent"
    elif _NEGATIVE_WORDS.search(text):
        sentiment = "negative"
    elif _POSITIVE_WORDS.search(text):
        sentiment = "positive"
    else:
        sentiment = "neutral"

    # Boost order/return/product intents when specific entities appear
    if "order_number" in entities and "refund_request" not in scores and "return_request" not in scores:
        scores["order_inquiry"] = max(scores.get("order_inquiry", 0.0), 0.88)

    if not scores:
        intent = "unknown"
        confidence = 0.35
        reasoning = "No strong intent rule matched; routing through general RAG fallback."
    else:
        # Prefer human_agent_request or complaint on ties
        priority_order = {
            "human_agent_request": 12,
            "complaint": 11,
            "refund_request": 10,
            "return_request": 9,
            "order_inquiry": 8,
            "shipping_inquiry": 7,
            "payment_issue": 6,
            "account_assistance": 5,
            "technical_support": 4,
            "product_inquiry": 3,
            "general_faq": 2,
            "greeting": 1,
        }
        ranked = sorted(
            scores.items(),
            key=lambda kv: (kv[1], priority_order.get(kv[0], 0)),
            reverse=True,
        )
        intent, top_score = ranked[0]
        confidence = round(min(0.98, max(0.45, top_score)), 2)
        reasoning = f"Matched {intent} signals with score {confidence:.2f}."

    requires_human = (
        intent == "human_agent_request"
        or (intent == "complaint" and sentiment in ("urgent", "negative"))
        or (intent == "account_assistance" and bool(re.search(r"hacked|unauthorized|stolen|fraud", lowered)))
    )
    requires_tool = intent in (
        "order_inquiry",
        "shipping_inquiry",
        "return_request",
        "product_inquiry",
        "human_agent_request",
    )

    return IntentClassification(
        intent=intent,  # type: ignore[arg-type]
        confidence=confidence,
        entities=entities,
        requires_human=requires_human,
        requires_tool=requires_tool,
        sentiment=sentiment,  # type: ignore[arg-type]
        reasoning=reasoning,
    )
