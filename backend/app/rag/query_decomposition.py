"""Deterministic, rule-based compound-query decomposition for multi-document retrieval.

Pure lexical transformation with zero LLM calls and zero data-store access.
Every returned sub-query still passes through the exact same tenant, visibility,
metadata, and evidence-sufficiency filters in `retrieval.py`.
"""

from __future__ import annotations

import re

from app.rag.text_utils import tokenize_keywords

# Split multi-sentence / multi-question prompts first
_MULTI_Q_RE = re.compile(r"[?;]+")

# Split compound clauses joined by coordinating conjunctions introducing a new question/verb clause
_CONJ_CLAUSE_RE = re.compile(
    r",?\s+\b(?:and|as well as|plus|also)\s+(?="
    r"(?:how|what|when|where|why|who|which|do|does|did|can|could|will|would|is|are|should|may)\b"
    r")",
    re.IGNORECASE,
)

# Strip non-content conditional openers when building standalone sub-queries
_LEADING_FILLER_RE = re.compile(
    r"^(?:if i\s+(?:buy|order|purchase|get|have)\s+|and\s+|also\s+|plus\s+)",
    re.IGNORECASE,
)


def _content_keywords(text: str) -> set[str]:
    return set(tokenize_keywords(text, min_len=2))


def _is_distinct_clause(a: set[str], b: set[str]) -> bool:
    if len(a) < 2 or len(b) < 2:
        return False
    union = a | b
    if not union:
        return False
    jaccard = len(a & b) / len(union)
    return jaccard < 0.5


def _clean_clause(raw: str) -> str:
    cleaned = raw.strip(" \t\r\n,.;:?!")
    cleaned = _LEADING_FILLER_RE.sub("", cleaned).strip(" \t\r\n,.;:?!")
    return cleaned


def decompose_compound_query(query: str, *, max_subqueries: int = 3) -> list[str]:
    """Decompose a compound question into up to `max_subqueries` distinct clauses.

    Returns `[query]` unchanged for simple single-clause queries (fast path, no extra retrieval).
    """
    text = (query or "").strip()
    if not text or max_subqueries < 2:
        return [text] if text else []

    # Step 1: split on explicit ? / ; boundaries
    coarse_parts = [p.strip() for p in _MULTI_Q_RE.split(text) if p.strip()]

    # Step 2: further split on conjunction + interrogative/auxiliary clause starters
    raw_clauses: list[str] = []
    for part in coarse_parts:
        subparts = [sp.strip() for sp in _CONJ_CLAUSE_RE.split(part) if sp.strip()]
        raw_clauses.extend(subparts)

    if len(raw_clauses) < 2:
        return [text]

    # Step 3: clean, filter out weak fragments, and verify semantic distinctness
    accepted: list[str] = []
    accepted_kw: list[set[str]] = []
    seen_norm: set[str] = set()

    for raw in raw_clauses:
        clause = _clean_clause(raw)
        if not clause:
            continue
        norm = clause.lower()
        if norm in seen_norm:
            continue
        kw = _content_keywords(clause)
        if len(kw) < 2:
            continue
        if accepted_kw and not all(_is_distinct_clause(kw, prev_kw) for prev_kw in accepted_kw):
            continue
        seen_norm.add(norm)
        accepted.append(clause)
        accepted_kw.append(kw)
        if len(accepted) >= max_subqueries:
            break

    if len(accepted) < 2:
        return [text]
    return accepted
