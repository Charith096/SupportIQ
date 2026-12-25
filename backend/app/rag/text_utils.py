"""Shared tokenization, unified stopword handling, light stemming, and non-double-counted matching."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[a-z0-9]+")

# Single source of truth for stopwords across retrieval, reranking, and generation.
STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "during", "for", "from",
    "had", "happen", "happens", "has", "have", "here", "how",
    "i", "if", "in", "is", "it", "its",
    "may", "me", "might", "mine", "must", "my",
    "of", "on", "or", "our", "ours",
    "please", "shall", "should",
    "tell", "that", "the", "their", "them", "there", "these", "they", "this", "those", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom", "whose", "why", "will", "with", "would",
    "you", "your", "yours",
})

_SUFFIXES: tuple[str, ...] = (
    "izations", "ization", "ational", "fulness", "ousness", "iveness",
    "ments", "ment", "tions", "tion", "ation", "ities", "ity",
    "ings", "ing", "ness", "able", "ible",
    "ers", "er", "ies", "ied", "ed", "es", "s",
)


def light_stem(word: str) -> str:
    """Lightweight general English suffix stripper and doubled-consonant normalizer.

    Examples:
      - swim / swimming -> swim
      - ship / shipping / shipments -> ship
      - damage / damaged / damages -> damag
      - charge / charging / charger -> charg
      - refund / refunds / refunded -> refund
    """
    w = (word or "").lower()
    if len(w) <= 3:
        return w
    for suffix in _SUFFIXES:
        if suffix == "s" and w.endswith("ss"):
            continue
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            break
    if len(w) >= 4 and w.endswith("e"):
        w = w[:-1]
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] in "bdfglmnprst":
        w = w[:-1]
    return w


def tokenize_keywords(text: str, *, min_len: int = 2) -> list[str]:
    """Extract lowercase alphanumeric tokens excluding unified stopwords."""
    return [
        tok
        for tok in WORD_RE.findall((text or "").lower())
        if len(tok) >= min_len and tok not in STOPWORDS
    ]


def keyword_match_score(
    query_terms: set[str] | list[str],
    text_terms: set[str] | list[str],
    *,
    stem_weight: float = 0.6,
) -> tuple[int, float]:
    """Score query-term overlap without double-counting exact and stem matches.

    Each distinct query term contributes AT MOST once:
      - 1.0 if exact match is present in `text_terms`
      - `stem_weight` (default 0.6) if NOT exact, and `light_stem` matches (len >= 4)
      - 0.0 otherwise

    Returns `(distinct_matched_count, weighted_coverage_ratio)`.
    """
    q_set = set(query_terms)
    if not q_set:
        return 0, 0.0

    t_set = set(text_terms)
    t_stems = {light_stem(w) for w in t_set if len(w) >= 4}
    t_prefixes = {w[:5] for w in t_set if len(w) >= 5}

    matched_count = 0
    weighted_sum = 0.0

    for term in q_set:
        if term in t_set:
            matched_count += 1
            weighted_sum += 1.0
        elif len(term) >= 4 and (
            light_stem(term) in t_stems or (len(term) >= 5 and term[:5] in t_prefixes)
        ):
            matched_count += 1
            weighted_sum += stem_weight

    return matched_count, weighted_sum / len(q_set)
