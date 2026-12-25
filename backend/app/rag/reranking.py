"""Cross-encoder reranking with score validation, thread-safe batching, and explicit lexical fallback."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag.text_utils import tokenize_keywords

logger = get_logger(__name__)


class RerankerScoreError(ValueError):
    """Raised when a reranker returns malformed, mismatched, or non-finite scores."""


def _keywords(text: str) -> list[str]:
    return tokenize_keywords(text, min_len=2)


def _resolve_device(requested_device: str) -> str:
    dev = (requested_device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return dev
            logger.warning("CUDA device '%s' requested for reranker but unavailable; falling back to CPU.", dev)
            return "cpu"
        except Exception:
            logger.warning("PyTorch CUDA probe failed for reranker device '%s'; falling back to CPU.", dev)
            return "cpu"
    return "cpu" if dev not in ("mps",) else dev


def validate_and_normalize_rerank_scores(raw_scores: Any, expected_count: int) -> list[float]:
    """Validate CrossEncoder logits and sigmoid-normalize deterministically into [0.0, 1.0]."""
    if raw_scores is None:
        raise RerankerScoreError("Reranker returned None instead of a score sequence.")
    try:
        values = list(raw_scores)
    except TypeError as exc:
        raise RerankerScoreError(f"Reranker returned non-iterable scores: {type(raw_scores).__name__}") from exc

    if len(values) != expected_count:
        raise RerankerScoreError(
            f"Reranker score count mismatch: expected {expected_count}, got {len(values)}."
        )

    normalized: list[float] = []
    for raw in values:
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise RerankerScoreError(f"Reranker returned non-numeric score: {raw!r}") from exc
        if not math.isfinite(val):
            raise RerankerScoreError(f"Reranker returned non-finite score: {val!r}")
        # Clamp extreme logits before exp() to avoid OverflowError while preserving ordering.
        clamped = max(-60.0, min(60.0, val))
        prob = 1.0 / (1.0 + math.exp(-clamped))
        normalized.append(round(max(0.0, min(1.0, prob)), 4))
    return normalized


@dataclass
class RerankCandidate:
    chunk_id: str
    content: str
    section_heading: Optional[str]
    document_name: str
    prior_score: float


class LexicalReranker:
    """Deterministic lexical/coverage reranker (explicit fallback when CrossEncoder is unavailable)."""

    def __init__(self, *, is_fallback: bool = False, fallback_reason: Optional[str] = None) -> None:
        self.backend_name = "lexical-overlap-reranker"
        self.model_name = "lexical-overlap-reranker"
        self.device = "cpu"
        self.batch_size = 0
        self.is_fallback = is_fallback
        self.fallback_reason = fallback_reason
        self.init_latency_ms = 0

    def score(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        if not candidates:
            return []
        q_terms = _keywords(query)
        q_set = set(q_terms)
        q_stems = {t[:5] for t in q_terms if len(t) >= 4}
        q_phrase = " ".join(q_terms)
        scores: list[float] = []

        for cand in candidates:
            body_low = (cand.content or "").lower()
            head_low = f"{cand.document_name} {cand.section_heading or ''}".lower()
            body_tokens = set(_keywords(body_low))
            head_tokens = set(_keywords(head_low))

            if not q_set:
                scores.append(round(max(0.0, min(1.0, cand.prior_score)), 4))
                continue

            exact_cov = len(q_set & body_tokens) / len(q_set)
            head_cov = len(q_set & head_tokens) / len(q_set)
            body_stems = {t[:5] for t in body_tokens if len(t) >= 4}
            stem_cov = len(q_stems & body_stems) / len(q_stems) if q_stems else exact_cov

            phrase_bonus = 0.12 if (len(q_phrase) >= 6 and q_phrase in body_low) else 0.0
            bigram_bonus = 0.0
            if len(q_terms) >= 2:
                bigrams = [f"{q_terms[i]} {q_terms[i+1]}" for i in range(len(q_terms) - 1)]
                matched_bg = sum(1 for bg in bigrams if bg in body_low or bg in head_low)
                bigram_bonus = 0.12 * (matched_bg / len(bigrams))

            combined = (
                0.38 * exact_cov
                + 0.16 * stem_cov
                + 0.18 * head_cov
                + 0.28 * min(1.0, max(0.0, cand.prior_score))
                + phrase_bonus
                + bigram_bonus
            )
            scores.append(round(max(0.0, min(1.0, combined)), 4))

        return scores

    def score_with_metadata(
        self, query: str, candidates: list[RerankCandidate]
    ) -> tuple[list[float], dict[str, Any]]:
        started = time.perf_counter()
        scores = self.score(query, candidates)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return scores, {
            "reranker_backend": self.backend_name,
            "reranker_model": self.model_name,
            "reranker_device": self.device,
            "reranker_is_fallback": self.is_fallback,
            "reranker_fallback_reason": self.fallback_reason,
            "reranker_latency_ms": latency_ms,
        }


class CrossEncoderReranker:
    """Production semantic reranker backed by SentenceTransformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 16,
        model_override: Any = None,
    ) -> None:
        started = time.perf_counter()
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.batch_size = max(1, int(batch_size))
        self.is_fallback = False
        self.fallback_reason: Optional[str] = None
        self._predict_lock = threading.Lock()
        self._fallback = LexicalReranker(is_fallback=True, fallback_reason="runtime_fallback")

        if model_override is not None:
            self._model = model_override
        else:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(model_name, device=self.device)

        self.backend_name = f"cross-encoder:{model_name}"
        self.init_latency_ms = int((time.perf_counter() - started) * 1000)

    def _predict_raw(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        pairs = [
            (query, f"{c.document_name} {c.section_heading or ''}\n{c.content}")
            for c in candidates
        ]
        with self._predict_lock:
            raw_scores = self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        return validate_and_normalize_rerank_scores(raw_scores, expected_count=len(candidates))

    def score_with_metadata(
        self, query: str, candidates: list[RerankCandidate]
    ) -> tuple[list[float], dict[str, Any]]:
        started = time.perf_counter()
        if not candidates:
            return [], {
                "reranker_backend": self.backend_name,
                "reranker_model": self.model_name,
                "reranker_device": self.device,
                "reranker_is_fallback": False,
                "reranker_fallback_reason": None,
                "reranker_latency_ms": 0.0,
            }

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            scores = [round(max(0.0, min(1.0, c.prior_score)), 4) for c in candidates]
            return scores, {
                "reranker_backend": self.backend_name,
                "reranker_model": self.model_name,
                "reranker_device": self.device,
                "reranker_is_fallback": False,
                "reranker_fallback_reason": None,
                "reranker_latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        try:
            scores = self._predict_raw(cleaned_query, candidates)
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return scores, {
                "reranker_backend": self.backend_name,
                "reranker_model": self.model_name,
                "reranker_device": self.device,
                "reranker_is_fallback": False,
                "reranker_fallback_reason": None,
                "reranker_latency_ms": latency_ms,
            }
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "CrossEncoder inference failed; falling back explicitly to lexical-overlap-reranker.",
                extra={"reranker_model": self.model_name, "error_type": type(exc).__name__},
            )
            fb_scores = self._fallback.score(cleaned_query, candidates)
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return fb_scores, {
                "reranker_backend": self._fallback.backend_name,
                "reranker_model": self._fallback.model_name,
                "reranker_device": self._fallback.device,
                "reranker_is_fallback": True,
                "reranker_fallback_reason": reason,
                "reranker_latency_ms": latency_ms,
            }

    def score(self, query: str, candidates: list[RerankCandidate]) -> list[float]:
        scores, _meta = self.score_with_metadata(query, candidates)
        return scores


_reranker_singleton: Optional[CrossEncoderReranker | LexicalReranker] = None
_reranker_lock = threading.Lock()


def get_reranker(force_provider: Optional[str] = None) -> CrossEncoderReranker | LexicalReranker:
    """Return a cached thread-safe reranker singleton; never silently masks fallback as CrossEncoder."""
    global _reranker_singleton
    with _reranker_lock:
        if _reranker_singleton is not None and not force_provider:
            return _reranker_singleton
        settings = get_settings()
        raw_desired = (force_provider or settings.resolved_reranker_backend).strip().lower()
        is_ce = raw_desired in ("cross_encoder", "cross-encoder", "crossencoder", "ce")
        if is_ce:
            try:
                reranker = CrossEncoderReranker(
                    model_name=settings.reranker_model,
                    device=settings.reranker_device,
                    batch_size=settings.reranker_batch_size,
                )
                if not force_provider:
                    _reranker_singleton = reranker
                logger.info(
                    "Reranker initialized.",
                    extra={
                        "reranker_backend": reranker.backend_name,
                        "reranker_device": reranker.device,
                        "reranker_batch_size": reranker.batch_size,
                        "init_latency_ms": reranker.init_latency_ms,
                        "is_fallback": False,
                    },
                )
                return reranker
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Cross-encoder unavailable (%s); falling back explicitly to lexical-overlap-reranker.",
                    exc,
                )
                fallback = LexicalReranker(is_fallback=True, fallback_reason=reason)
                if not force_provider:
                    _reranker_singleton = fallback
                return fallback

        explicit_lexical = LexicalReranker(is_fallback=False, fallback_reason=None)
        if not force_provider:
            _reranker_singleton = explicit_lexical
        return explicit_lexical


def get_reranker_status() -> dict[str, Any]:
    """Return safe diagnostic status for the active reranker without exposing secrets."""
    reranker = get_reranker()
    return {
        "reranker_backend": reranker.backend_name,
        "reranker_model": getattr(reranker, "model_name", reranker.backend_name),
        "reranker_device": getattr(reranker, "device", "cpu"),
        "reranker_is_fallback": bool(getattr(reranker, "is_fallback", False)),
        "reranker_fallback_reason": getattr(reranker, "fallback_reason", None),
        "reranker_init_latency_ms": int(getattr(reranker, "init_latency_ms", 0)),
    }


def reset_reranker_singleton() -> None:
    """Test helper to clear the cached reranker singleton."""
    global _reranker_singleton
    with _reranker_lock:
        _reranker_singleton = None
