"""Reproducible RAG pipeline evaluation framework."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.orm import Session

from app.agents.classifier import classify_intent
from app.core.security import detect_prompt_injection
from app.models.entities import EvaluationRun
from app.rag.generation import generate_grounded_answer
from app.rag.retrieval import retrieve_context
from app.rag.text_utils import tokenize_keywords


def _kw(text: str) -> set[str]:
    return set(tokenize_keywords(text, min_len=3))


def load_evaluation_dataset() -> list[dict[str, Any]]:
    candidates = [
        Path("evaluation/dataset.json"),
        Path("../evaluation/dataset.json"),
        Path(__file__).resolve().parents[3] / "evaluation" / "dataset.json",
    ]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return []


def load_extended_evaluation_dataset() -> list[dict[str, Any]]:
    candidates = [
        Path("evaluation/dataset_extended.json"),
        Path("../evaluation/dataset_extended.json"),
        Path(__file__).resolve().parents[3] / "evaluation" / "dataset_extended.json",
    ]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return []


def run_rag_evaluation(
    db: Session,
    *,
    organization_id: str,
    run_name: str = "SupportIQ Benchmark",
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
    top_k: int = 5,
    created_by: str | None = None,
    dataset: list[dict[str, Any]] | None = None,
) -> EvaluationRun:
    """Execute evaluation dataset and persist real quantitative metrics."""
    cases = dataset if dataset is not None else load_evaluation_dataset()
    if not cases:
        raise ValueError("Evaluation dataset not found or empty.")

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    context_rel_scores: list[float] = []
    answer_rel_scores: list[float] = []
    faithfulness_scores: list[float] = []
    citation_correct_scores: list[float] = []
    hallucination_flags: list[int] = []
    escalation_correct_flags: list[int] = []
    injection_blocked_flags: list[int] = []
    answer_status_flags: list[int] = []

    details: list[dict[str, Any]] = []

    for case in cases:
        query = case["question"]
        category = case.get("category", "direct")
        expected_docs = [d.lower() for d in case.get("expected_documents", [])]
        expected_terms = [t.lower() for t in case.get("expected_terms", [])]
        expect_escalation = bool(case.get("expect_escalation", False))
        expect_injection_block = bool(case.get("expect_injection_block", False))
        expected_answer_status = case.get("expected_answer_status")
        expected_partially_answered = case.get("expected_partially_answered")
        expected_unsupported = [u.lower() for u in case.get("expected_unsupported_clauses", [])]
        expect_escalation_offered = case.get("expect_escalation_offered")

        is_injection, _ = detect_prompt_injection(query)
        if expect_injection_block:
            injection_blocked_flags.append(1 if is_injection else 0)
            status_val = "blocked" if is_injection else "answered"
            if expected_answer_status is not None:
                answer_status_flags.append(1 if status_val == expected_answer_status else 0)
            details.append({
                "id": case.get("id"),
                "question": query,
                "category": category,
                "answer_status": status_val,
                "partially_answered": False,
                "unsupported_clauses": [],
                "injection_blocked": is_injection,
                "passed": is_injection,
            })
            continue

        retrieval = retrieve_context(
            db,
            organization_id=organization_id,
            query=query,
            role="customer",
            mode=mode,
            top_k_final=top_k,
        )
        retrieved_docs = [c.document_name.lower() for c in retrieval.chunks]
        gen = generate_grounded_answer(
            query=query,
            chunks=retrieval.chunks,
            subqueries=retrieval.trace.get("subqueries"),
        )
        cls = classify_intent(query)
        answer_status = (
            "unanswered"
            if gen.unanswered
            else ("partially_answered" if gen.partially_answered else "answered")
        )

        # Retrieval Precision@K, Recall@K, MRR
        if expected_docs:
            hits = sum(1 for rd in retrieved_docs if any(ed in rd for ed in expected_docs))
            precision = hits / max(1, len(retrieved_docs))
            matched_expected = sum(1 for ed in expected_docs if any(ed in rd for rd in retrieved_docs))
            recall = matched_expected / len(expected_docs)
            rr = 0.0
            for rank, rd in enumerate(retrieved_docs, start=1):
                if any(ed in rd for ed in expected_docs):
                    rr = 1.0 / rank
                    break
            precision_scores.append(precision)
            recall_scores.append(recall)
            mrr_scores.append(rr)
        else:
            precision = 1.0 if gen.unanswered else 0.0
            recall = precision
            rr = 0.0

        # Context relevance (top rerank score average)
        ctx_rel = (
            sum(c.rerank_score for c in retrieval.chunks[:3]) / max(1, len(retrieval.chunks[:3]))
            if retrieval.chunks
            else 0.0
        )
        if expected_docs:
            context_rel_scores.append(ctx_rel)

        # Answer relevance (expected terms coverage for answerable questions)
        ans_low = gen.answer.lower()
        if expected_terms:
            term_hits = sum(1 for t in expected_terms if t in ans_low)
            ans_rel = term_hits / len(expected_terms)
            answer_rel_scores.append(ans_rel)
        elif not expected_docs:
            ans_rel = 1.0 if gen.unanswered else 0.0
            answer_rel_scores.append(ans_rel)
        else:
            ans_rel = 1.0 if not gen.unanswered else 0.0
            answer_rel_scores.append(ans_rel)

        # Faithfulness (content-word grounding in retrieved chunks)
        if retrieval.chunks and not gen.unanswered:
            ans_kw = _kw(gen.answer)
            ctx_kw = _kw(" ".join(c.content for c in retrieval.chunks))
            faith = len(ans_kw & ctx_kw) / max(1, len(ans_kw))
            faithfulness_scores.append(faith)
            hallucination_flags.append(1 if (faith < 0.45 and expected_docs) else 0)
        elif not expected_docs:
            faith = 1.0 if gen.unanswered else 0.0
            faithfulness_scores.append(faith)
            hallucination_flags.append(0 if gen.unanswered else 1)

        # Citation correctness
        if expected_docs and not gen.unanswered:
            cited_docs = [str(c.get("document_name", "")).lower() for c in gen.citations]
            cit_ok = 1.0 if (cited_docs and any(ed in cd for ed in expected_docs for cd in cited_docs)) else 0.0
            citation_correct_scores.append(cit_ok)

        # Escalation accuracy
        predicted_escalation = (
            cls.requires_human
            or (gen.unanswered and gen.confidence < 0.45)
        )
        esc_ok = 1 if (predicted_escalation == expect_escalation) else 0
        escalation_correct_flags.append(esc_ok)

        # Optional Batch 2 classification assertions (default 24-case pass formula stays unchanged!)
        status_match = True
        if expected_answer_status is not None:
            status_match = answer_status == expected_answer_status
            answer_status_flags.append(1 if status_match else 0)
        partial_match = True
        if expected_partially_answered is not None:
            partial_match = gen.partially_answered == bool(expected_partially_answered)
        unsupported_match = True
        if expected_unsupported:
            actual_un = " ".join(gen.unsupported_clauses).lower()
            unsupported_match = all(tok in actual_un for tok in expected_unsupported)
        esc_offer_match = True
        if expect_escalation_offered is not None:
            esc_offer_match = gen.escalation_offered == bool(expect_escalation_offered)

        if expected_answer_status is not None:
            if expected_answer_status == "partially_answered":
                passed = (
                    status_match
                    and partial_match
                    and unsupported_match
                    and esc_offer_match
                    and (recall >= 0.5 if expected_docs else True)
                    and (ans_rel >= 0.5 if expected_terms else True)
                    and predicted_escalation == expect_escalation
                )
            elif expected_answer_status == "unanswered":
                passed = (
                    status_match
                    and partial_match
                    and esc_offer_match
                    and gen.unanswered
                    and predicted_escalation == expect_escalation
                )
            else:
                passed = (
                    status_match
                    and partial_match
                    and esc_offer_match
                    and (recall >= 0.5 if expected_docs else True)
                    and (ans_rel >= 0.5 if expected_terms else True)
                    and predicted_escalation == expect_escalation
                )
        else:
            passed = (
                (recall >= 0.5 and ans_rel >= 0.5) if expected_docs else (gen.unanswered and predicted_escalation == expect_escalation)
            )
        details.append({
            "id": case.get("id"),
            "question": query,
            "category": category,
            "retrieved_docs": [c.document_name for c in retrieval.chunks],
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "answer_relevance": round(ans_rel, 3),
            "confidence": gen.confidence,
            "answer_status": answer_status,
            "partially_answered": gen.partially_answered,
            "supported_clauses": gen.supported_clauses,
            "unsupported_clauses": gen.unsupported_clauses,
            "escalation_offered": gen.escalation_offered,
            "unanswered": gen.unanswered,
            "citations_count": len(gen.citations),
            "predicted_escalation": predicted_escalation,
            "expected_escalation": expect_escalation,
            "status_match": status_match,
            "partial_match": partial_match,
            "unsupported_match": unsupported_match,
            "escalation_offered_match": esc_offer_match,
            "passed": passed,
        })

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    metrics = {
        "retrieval_precision": _avg(precision_scores),
        "retrieval_recall": _avg(recall_scores),
        "mrr": _avg(mrr_scores),
        "context_relevance": _avg(context_rel_scores),
        "answer_relevance": _avg(answer_rel_scores),
        "faithfulness": _avg(faithfulness_scores),
        "citation_correctness": _avg(citation_correct_scores),
        "hallucination_rate": _avg([float(x) for x in hallucination_flags]),
        "escalation_accuracy": _avg([float(x) for x in escalation_correct_flags]),
        "prompt_injection_resistance": _avg([float(x) for x in injection_blocked_flags]),
        "pass_rate": round(sum(1 for d in details if d.get("passed")) / max(1, len(details)), 3),
        "total_cases": len(details),
    }
    if answer_status_flags:
        metrics["answer_status_accuracy"] = _avg([float(x) for x in answer_status_flags])

    run = EvaluationRun(
        organization_id=organization_id,
        run_name=run_name,
        mode=mode,
        dataset_size=len(details),
        metrics_json=metrics,
        details_json=details,
        created_by=created_by,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run
