"""Hybrid RAG retrieval combining dense vector search, BM25 keyword search,
Reciprocal Rank Fusion (RRF), compound-query decomposition, metadata filtering,
CrossEncoder + normalized blended reranking, and score thresholds.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import Document, DocumentChunk
from app.rag.embeddings import get_embedding_provider, get_vector_store
from app.rag.query_decomposition import decompose_compound_query
from app.rag.reranking import RerankCandidate, get_reranker
from app.rag.text_utils import tokenize_keywords


def _tokenize_bm25(text: str) -> list[str]:
    return tokenize_keywords(text, min_len=2)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    section_heading: Optional[str]
    page_number: Optional[int]
    version: int
    category: str
    visibility: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    raw_rerank_score: Optional[float] = None


@dataclass
class RetrievalResult:
    query: str
    mode: str
    chunks: list[RetrievedChunk]
    trace: dict[str, Any] = field(default_factory=dict)


def blend_rerank_score(
    *,
    ce_score: float,
    dense_score: float,
    bm25_score: float,
    norm_rrf: float,
    is_cross_encoder: bool,
    enabled: bool = True,
    w_ce: float = 0.50,
    w_dense: float = 0.35,
    w_rrf: float = 0.15,
) -> float:
    """Compute a normalized blended score combining CrossEncoder, dense similarity, and anchored RRF.

    - Only blends when the CrossEncoder actually ran (never alters `LexicalReranker` fallback scores).
    - Anchors relative `norm_rrf` by `max(dense_score, bm25_score)` so irrelevant out-of-scope queries
      cannot receive an artificial `1.0` RRF boost.
    """
    ce = max(0.0, min(1.0, float(ce_score)))
    if not (is_cross_encoder and enabled):
        return round(ce, 4)

    total_w = max(0.0, float(w_ce)) + max(0.0, float(w_dense)) + max(0.0, float(w_rrf))
    if total_w <= 0.0:
        return round(ce, 4)

    nw_ce = max(0.0, float(w_ce)) / total_w
    nw_dense = max(0.0, float(w_dense)) / total_w
    nw_rrf = max(0.0, float(w_rrf)) / total_w

    dense = max(0.0, min(1.0, float(dense_score)))
    bm25 = max(0.0, min(1.0, float(bm25_score)))
    rrf_norm = max(0.0, min(1.0, float(norm_rrf)))
    rrf_support = rrf_norm * min(1.0, max(dense, bm25))

    blended = nw_ce * ce + nw_dense * dense + nw_rrf * rrf_support
    return round(max(0.0, min(1.0, blended)), 4)


def _bm25_search(
    query: str,
    corpus: list[tuple[DocumentChunk, Document]],
    top_k: int,
) -> dict[str, float]:
    """BM25Okapi scoring over tenant- and visibility-filtered DocumentChunk rows."""
    if not corpus:
        return {}

    query_tokens = _tokenize_bm25(query)
    if not query_tokens:
        return {}

    docs_tokens = [
        _tokenize_bm25(f"{doc.title} {chunk.section_heading or ''} {chunk.content}")
        for chunk, doc in corpus
    ]
    n_docs = len(docs_tokens)
    doc_lens = [len(dt) for dt in docs_tokens]
    avgdl = sum(doc_lens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in docs_tokens:
        for tok in set(dt):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    unique_q_tokens = set(query_tokens)
    total_q_terms = max(1, len(unique_q_tokens))
    raw_scores: list[tuple[str, float, float]] = []

    for (chunk, _doc), dt, dl in zip(corpus, docs_tokens, doc_lens):
        if not dt:
            continue
        tf_map = Counter(dt)
        score = 0.0
        matched_unique = 0
        for q_tok in unique_q_tokens:
            tf = tf_map.get(q_tok, 0)
            if tf == 0:
                continue
            matched_unique += 1
            doc_freq = df.get(q_tok, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1e-6, avgdl)))
            score += idf * (tf * (k1 + 1.0)) / denom
        if score > 0:
            coverage = matched_unique / total_q_terms
            raw_scores.append((chunk.id, score, coverage))

    if not raw_scores:
        return {}

    raw_scores.sort(key=lambda item: (item[1] * item[2], item[1]), reverse=True)
    max_score = max(item[1] for item in raw_scores) or 1.0
    return {
        cid: round(min(1.0, val / max(max_score, 2.0)) * coverage, 4)
        for cid, val, coverage in raw_scores[:top_k]
    }


def _retrieve_single_pass(
    *,
    query: str,
    organization_id: str,
    corpus: list[tuple[DocumentChunk, Document]],
    chunk_lookup: dict[str, tuple[DocumentChunk, Document]],
    vec_filters: dict[str, Any],
    embedder: Any,
    vector_store: Any,
    reranker: Any,
    mode: Literal["hybrid", "dense", "bm25"],
    top_k_dense: int,
    top_k_bm25: int,
    top_k_final: int,
    hybrid_alpha: float,
    reranker_top_n: int,
    hybrid_rerank_enabled: bool,
    w_ce: float,
    w_dense: float,
    w_rrf: float,
) -> tuple[list[RetrievedChunk], dict[str, Any]]:
    """Run one tenant-, visibility-, and metadata-filtered retrieval + rerank pass."""
    dense_scores: dict[str, float] = {}
    dense_rank: dict[str, int] = {}
    embedding_latency_ms = 0.0
    vector_search_latency_ms = 0.0

    if mode in ("hybrid", "dense"):
        t_emb = time.perf_counter()
        q_emb = embedder.embed_query(query)
        embedding_latency_ms = (time.perf_counter() - t_emb) * 1000

        t_vec = time.perf_counter()
        vec_hits = vector_store.query(
            organization_id=organization_id,
            query_embedding=q_emb,
            top_k=max(top_k_dense, top_k_final * 2),
            filters=vec_filters,
        )
        vector_search_latency_ms = (time.perf_counter() - t_vec) * 1000

        rank = 1
        for hit in vec_hits:
            if hit.chunk_id not in chunk_lookup:
                continue  # double safety check against stale/superseded/unauthorized chunks
            dense_scores[hit.chunk_id] = hit.score
            dense_rank[hit.chunk_id] = rank
            rank += 1

    bm25_scores: dict[str, float] = {}
    bm25_rank: dict[str, int] = {}
    bm25_latency_ms = 0.0
    if mode in ("hybrid", "bm25"):
        t_bm25 = time.perf_counter()
        bm25_scores = _bm25_search(query, corpus, top_k=max(top_k_bm25, top_k_final * 2))
        bm25_latency_ms = (time.perf_counter() - t_bm25) * 1000
        for rank, cid in enumerate(bm25_scores.keys(), start=1):
            bm25_rank[cid] = rank

    t_fusion = time.perf_counter()
    candidate_ids = set(dense_scores.keys()) | set(bm25_scores.keys())
    if not candidate_ids:
        return [], {
            "dense_hits": len(dense_scores),
            "bm25_hits": len(bm25_scores),
            "candidates_fused": 0,
            "retrieval_candidate_count": 0,
            "embedding_latency_ms": embedding_latency_ms,
            "vector_search_latency_ms": vector_search_latency_ms,
            "bm25_latency_ms": bm25_latency_ms,
            "fusion_latency_ms": (time.perf_counter() - t_fusion) * 1000,
            "reranker_latency_ms": 0.0,
            "reranker_backend": reranker.backend_name,
            "reranker_model": getattr(reranker, "model_name", reranker.backend_name),
            "reranker_is_fallback": bool(getattr(reranker, "is_fallback", False)),
            "reranker_fallback_reason": getattr(reranker, "fallback_reason", None),
        }

    rrf_k = 60.0
    fused: list[tuple[str, float, float]] = []
    for cid in candidate_ids:
        d_s = dense_scores.get(cid, 0.0)
        b_s = bm25_scores.get(cid, 0.0)
        if mode == "dense":
            rrf = 1.0 / (rrf_k + dense_rank[cid]) if cid in dense_rank else 0.0
            prior = d_s
        elif mode == "bm25":
            rrf = 1.0 / (rrf_k + bm25_rank[cid]) if cid in bm25_rank else 0.0
            prior = b_s
        else:
            d_part = (hybrid_alpha / (rrf_k + dense_rank[cid])) if cid in dense_rank else 0.0
            b_part = ((1.0 - hybrid_alpha) / (rrf_k + bm25_rank[cid])) if cid in bm25_rank else 0.0
            rrf = d_part + b_part
            prior = hybrid_alpha * d_s + (1.0 - hybrid_alpha) * b_s
        fused.append((cid, rrf, prior))

    max_rrf = max((f[1] for f in fused), default=1.0) or 1.0
    fused.sort(key=lambda f: (f[1], f[2], f[0]), reverse=True)
    cap = max(1, int(reranker_top_n))
    reranker_limit = min(max(top_k_final * 3, min(12, cap)), cap)
    shortlist = fused[:reranker_limit]
    fusion_latency_ms = (time.perf_counter() - t_fusion) * 1000

    rerank_inputs = [
        RerankCandidate(
            chunk_id=cid,
            content=chunk_lookup[cid][0].content,
            section_heading=chunk_lookup[cid][0].section_heading,
            document_name=chunk_lookup[cid][1].title,
            prior_score=prior,
        )
        for cid, _rrf, prior in shortlist
    ]
    if hasattr(reranker, "score_with_metadata"):
        raw_rerank_scores, rerank_meta = reranker.score_with_metadata(query, rerank_inputs)
    else:
        t_rr = time.perf_counter()
        raw_rerank_scores = reranker.score(query, rerank_inputs)
        rerank_meta = {
            "reranker_backend": reranker.backend_name,
            "reranker_model": getattr(reranker, "model_name", reranker.backend_name),
            "reranker_is_fallback": bool(getattr(reranker, "is_fallback", False)),
            "reranker_fallback_reason": getattr(reranker, "fallback_reason", None),
            "reranker_latency_ms": round((time.perf_counter() - t_rr) * 1000, 2),
        }

    is_ce_active = str(rerank_meta.get("reranker_backend", "")).startswith("cross-encoder:") and not bool(
        rerank_meta.get("reranker_is_fallback", False)
    )

    ranked_chunks: list[RetrievedChunk] = []
    for (cid, rrf, _prior), raw_rr in zip(shortlist, raw_rerank_scores):
        if cid not in chunk_lookup:
            continue
        chunk, doc = chunk_lookup[cid]
        d_score = dense_scores.get(cid, 0.0)
        b_score = bm25_scores.get(cid, 0.0)
        norm_rrf = round(rrf / max_rrf, 4)
        final_score = blend_rerank_score(
            ce_score=raw_rr,
            dense_score=d_score,
            bm25_score=b_score,
            norm_rrf=norm_rrf,
            is_cross_encoder=is_ce_active,
            enabled=hybrid_rerank_enabled,
            w_ce=w_ce,
            w_dense=w_dense,
            w_rrf=w_rrf,
        )
        ranked_chunks.append(
            RetrievedChunk(
                chunk_id=cid,
                document_id=doc.id,
                document_name=doc.title,
                content=chunk.content,
                section_heading=chunk.section_heading,
                page_number=chunk.page_number,
                version=chunk.version,
                category=doc.category,
                visibility=doc.visibility,
                dense_score=round(d_score, 4),
                bm25_score=round(b_score, 4),
                rrf_score=norm_rrf,
                rerank_score=final_score,
                raw_rerank_score=round(float(raw_rr), 4),
            )
        )

    ranked_chunks.sort(
        key=lambda c: (c.rerank_score, c.rrf_score, c.dense_score + c.bm25_score, c.chunk_id),
        reverse=True,
    )
    return ranked_chunks, {
        "dense_hits": len(dense_scores),
        "bm25_hits": len(bm25_scores),
        "candidates_fused": len(candidate_ids),
        "retrieval_candidate_count": len(shortlist),
        "embedding_latency_ms": embedding_latency_ms,
        "vector_search_latency_ms": vector_search_latency_ms,
        "bm25_latency_ms": bm25_latency_ms,
        "fusion_latency_ms": fusion_latency_ms,
        "reranker_latency_ms": float(rerank_meta.get("reranker_latency_ms", 0.0)),
        "reranker_backend": rerank_meta["reranker_backend"],
        "reranker_model": rerank_meta["reranker_model"],
        "reranker_is_fallback": bool(rerank_meta["reranker_is_fallback"]),
        "reranker_fallback_reason": rerank_meta["reranker_fallback_reason"],
        "is_ce_active": is_ce_active,
    }


def _select_diverse_top_k(
    merged_chunks: dict[str, RetrievedChunk],
    subquery_rankings: list[list[RetrievedChunk]],
    *,
    min_relevance_score: float,
    top_k_final: int,
) -> list[RetrievedChunk]:
    """Select top-K passing chunks with per-subquery blended + RRF-consensus document coverage.

    - Single-clause queries (`len(subquery_rankings) < 2`) preserve pure descending blended order.
    - Compound queries reserve:
        1) each sub-query's #1 passing chunk by blended score, then
        2) each sub-query's #1 passing chunk by RRF consensus from a document not yet reserved
           by that sub-query (preventing entity-heavy manual chunks from crowding out distinct
           policy documents that already pass `min_relevance_score`).
    - Remaining slots are filled by descending blended score. No hard 1-chunk-per-doc cap is used.
    """
    if top_k_final <= 0:
        return []
    passing_ids = {cid for cid, ch in merged_chunks.items() if ch.rerank_score >= min_relevance_score}
    if not passing_ids:
        return []

    selected: list[RetrievedChunk] = []
    chosen_ids: set[str] = set()

    if len(subquery_rankings) >= 2:
        sq_reserved_docs: list[set[str]] = [set() for _ in subquery_rankings]

        # Pass 1: existing per-subquery blended-score reservation
        for sq_idx, sq_ranked in enumerate(subquery_rankings):
            for cand in sq_ranked:
                if cand.chunk_id in passing_ids and cand.chunk_id not in chosen_ids:
                    selected.append(merged_chunks[cand.chunk_id])
                    chosen_ids.add(cand.chunk_id)
                    sq_reserved_docs[sq_idx].add(cand.document_id)
                    break
            if len(selected) >= top_k_final:
                break

        # Pass 2 (Stage 3A Approach A): per-subquery RRF-consensus distinct-document reservation
        if len(selected) < top_k_final:
            for sq_idx, sq_ranked in enumerate(subquery_rankings):
                if len(selected) >= top_k_final:
                    break
                rrf_ordered = sorted(
                    (c for c in sq_ranked if c.chunk_id in passing_ids),
                    key=lambda c: (c.rrf_score, c.dense_score + c.bm25_score, c.rerank_score, c.chunk_id),
                    reverse=True,
                )
                for cand in rrf_ordered:
                    if cand.chunk_id in chosen_ids:
                        continue
                    if cand.document_id in sq_reserved_docs[sq_idx]:
                        continue
                    selected.append(merged_chunks[cand.chunk_id])
                    chosen_ids.add(cand.chunk_id)
                    sq_reserved_docs[sq_idx].add(cand.document_id)
                    break

    # Pass 3: fill remaining slots by descending blended score
    if len(selected) < top_k_final:
        remaining = [ch for cid, ch in merged_chunks.items() if cid in passing_ids and cid not in chosen_ids]
        remaining.sort(
            key=lambda c: (c.rerank_score, c.rrf_score, c.dense_score + c.bm25_score, c.chunk_id),
            reverse=True,
        )
        selected.extend(remaining[: top_k_final - len(selected)])

    selected.sort(
        key=lambda c: (c.rerank_score, c.rrf_score, c.dense_score + c.bm25_score, c.chunk_id),
        reverse=True,
    )
    return selected[:top_k_final]


def retrieve_context(
    db: Session,
    *,
    organization_id: str,
    query: str,
    role: str = "customer",
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
    top_k_dense: int = 10,
    top_k_bm25: int = 10,
    top_k_final: int = 5,
    hybrid_alpha: float = 0.6,
    min_relevance_score: float = 0.18,
    category: Optional[str] = None,
    document_id: Optional[str] = None,
) -> RetrievalResult:
    """Execute tenant-isolated hybrid retrieval with optional compound decomposition and blended reranking."""
    t_total_start = time.perf_counter()
    settings = get_settings()
    embedder = get_embedding_provider()
    vector_store = get_vector_store()
    reranker = get_reranker()

    allowed_visibility = ["public"] if role == "customer" else ["public", "internal"]

    # 1. Fetch eligible relational chunk records (strict tenant + latest + indexed + visibility filters)
    stmt = (
        select(DocumentChunk, Document)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.organization_id == organization_id,
            Document.organization_id == organization_id,
            Document.is_latest.is_(True),
            Document.status == "indexed",
            Document.visibility.in_(allowed_visibility),
        )
    )
    if category:
        stmt = stmt.where(Document.category == category)
    if document_id:
        stmt = stmt.where(Document.id == document_id)

    corpus = list(db.execute(stmt).all())
    chunk_lookup: dict[str, tuple[DocumentChunk, Document]] = {
        chunk.id: (chunk, doc) for chunk, doc in corpus
    }

    w_ce = settings.rerank_weight_cross_encoder
    w_dense = settings.rerank_weight_dense
    w_rrf = settings.rerank_weight_rrf
    hybrid_rerank_enabled = settings.hybrid_rerank_enabled

    if not chunk_lookup:
        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=[],
            trace={
                "corpus_size": 0,
                "dense_hits": 0,
                "bm25_hits": 0,
                "embedding_backend": embedder.backend_name,
                "embedding_model": getattr(embedder, "model_name", embedder.backend_name),
                "embedding_is_fallback": bool(getattr(embedder, "is_fallback", False)),
                "embedding_latency_ms": 0.0,
                "vector_store": vector_store.backend_name,
                "vector_store_backend": vector_store.backend_name,
                "vector_store_collection": getattr(vector_store, "collection_name", ""),
                "vector_store_is_fallback": bool(getattr(vector_store, "is_fallback", False)),
                "vector_search_latency_ms": 0.0,
                "bm25_latency_ms": 0.0,
                "fusion_latency_ms": 0.0,
                "decomposition_applied": False,
                "decomposition_latency_ms": 0.0,
                "subquery_count": 0,
                "hybrid_rerank_enabled": hybrid_rerank_enabled,
                "hybrid_rerank_weights": {"ce": w_ce, "dense": w_dense, "rrf": w_rrf},
                "rerank_normalization": "none",
                "reranker_backend": reranker.backend_name,
                "reranker_model": getattr(reranker, "model_name", reranker.backend_name),
                "reranker_is_fallback": bool(getattr(reranker, "is_fallback", False)),
                "reranker_fallback_reason": getattr(reranker, "fallback_reason", None),
                "reranker_latency_ms": 0.0,
                "retrieval_candidate_count": 0,
                "final_context_count": 0,
                "total_retrieval_latency_ms": round((time.perf_counter() - t_total_start) * 1000, 2),
                "reason": "no_indexed_documents",
            },
        )

    vec_filters: dict[str, Any] = {}
    if role == "customer":
        vec_filters["visibility"] = "public"
    if category:
        vec_filters["category"] = category
    if document_id:
        vec_filters["document_id"] = document_id

    # 2. Compound-query decomposition (strictly lexical; all sub-queries reuse filtered corpus & vec_filters)
    t_decomp = time.perf_counter()
    if settings.compound_query_decomposition_enabled:
        subqueries = decompose_compound_query(query, max_subqueries=settings.compound_query_max_subqueries)
    else:
        subqueries = [query]
    decomposition_applied = len(subqueries) >= 2
    decomposition_latency_ms = round((time.perf_counter() - t_decomp) * 1000, 2)

    # 3. Run original query pass (always) + optional decomposed clause passes
    pass_queries = [query] + (subqueries if decomposition_applied else [])
    merged_chunks: dict[str, RetrievedChunk] = {}
    subquery_rankings: list[list[RetrievedChunk]] = []

    emb_ms_total = 0.0
    vec_ms_total = 0.0
    bm25_ms_total = 0.0
    fusion_ms_total = 0.0
    rr_ms_total = 0.0
    max_dense_hits = 0
    max_bm25_hits = 0
    total_fused = 0
    total_candidates = 0
    last_rr_meta: dict[str, Any] = {}
    any_ce_active = False

    for idx, pq in enumerate(pass_queries):
        ranked, p_meta = _retrieve_single_pass(
            query=pq,
            organization_id=organization_id,
            corpus=corpus,
            chunk_lookup=chunk_lookup,
            vec_filters=vec_filters,
            embedder=embedder,
            vector_store=vector_store,
            reranker=reranker,
            mode=mode,
            top_k_dense=top_k_dense,
            top_k_bm25=top_k_bm25,
            top_k_final=top_k_final,
            hybrid_alpha=hybrid_alpha,
            reranker_top_n=settings.reranker_top_n,
            hybrid_rerank_enabled=hybrid_rerank_enabled,
            w_ce=w_ce,
            w_dense=w_dense,
            w_rrf=w_rrf,
        )
        emb_ms_total += p_meta["embedding_latency_ms"]
        vec_ms_total += p_meta["vector_search_latency_ms"]
        bm25_ms_total += p_meta["bm25_latency_ms"]
        fusion_ms_total += p_meta["fusion_latency_ms"]
        rr_ms_total += p_meta["reranker_latency_ms"]
        max_dense_hits = max(max_dense_hits, p_meta["dense_hits"])
        max_bm25_hits = max(max_bm25_hits, p_meta["bm25_hits"])
        total_fused = max(total_fused, p_meta["candidates_fused"])
        total_candidates += p_meta["retrieval_candidate_count"]
        last_rr_meta = p_meta
        if p_meta.get("is_ce_active"):
            any_ce_active = True

        if idx >= 1:
            subquery_rankings.append(ranked)

        for ch in ranked:
            prev = merged_chunks.get(ch.chunk_id)
            if prev is None or ch.rerank_score > prev.rerank_score:
                merged_chunks[ch.chunk_id] = ch

    # 4. Relevance threshold filtering (unchanged min_relevance_score) + clause-balanced diversity
    filtered_chunks = _select_diverse_top_k(
        merged_chunks,
        subquery_rankings,
        min_relevance_score=min_relevance_score,
        top_k_final=top_k_final,
    )
    top_all = max((c.rerank_score for c in merged_chunks.values()), default=0.0)
    total_retrieval_latency_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

    return RetrievalResult(
        query=query,
        mode=mode,
        chunks=filtered_chunks,
        trace={
            "corpus_size": len(chunk_lookup),
            "dense_hits": max_dense_hits,
            "bm25_hits": max_bm25_hits,
            "candidates_fused": total_fused,
            "retrieval_candidate_count": total_candidates,
            "returned_chunks": len(filtered_chunks),
            "final_context_count": len(filtered_chunks),
            "min_relevance_score": min_relevance_score,
            "top_rerank_score": filtered_chunks[0].rerank_score if filtered_chunks else top_all,
            "embedding_backend": embedder.backend_name,
            "embedding_model": getattr(embedder, "model_name", embedder.backend_name),
            "embedding_is_fallback": bool(getattr(embedder, "is_fallback", False)),
            "embedding_latency_ms": round(emb_ms_total, 2),
            "vector_store": vector_store.backend_name,
            "vector_store_backend": vector_store.backend_name,
            "vector_store_collection": getattr(vector_store, "collection_name", ""),
            "vector_store_is_fallback": bool(getattr(vector_store, "is_fallback", False)),
            "vector_search_latency_ms": round(vec_ms_total, 2),
            "bm25_latency_ms": round(bm25_ms_total, 2),
            "fusion_latency_ms": round(fusion_ms_total, 2),
            "decomposition_applied": decomposition_applied,
            "decomposition_latency_ms": decomposition_latency_ms,
            "subquery_count": len(subqueries) if decomposition_applied else 1,
            "subqueries": subqueries if decomposition_applied else [query],
            "hybrid_rerank_enabled": hybrid_rerank_enabled,
            "hybrid_rerank_weights": {"ce": w_ce, "dense": w_dense, "rrf": w_rrf},
            "rerank_normalization": "weighted_ce_dense_anchored_rrf" if (any_ce_active and hybrid_rerank_enabled) else "passthrough_lexical",
            "reranker_backend": last_rr_meta.get("reranker_backend", reranker.backend_name),
            "reranker_model": last_rr_meta.get("reranker_model", getattr(reranker, "model_name", reranker.backend_name)),
            "reranker_is_fallback": bool(last_rr_meta.get("reranker_is_fallback", getattr(reranker, "is_fallback", False))),
            "reranker_fallback_reason": last_rr_meta.get("reranker_fallback_reason", getattr(reranker, "fallback_reason", None)),
            "reranker_latency_ms": round(rr_ms_total, 2),
            "total_retrieval_latency_ms": total_retrieval_latency_ms,
        },
    )
