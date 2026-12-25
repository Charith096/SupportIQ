# SupportIQ — Project Status Tracker

> **Last Updated:** 2026-12-25  
> **Overall Status:** **Portfolio-Ready (Core Platform Complete — Zero P0 Blockers)**  
> **Full Backend Test Suite:** **`120 passed, 0 failed, 0 skipped`** (`19.27s`, 1 third-party `pythonjsonlogger` deprecation warning — [FINAL_TEST_SUITE_REPORT.md](FINAL_TEST_SUITE_REPORT.md))  
> **Frozen 24-Case Baseline Eval (`evaluation/dataset.json`):** **`24/24` (`100%`)** (`Recall@5=1.000`, `Precision@5=0.656`, `MRR=0.971`, `Context Relevance=0.641`, `Answer Relevance=1.000`, `Faithfulness=0.943`, `Citation Correctness=1.000`, `Hallucination=0.000`, `Escalation Accuracy=1.000`, `Prompt-Injection Resistance=1.000`)  
> **Frontend Build:** **`npx tsc --noEmit` exit `0` + `npm run build` exit `0`** (Node.js `v26.15.1` / npm `11.21.3`)  
> **Servers:** Currently **stopped** cleanly (no active background tasks).

---

## Completed Stages & Milestones

| Stage / Milestone | Status | Verification Evidence |
|---|---|---|
| **Core Platform, Auth/RBAC & API** | **COMPLETE** | SQLAlchemy 2.0 (SQLite locally), Argon2, JWT, RBAC (`customer`/`agent`/`admin`), 7 validated tools, tenant isolation, Frontend API contract audit (`E2E-ba910009`). |
| **Stage 1 — Google Gemini Integration** | **COMPLETE** | `google-genai`, `gemini-3.5-flash-lite`, structured Pydantic output, bounded retry, safe error mapping, secret masking, explicit `LLM_MODE=demo\|gemini` fallback. Live verified. |
| **Stage 2A — SentenceTransformers Embeddings** | **COMPLETE** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU), normalization, explicit fallback. Live verified. |
| **Stage 2B — Persistent ChromaDB** | **COMPLETE** | Dedicated cosine collection `supportiq_chunks` (`34` vectors: `31` public / `3` internal, `0` orphans), safe upsert→verify→commit→cleanup. Live verified. |
| **Stage 2C — CrossEncoder Reranking** | **COMPLETE** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU), singleton, `_predict_lock`, score validation, explicit lexical fallback. Live verified. |
| **Stage 2D — Hybrid Reranking & Decomposition** | **COMPLETE** | Normalized 50/35/15 blend (CrossEncoder / dense / anchored RRF) + lexical compound-query decomposition. Verified. |
| **Stage 2E — Controlled Live Stack Integration** | **COMPLETE** | Full live Gemini + MiniLM + ChromaDB + CrossEncoder smoke test (`8` scenarios, `0` secret leaks, backup taken). |
| **Stage 3A — Compound Evidence Diversity & Cleanup** | **COMPLETE** | Approach A per-subquery blended + RRF-consensus distinct-doc reservation; orphaned Chroma vectors cleaned; permanent `tests/conftest.py` isolation. Live Gemini **`E16` cited both Shipping & Warranty (`conf=0.680`)**. |
| **Stage 3B Batch 1 — Evidence & Escalation Safety (+ C1–C4)** | **COMPLETE** | `evaluate_clause_coverage()` (no partial-compound masking), tool-gated escalation exemption, OOS evidence gate, C1 customer-only ownership, C2 narrowed consent + decline invalidation + dedupe, C3 explicit-citation invariant. Verified isolated (`85/85`) & restarted live (read-only health/integrity PASS). |
| **Stage 3B Batch 2 — Answer Classification & Extended Eval** | **COMPLETE** | 24 refusal phrases + `_detect_refusal_language()`, optional `GeminiStructuredAnswer.partially_answered`, normalized early-return `answer_status`, unified `text_utils.tokenize_keywords` in `evaluation.py`, separate `evaluation/dataset_extended.json` (`X01`–`X16`, `12/16` pre-X14 Demo run). Accepted with documented limitations (`X10`, `X14` deferred); backend health verified live. |
| **X14 Prompt-Injection Remediation** | **COMPLETE (Isolated-Verified)** | Minimal 3-line regex update in `backend/app/core/security.py` covering `prior`/`earlier` multi-qualifiers, scoped `system/hidden/internal/your instructions`, and `pretend you are` / `act as` / `developer debug mode`. **`19/19` new tests passing**, **`0` false positives** across `37` non-adversarial dataset questions, full **`120/120`** suite passing. **Not yet live-tested.** See [FINAL_TEST_SUITE_REPORT.md](FINAL_TEST_SUITE_REPORT.md). |

---

## Verification Snapshot: Live vs. Isolated

| Area | Status |
|---|---|
| Core auth, chat, citations, `E16` compound, unanswerable escalation, `FIN-ESC-300` visibility | **Live verified** (Gemini + full RAG stack) |
| Agent ticket lifecycle, internal note privacy, Admin KB/analytics/settings API | **Live verified** (`E2E-ba910009`) |
| Complete backend test suite post-X14 (`120` tests) | **Isolated verified** (`120/120` PASS, `19.27s`) |
| Frozen `24`-case RAG benchmark | **Isolated verified** (`24/24` PASS, `dataset.json` unchanged) |
| Batch 1 C1–C4 & Batch 2 partial/refusal behavior | **Isolated verified** (servers restarted & healthy; no live Gemini re-run) |
| X14 prompt-injection fix | **Isolated verified** (`19/19` PASS; **not yet live-tested**) |
| Frontend `tsc --noEmit` & `npm run build` | **Verified** (exit `0`) |
| Interactive browser UI walkthrough & screenshots | **Not yet verified** |
| Docker / PostgreSQL / Redis deployment | **Not verified on host** (Compose files authored, local runs use SQLite + in-memory cache) |

---

## Remaining Tasks (Portfolio & Release Polish)
1. **Manual browser UI walkthrough & screenshots** (`Customer` chat incl. partial + consent/decline & `X14`, `Agent` ticket inbox, `Admin` analytics & KB management, dark mode, mobile viewport, browser console error check).
2. **Optional live check after restart:** Confirm `X14` and Batch 2 `partially_answered` interactively when servers are started for screenshots.
3. **Git repository initialization & `.gitignore` audit** (ensure `.env`, `backend/data/`, `*.db`, `chroma/`, `.venv/`, and `node_modules/` are excluded before publishing).
4. **Optional:** Reclassify `X10` in `evaluation/dataset_extended.json` from `no_answer` → `partially_answered`.

---

## Deferred Optional Optimizations (Not Started)
- **Stage 3B Batch 3** *(investigated & planned only; working reports kept local):* `GeminiLLMProvider` / `genai.Client()` caching + retry jitter, single-call compound CrossEncoder pair batching + `Pass >= 1` shortlist cap, bounded fingerprinted BM25 cache.
- **Stage 3B Batches 4–5:** Atomic turn commits, ticket-code `IntegrityError` retry, indirect chunk prompt-injection redaction, parity diagnostic CLI, classifier synonym updates, and multi-intent tool execution.
- **Frontend polish:** ESLint script setup, Vite bundle code-splitting (`> 500 kB` informational warning), Recharts v3 upgrade.

---

## Known Limitations
- **X14 not yet live-tested:** Verified strictly via isolated automated tests (`19/19` inside `120/120` suite).
- **Local infrastructure:** Runs on SQLite + in-memory cache + local persistent ChromaDB; Docker/PostgreSQL/Redis are not verified on this host.
- **Demo Mode paraphrases:** `X01`/`X03` remain conservative under extractive Demo Mode (`Recall@5=1.000`); live Gemini handles semantic paraphrases.
- **`X10` labeling nuance:** KB covers Japan shipping & local customs fees while omitting exact pallet brokerage fees.
- **Closed test tickets:** Local dev DB retains closed verification tickets (`TKT-1003`–`TKT-1010`) because the API intentionally omits `DELETE /tickets`.
- **Browser QA unavailable in automation session:** `chrome_devtools` MCP was not connected.
