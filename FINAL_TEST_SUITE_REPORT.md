# SupportIQ — Final Test Suite Verification Report

**Date:** 2026-12-25  
**Status:** **PASS — 120 / 120 Passed**

---

## 1. Command Executed

```powershell
Set-Location supportiq\backend; .\.venv\Scripts\python.exe -m pytest tests -v -q
```

Environment: existing virtual environment (`supportiq/backend/.venv`, Python `3.13.3`, `pytest-9.2.0`), isolated automatically by `backend/tests/conftest.py` (`LLM_MODE=demo`, `GEMINI_API_KEY=""`, `HF_HUB_OFFLINE=1`, temporary SQLite and ChromaDB paths). Zero external API calls or server processes were used.

---

## 2. Summary Results

| Metric | Value |
|---|---:|
| **Collected** | `120` |
| **Passed** | **`120`** |
| **Failed** | **`0`** |
| **Skipped** | **`0`** |
| **Warnings** | `1` *(third-party `pythonjsonlogger.jsonlogger` deprecation warning)* |
| **Pytest Runtime** | **`19.27s`** *(total command wall time `24s`)* |
| **Exit Code** | `0` |

---

## 3. Per-File Breakdown

| Test File | Passed | Notes |
|---|---:|---|
| `tests/test_api_and_security.py` | 8 | Auth, RBAC, tenant isolation, security, API contracts |
| `tests/test_chromadb_store.py` | 8 | Persistent ChromaDB, safe upsert/replace, rollback |
| `tests/test_cross_encoder.py` | 8 | CrossEncoder singleton, scoring, fallback, filtering |
| `tests/test_embeddings.py` | 8 | SentenceTransformers embeddings, dims, normalization |
| `tests/test_gemini_provider.py` | 13 | Mocked Gemini SDK, retries, errors, secret masking |
| `tests/test_hybrid_reranking_phase_d.py` | 3 | Phase D blended reranking & decomposition |
| `tests/test_rag_grounding_regressions.py` | 8 | Grounding, stemming, E08/E17/E18/E20 regressions |
| `tests/test_rag_pipeline.py` | 8 | Ingestion, chunking, vector/BM25, intent, injection |
| **`tests/test_security_x14.py`** | **`19`** | **X14/E23/E24, attack variants, 9 benign controls, 37 non-adv dataset cases (0 FPs), orchestrator `answer_status="blocked"`** |
| `tests/test_stage3a_compound_diversity.py` | 9 | Compound-query Approach A diversity & isolation |
| `tests/test_stage3b_batch1_corrective.py` | 5 | C1–C4 consent, decline, ownership, Gemini partial/refusal |
| `tests/test_stage3b_batch1_safety.py` | 7 | Partial masking, tool-gated escalation, OOS gate |
| `tests/test_stage3b_batch2_classification.py` | 16 | Refusal phrases, `partially_answered`, C3, trace statuses, extended dataset & stopwords |
| **Total** | **120** | **0 failed, 0 skipped** |

---

## 4. Failures & Causes

**None.** All `120` tests passed cleanly on the first run.

---

## 5. X14 & Data Integrity Confirmations

- **X14 regression tests confirmed run:** `tests/test_security_x14.py` executed all **`19/19`** tests as part of the full `120`-test suite.
- **No external API calls:** `LLM_MODE=demo`, `GEMINI_API_KEY=""`, `HF_HUB_OFFLINE=1` enforced by `tests/conftest.py`; zero live Gemini calls made.
- **No servers started/restarted:** Both servers remain stopped.
- **No project data or configuration modified:** Verified read-only via `verify_integrity.py` after pytest completion (exact pre-existing state: SQLite `(1, 4, 8, 34, 5, 12, 10, 1)`, ChromaDB `supportiq_chunks` `34` vectors / `0` orphans, `dataset.json` `24` cases, safe `.env` keys unchanged).

**STOP — Final isolated test-suite verification complete.**
