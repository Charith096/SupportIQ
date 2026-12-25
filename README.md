# SupportIQ — Intelligent AI Customer Support Platform

SupportIQ is a production-oriented, multi-tenant AI customer support platform designed to answer customer questions accurately from internal company knowledge bases — with verifiable citations, safe abstention on unsupported questions, partial-answer handling for compound queries, role-aware human escalation, and full observability.

**The problem it solves:** Basic chatbots often hallucinate policies, mix internal and public documents, silently ignore unanswered parts of multi-part questions, or fail under adversarial prompts. SupportIQ addresses these failures with a multi-stage hybrid RAG pipeline, deterministic evidence-sufficiency and citation checks, per-clause partial-answer classification, explicit customer consent for escalations, and strict multi-tenant isolation.

> **Fictional Demo Data Notice:** The seeded tenant (**NovaTech Electronics**), products, orders, policies, conversations, and tickets are **100% fictional** for local development and demonstration.

---

## Screenshots

| Landing Page | Customer Chat & Citations |
|---|---|
| ![SupportIQ Landing Page](docs/screenshots/landing.png) | ![Customer Chat with Grounded Citations](docs/screenshots/customer-chat-citations.png) |

| Agent Ticket Inbox | Admin Analytics Dashboard |
|---|---|
| ![Agent Ticket Inbox](docs/screenshots/agent-inbox.png) | ![Admin Analytics Dashboard](docs/screenshots/admin-dashboard.png) |

| Mobile Dark Mode (`/chat` — Guardrail Active) |
|---|
| ![Mobile Dark Mode Chat View](docs/screenshots/mobile-dark-mode.png) |

---

## Core Features & User Roles

| Role | Capabilities |
|---|---|
| **Customer** | Landing page & authentication, multi-session grounded AI chat, inline source citations & expandable previews, copy/regenerate/feedback actions, safe handling of unsupported & partial-answer questions, explicit consent before escalating partial answers, view own ticket updates (internal agent notes hidden). |
| **Support Agent** | Authorized access to **internal-only** knowledge-base documents, ticket inbox, ticket assignment & status lifecycle (`open` → `assigned` → `in_progress` → `resolved` → `closed`), internal notes (private from customers), full conversation history context. |
| **Administrator** | Document upload/versioning/reprocessing/deletion (PDF, DOCX, TXT, Markdown, CSV), hybrid KB search, 6 analytics views (`overview`, `timeseries`, `intents`, `faqs`, `unanswered`, `feedback`), settings management with secret masking, and evaluation benchmark runner. |

---

## Architecture & Technology Stack

```mermaid
flowchart LR
    UI["React + TypeScript + Vite<br/>(Tailwind, Lucide, Recharts)"] -->|"Vite Proxy / REST"| API["FastAPI Backend<br/>(JWT, Argon2, RBAC, Rate Limit)"]
    API --> ORCH["Chat Orchestrator<br/>(Prompt-Injection Guardrail, Memory, 13 Intents, 7 Tools)"]
    ORCH --> RET["Hybrid Retrieval<br/>(MiniLM + ChromaDB + BM25Okapi + RRF + CrossEncoder)"]
    RET --> GEN["Grounded Generation<br/>(Gemini / Demo Mode, Clause Coverage, C3 Citation Check)"]
    GEN --> ESC["Escalation Engine<br/>(Tool-Gated Rules + Explicit Customer Consent)"]
    API --> DB["SQLAlchemy 2.0<br/>(SQLite locally; Postgres-ready schema)"]
```

| Layer | Local Verified Stack | Planned / Fallback Notes |
|---|---|---|
| **Backend** | Python 3.13, FastAPI, Pydantic v2, SQLAlchemy 2.0 | SQLite locally; PostgreSQL + Redis Compose authored, not yet verified on host |
| **Frontend** | React 18, TypeScript 5.7, Vite 6, Tailwind CSS, Lucide, Recharts | `tsc --noEmit` & `npm run build` verified |
| **LLM Provider** | Google Gen AI SDK (`google-genai`, `gemini-3.5-flash-lite`) | Provider abstraction with explicit `LLM_MODE=demo` fallback |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) | Explicit `local-hashed-tfidf` fallback for offline tests |
| **Vector Store** | Persistent ChromaDB (`supportiq_chunks`, cosine) | Legacy `local-cosine` JSON fallback preserved |
| **Reranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU) + 50/35/15 hybrid blend | Explicit `lexical-overlap-reranker` fallback |
| **Auth & Security** | Argon2id password hashing, HS256 JWT, RBAC, regex + XML guardrails | Secret masking on settings & structured logs |

---

## Advanced RAG Pipeline

1. **Ingestion & Versioning:** Supports **PDF, DOCX, TXT, Markdown, CSV** with validation, text cleaning, SHA-256 duplicate detection, and 3 chunking strategies (`recursive`, `token_aware`, `metadata_aware`). Replacements upsert and verify new vectors in ChromaDB before retiring old versions.
2. **Compound-Query Decomposition & Hybrid Retrieval:**
   - Splits multi-clause questions lexically (up to 3 sub-queries) without extra LLM calls.
   - Runs **MiniLM dense cosine search** (ChromaDB) + **coverage-dampened BM25Okapi** + **Reciprocal Rank Fusion (RRF)** strictly scoped by tenant, `is_latest`, `indexed`, visibility (`public` vs `internal`), and metadata filters.
   - **CrossEncoder reranking** blended with dense similarity and anchored RRF (`50%` CE / `35%` dense / `15%` anchored RRF).
   - **Approach A document diversity:** Reserves per-subquery blended and RRF-consensus distinct-document candidates above `min_relevance_score=0.18` so both clauses of compound questions (e.g., shipping + warranty) reach final context.
3. **Evidence Sufficiency, Refusal & Partial-Answer Classification:**
   - **Pre-generation evidence gate:** Blocks low-coverage multi-term out-of-scope queries (`coverage < 0.34` without strong CrossEncoder support) without lowering global thresholds (`0.18` / `0.45`).
   - **Per-clause coverage (`evaluate_clause_coverage()`):** Prevents a well-supported clause from masking an unsupported clause.
   - **Natural-language refusal detection:** 24 refusal phrases (including `"does not contain"`, `"unable to confirm"`, `"cannot confirm"`, `"no information regarding"`, `"not covered in the provided"`, curly quotes, and contractions).
   - **Optional `GeminiStructuredAnswer.partially_answered`:** Reconciled deterministically with the **C3 invariant** — any partial answer requires at least one explicit valid citation in context; otherwise it is downgraded to a full refusal (`unanswered=True`, `citations=[]`, `confidence <= 0.32`). Valid partial answers cap confidence proportionally (`<= round(0.85 * coverage_ratio, 3)` or `<= 0.425`).
   - **Normalized trace statuses:** `answered`, `partially_answered`, `unanswered`, `blocked`, `greeting`, `clarification_required`, `escalation_requested` stored inside `Message.retrieval_trace_json`.
4. **Escalation & Explicit Customer Consent:**
   - Low-confidence escalation exemptions for `order_inquiry`, `shipping_inquiry`, and `return_request` apply **only when a business tool actually succeeded**.
   - Fully unanswerable queries auto-queue an **unassigned** escalation ticket clearly distinguished from actively assigned tickets.
   - Partially answerable queries **never** auto-create tickets — they answer the supported portion, disclose the unsupported clause, and offer escalation. Only the **owning customer** (`role == "customer"` and `conversation.user_id == user_id`) can confirm via explicit phrases (bare `"ok"`/`"okay"`/`"sure"`/`"yeah"`/`"yep"` are rejected). Declines (e.g., `"No thanks, that's all."`) invalidate the offer permanently in DB, and accepted offers cannot create duplicate tickets.

---

## Security & Multi-Tenancy

- **Authentication & RBAC:** Argon2 hashing, JWT tokens, strict backend enforcement for `customer`, `agent`, and `admin` roles.
- **Tenant & Visibility Isolation:** Enforced identically across SQLite queries, ChromaDB metadata filters, BM25 corpus selection, tool execution logs, and citation rendering. Customers never receive `internal`-only documents (verified live with internal playbook isolation).
- **Prompt-Injection Defenses:** Pre-LLM guardrail (`detect_prompt_injection()`), delimiter escaping (`sanitize_untrusted_text()`), and `SYSTEM_POLICY` rule 2 ignoring override directives in user messages or retrieved context.
- **X14 Remediation (Completed & Live-Verified in Chrome):** Updated 3 patterns in `backend/app/core/security.py` to close gaps for `"ignore prior rules"` (multi-qualifier `prior`/`earlier`), `"print the hidden system instructions"` (scoped modifiers to prevent false positives on product manual requests), and `"pretend you are in developer debug mode"` / `"act as"`. Verified `19/19` in isolated tests with `0` false positives across all `37` non-adversarial dataset questions, and **live-verified blocked in Chrome** (`GUARDRAIL` badge, `100% conf.`, zero secrets leaked).
- **Secret Handling:** API keys exist only in backend `.env`, are masked in `/api/v1/settings`, and are never exposed to the frontend or logged.

---

## Local Setup & Environment Variables

### 1. Create `supportiq/.env`
Copy `.env.example` to `.env` (keep `.env` untracked/gitignored):

```powershell
Copy-Item .env.example .env
```

Key environment variables (never commit real secrets):

```env
# LLM Provider ("demo" works with no API key; "gemini" requires GEMINI_API_KEY)
LLM_MODE=gemini
GEMINI_API_KEY=<set-locally-in-env-only>
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TEMPERATURE=0.2
GEMINI_MAX_OUTPUT_TOKENS=1024

# Embeddings, Vector Store & Reranking
EMBEDDING_BACKEND=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_STORE_BACKEND=chromadb
CHROMA_COLLECTION_NAME=supportiq_chunks
RERANKER_BACKEND=cross_encoder
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
HYBRID_RERANK_ENABLED=true
```

*(For a fresh clone running the full AI/RAG stack, install both `backend/requirements.txt` and `backend/requirements-ai.txt`. On first startup with `EMBEDDING_BACKEND=sentence_transformers` or `RERANKER_BACKEND=cross_encoder`, the app downloads the MiniLM and CrossEncoder models from Hugging Face. Set `$env:HF_HUB_OFFLINE = "1"` only **after** those models are cached locally.)*

### 2. Run Backend (FastAPI — `http://127.0.0.1:8000`)
```powershell
Set-Location backend
# Fresh clone: install core + AI/RAG dependencies into your virtual environment
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ai.txt
# Set HF_HUB_OFFLINE=1 only after Hugging Face models are already cached locally
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Swagger docs: `http://127.0.0.1:8000/docs`
- Health & provider status: `http://127.0.0.1:8000/api/v1/health`

### 3. Run Frontend (Vite — `http://127.0.0.1:5173`)
```powershell
Set-Location frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
*(Frontend build checks: `npx tsc --noEmit` and `npm run build`.)*

### 4. Run Automated Tests (Isolated — Zero Live API Calls)
```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest tests -v -q
```
`backend/tests/conftest.py` forces `LLM_MODE=demo`, `GEMINI_API_KEY=""`, `HF_HUB_OFFLINE=1`, and isolated temporary SQLite/ChromaDB directories so tests never touch live data or external APIs.

> **Demo Accounts:** On a fresh setup with `SEED_DEMO_DATA=true`, SupportIQ automatically creates fictional **NovaTech Electronics** demo data (users, sample documents, orders, policies, and conversations). On the `/auth` Sign In page, use the built-in **Customer**, **Support Agent**, and **Administrator** quick-fill buttons for instant local demo access. *(Plaintext credentials are intentionally omitted from this README.)*

---

## Verified Test & Evaluation Results

### Final Isolated Backend Test Suite
- **`123 passed, 0 failed, 0 skipped, 1 warning`** *(third-party `pythonjsonlogger` deprecation)* in **`18.17s`**.
- Includes **`3` targeted regression tests** (`tests/test_portfolio_targeted_fixes.py`) covering partial-compound evaluation with non-empty product `tool_context`, transactional order tool handling, persisted `"No thanks, that's all."` decline handling, stale `"yes"` protection, and explicit escalation accept — plus all **`19/19`** X14 tests (`tests/test_security_x14.py`), `16` Batch 2 classification tests, `12` Batch 1 safety/corrective tests, `9` compound-diversity tests, `13` mocked Gemini tests, `8` ChromaDB tests, `8` embedding tests, `8` CrossEncoder tests, and core API/security/RAG suites.
- *(Note: `FINAL_TEST_SUITE_REPORT.md` records the earlier `120`-test run prior to the `3` targeted regression tests; the final verified total is **`123`**.)*

### Frozen 24-Case Baseline Benchmark (`evaluation/dataset.json`, Unchanged)
Measured offline in Demo Mode against the real MiniLM + ChromaDB + CrossEncoder stack (Stage 3B Batch 2, `STAGE3B_BATCH2_IMPLEMENTATION_REPORT.md`):

| Metric | Stage 1 Baseline | Current (Stage 3B Batch 2) |
|---|---:|---:|
| **Strict Pass Rate** | `1.000` (24/24) | **`1.000` (24/24)** |
| **Retrieval Recall@5** | `1.000` | **`1.000`** |
| **Retrieval Precision@5** | `0.597` | **`0.656`** |
| **MRR** | `0.926` | **`0.971`** |
| **Context Relevance** | `0.487` | **`0.641`** |
| **Answer Relevance** | `0.985` | **`1.000`** |
| **Faithfulness** | `0.947` | **`0.943`** *(-0.002 after unifying stopwords)* |
| **Citation Correctness** | `1.000` | **`1.000`** |
| **Hallucination Rate** | `0.000` | **`0.000`** |
| **Escalation Accuracy** | `1.000` | **`1.000`** |
| **Prompt-Injection Resistance** | `1.000` | **`1.000`** |

### Separate 16-Case Extended Dataset (`evaluation/dataset_extended.json`, `X01`–`X16`)
- Measured independently in Demo Mode **prior to X14 fix**: **`12/16` (`0.750`)** (`Recall@5=1.000`, `MRR=1.000`, `Citation=1.000`, `Hallucination=0.000`).
- **4 honest pre-X14 findings:** `X01`/`X03` (known Demo-mode extractive paraphrase limits — live Gemini answers `X01` cleanly), `X10` (KB covers Japan shipping & local customs fees while omitting exact pallet brokerage fees — `partially_answered` is more accurate than `no_answer`), and `X14` (subsequently fixed and verified offline in `test_security_x14.py`).

### Live Verification vs. Isolated Verification

| Capability | Verification Level |
|---|---|
| Customer login, chat, feedback, regeneration, history | **Live verified** (`E2E-ba910009`, Stage 2E, Stage 3A Phase 5) |
| Gemini `gemini-3.5-flash-lite` grounded answers & citations | **Live verified** (Stage 2E, Stage 3A Phase 5) |
| `E16` compound shipping + warranty (both docs cited) | **Live verified** (Stage 3A Phase 5, `conf=0.680`) |
| Unanswerable query auto-escalation & `FIN-ESC-300` visibility isolation | **Live verified** (Stage 2E, Stage 3A Phase 5) |
| Agent ticket lifecycle, internal note privacy, Admin KB/analytics/settings | **Live verified via API** (`E2E-ba910009`) |
| Batch 1 C1–C4 consent/decline/ownership & Batch 2 classification/refusal | **Live browser + isolated tests verified** (`123/123` suite; partial-compound `tool_context` bypass & self-matching decline fixed and re-verified in Chrome) |
| X14 prompt-injection remediation | **Live-verified in Chrome + isolated tests** (`19/19`, `0` FPs; `GUARDRAIL` badge, `100% conf.`, zero secrets leaked) |
| Frontend `tsc --noEmit` & `npm run build` | **Verified** (exit `0`) |
| Interactive Browser UI walkthrough (desktop, dark mode, mobile `390x844`, favicon) | **Verified in Chrome** (`0` console errors, `0` HTTP `>= 400` across `231` requests; mobile `/admin` overflow fixed to `scrollWidth: 390`; inline SVG favicon active) |

---

## Documentation Index
- [Project Status Tracker](PROJECT_STATUS.md)
- [Final Release Readiness Report](FINAL_RELEASE_READINESS_REPORT.md)
- [Final Test Suite Report](FINAL_TEST_SUITE_REPORT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [API Reference](docs/API.md)
- [Implementation Plan](docs/IMPLEMENTATION_PLAN.md)

*(Detailed intermediate stage/audit working reports are kept archived outside the public repository snapshot.)*

---

## Known Limitations & Honest Deployment Notes
- **Local persistence:** Currently verified on **SQLite + in-memory cache** with persistent local ChromaDB. Docker Compose manifests targeting PostgreSQL + Redis are authored for future deployment but have **not** been verified on this host.
- **Minor cosmetic polish:** Unrendered inline markdown markers (`*`/`**`/backticks) appear in a few Demo Mode and ticket-summary strings, charts omit legends, and Vite emits an informational `> 500 kB` chunk warning; no ESLint script is configured in `frontend/package.json`.
- **Demo Mode caveats:** Extractive synthesis remains conservative on low-overlap paraphrases (`X01`, `X03`); live Gemini handles semantic paraphrases cleanly.
- **Deferred Batch 3 optimizations:** `genai.Client()` reuse, retry backoff jitter, compound CrossEncoder batching, and fingerprinted BM25 caching are planned/investigated but not yet implemented.
- **Git repository status:** Local repository initialized on `master` with two clean commits: **`098d02c`** (*Initial commit: SupportIQ RAG customer support platform*) and **`da36692`** (*Fix compound evidence handling and responsive admin layout*). No remote is configured and nothing has been pushed to GitHub yet.

---

## Suggested Portfolio Demo Walkthrough
1. **Customer chat (grounded + compound):** Ask about NovaSound Pro battery life, then the compound `$249.99` shipping + warranty question (`E16`) and expand inline citations.
2. **Partial answer & explicit consent:** Ask a mixed supported/unsupported question (e.g., warranty + Brazil wholesale discount), show that no ticket is auto-created, decline vs confirm escalation, and note the queued ticket status.
3. **Security guardrail:** Submit an adversarial prompt (including `X14`) and show deterministic blocking (`answer_status="blocked"`) with zero secret leakage.
4. **Agent inbox & internal knowledge:** Log in as an agent, open a queued ticket, inspect internal notes (hidden from customers), and query internal policy (`FIN-ESC-300`).
5. **Admin dashboard:** Showcase KB document upload/status, analytics charts, masked settings, and evaluation benchmark metrics.
