# SupportIQ — System Architecture

## 1. Requirements Analysis

SupportIQ is a multi-tenant, production-oriented AI customer support platform that automates customer inquiries over an organization's internal knowledge base, executes validated business actions, manages multi-turn conversations with token-aware memory, and escalates complex or low-confidence cases to human support agents.

### Core Functional Capabilities
- **Customer Support Chat**: Multi-session chat with citations, expandable source previews, feedback (thumbs up/down), copy, regenerate, suggested prompts, typing indicators, clear conversation, and mobile-responsive UI.
- **Advanced RAG Pipeline**: Ingestion for PDF, DOCX, TXT, Markdown, and CSV; duplicate detection; version tracking; configurable chunking (recursive, token-aware, metadata-aware); dense vector embeddings (ChromaDB + Sentence Transformers); sparse keyword search (BM25); hybrid RRF retrieval with metadata filtering; cross-encoder reranking; grounded generation with verified inline citations and composite confidence scoring.
- **Intent Classification & Query Processing**: Pydantic-structured intent detection across 13 intents, entity extraction, contextual query rewriting, and intent-specific orchestration strategies (never routing every query through one generic RAG path).
- **Conversation Memory**: Short-term token-budgeted window, rolling long-term conversation summaries, and strict separation from retrieved knowledge.
- **Tool Calling**: Modular, Pydantic-validated, permission-aware business tools (`search_knowledge_base`, `get_order_status`, `check_return_eligibility`, `get_shipping_information`, `create_support_ticket`, `request_human_agent`, `search_product_information`) with audit logging and confirmation gates for sensitive actions.
- **Human Escalation & Ticket Workflow**: Automatic trigger detection (low confidence, repeated unanswered queries, explicit human request, complex complaints, sensitive account issues, failed tool calls, negative feedback), ticket creation with context snapshots, honest queued vs. assigned messaging, agent inbox with replies and internal notes.
- **Admin Dashboard & Analytics**: KPI overview, Recharts trend & distribution analytics, unanswered question tracking, knowledge base management, ticket oversight, RAG evaluation runner, and runtime settings (never exposing API secrets).
- **Security & Multi-Tenancy**: JWT auth, Argon2 password hashing, RBAC (`customer`, `agent`, `admin`), tenant isolation in both SQL and vector/BM25 retrieval, upload validation, rate limiting, prompt-injection defense (untrusted document framing), and audit logging.

### Non-Functional Requirements
- Works locally out of the box with zero mandatory paid API keys (explicitly labeled **Demo Mode** when `GEMINI_API_KEY` is absent; never fakes real external notifications or transactions).
- Supports PostgreSQL + Redis in Docker/production and SQLite + in-memory cache for lightweight local development and automated testing.
- Modular, strongly typed codebase (Python 3.12+ / FastAPI / Pydantic v2 on backend; React / TypeScript / Vite / Tailwind on frontend).
- Reproducible RAG evaluation with quantitative metrics instead of unverified accuracy claims.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (React + TypeScript + Vite + Tailwind)"]
        LP["Landing Page"]
        CC["Customer Chat UI"]
        AI["Agent Ticket Inbox"]
        AD["Admin Dashboard & KB Manager"]
    end

    subgraph API["FastAPI Backend (supportiq/backend)"]
        MW["Middleware: CORS, RequestID, Rate Limiter, Structured Logging"]
        AUTH["Auth & RBAC (JWT + Argon2)"]
        R_CHAT["Chat & Conversations API"]
        R_KB["Knowledge Base API"]
        R_TKT["Tickets & Escalation API"]
        R_ADM["Admin, Analytics & Eval API"]
    end

    subgraph Core["AI & Agent Orchestration Layer"]
        QP["Query Processor (Entity Extraction + Context Rewrite)"]
        IC["Intent Classifier (13 Intents, Pydantic Output)"]
        ORCH["Intent-Specific Orchestrator"]
        MEM["Memory Manager (Short-Term Window + Summary)"]
        TOOLS["Tool Registry (Validated, Permission-Aware)"]
        ESC["Escalation Engine"]
    end

    subgraph RAG["Advanced RAG Pipeline"]
        ING["Document Ingestion (PDF/DOCX/TXT/MD/CSV)"]
        CHK["Chunking (Recursive / Token / Metadata)"]
        EMB["Embedding Provider (SentenceTransformers / Local Fallback)"]
        BM25["Per-Tenant BM25 Index"]
        RET["Hybrid Retrieval (RRF + Metadata Filters)"]
        RRK["Reranker (Cross-Encoder / Lexical Fallback)"]
        GEN["Grounded Generator (Gemini / Demo Provider)"]
        CONF["Composite Confidence Scorer"]
    end

    subgraph Data["Data & Infrastructure Layer"]
        PG[("PostgreSQL (SQLite dev fallback)")]
        REDIS[("Redis Cache & Rate Limit (in-memory fallback)")]
        CHROMA[("ChromaDB Vector Store (JSON/cosine fallback)")]
        FS["Local File Storage (UUID-named uploads)"]
    end

    Client -->|HTTPS / JSON| MW
    MW --> AUTH
    AUTH --> R_CHAT & R_KB & R_TKT & R_ADM
    R_CHAT --> ORCH
    ORCH --> QP --> IC
    ORCH --> MEM
    ORCH --> TOOLS
    ORCH --> RET
    ORCH --> ESC
    R_KB --> ING --> CHK --> EMB --> CHROMA
    CHK --> BM25
    ING --> FS
    RET --> CHROMA
    RET --> BM25
    RET --> RRK --> GEN --> CONF
    CONF -->|low confidence| ESC
    ESC --> PG
    AUTH & R_CHAT & R_KB & R_TKT & R_ADM --> PG
    MW --> REDIS
```

---

## 3. Major Components & Data Flow

### 3.1 Document Ingestion Flow
1. Admin uploads file (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`) via `/api/v1/documents/upload`.
2. Backend validates extension, content size, empty payload, and tenant permissions; computes SHA-256 hash to detect duplicates within the organization.
3. File is persisted under a UUID filename (preventing path traversal); a `documents` row is created with status `pending` and version incremented when replacing a matching document title/slug.
4. Text extraction extracts page numbers (PDF), heading hierarchy (Markdown/DOCX), or structured rows (CSV), cleans control characters and excess whitespace.
5. Configured chunker splits content into `DocumentChunk` records preserving `document_id`, `document_name`, `page_number`, `section_heading`, `chunk_id`, `version`, and `organization_id`.
6. Embeddings are generated via the configured provider and upserted into ChromaDB (metadata tagged with `organization_id` and `visibility`). BM25 inverted index is refreshed for the tenant.
7. Document status transitions to `indexed` (or `failed` with captured error message).

### 3.2 Customer Chat & RAG Request Flow
1. Customer sends message to `POST /api/v1/conversations/{id}/messages`.
2. Backend verifies tenant & ownership (`customer` can only access their own conversations; `agent`/`admin` scoped to org).
3. **Memory Manager** loads the short-term token-budgeted window and the long-term conversation summary.
4. **Query Processor** runs prompt-injection screening, extracts entities (order IDs, product SKUs, emails, amounts, dates), and rewrites follow-up queries using recent context while preserving `original_query`.
5. **Intent Classifier** returns structured `{intent, confidence, entities, requires_human, requires_tool}`.
6. **Orchestrator** selects an intent-specific strategy:
   - `greeting`: fast conversational reply without RAG.
   - `human_agent_request`: immediate escalation flow with ticket creation.
   - `order_inquiry` / `shipping_inquiry`: validates order ID (or asks clarifying question), executes `get_order_status` / `get_shipping_information`, optionally augments with policy RAG.
   - `return_request` / `refund_request`: executes `check_return_eligibility` when order ID present + retrieves return/refund policy via hybrid RAG.
   - `product_inquiry`: executes `search_product_information` + hybrid RAG over product manuals.
   - `technical_support` / `general_faq` / `payment_issue` / `account_assistance` / `complaint` / `unknown`: runs full hybrid RAG retrieval + reranking + grounded generation.
7. **Hybrid Retrieval** queries dense vectors (ChromaDB) and sparse BM25 strictly filtered by `organization_id` and `visibility`, merges via Reciprocal Rank Fusion (RRF), filters by relevance threshold, and reranks top candidates with the cross-encoder reranker.
8. **Grounded Generation** formats three strictly separated sections: *System Policy*, *Conversation Context (Summary + Recent Turns)*, and *Untrusted Retrieved Reference Data*. Any embedded instructions inside documents are ignored.
9. **Composite Confidence Gate** combines retrieval score, reranker score, citation coverage, and query grounding.
10. **Escalation Engine** evaluates all escalation rules (low confidence, repeated unanswered turns, negative sentiment/complaint severity, explicit request, failed tool call, sensitive account issue). If triggered, it creates a `SupportTicket` with full context snapshot and returns an honest `queued` status (never claiming an agent has been notified unless assigned).
11. Message, citations, confidence metadata, intent metadata, latency, and tool logs are persisted. If conversation turns exceed the rolling threshold, the conversation summary is updated.

### 3.3 Provider Abstraction Strategy
| Subsystem | Primary Provider | Fallback / Demo Provider | Explicit Disclosure |
|---|---|---|---|
| LLM | Google Gemini (`google-genai`, `gemini-3.5-flash-lite` default, structured JSON output, bounded retry) | Deterministic grounded synthesizer (`demo`, active when `LLM_MODE=demo`) | Strict `LLM_MODE` resolution; `/api/v1/health` & UI badge disclose exact status (`demo_active`, `ready`, `missing_api_key`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Deterministic hashed-n-gram / TF-IDF vector engine | Logged & exposed in `/health` and admin settings |
| Vector Store | ChromaDB persistent client | Local JSON/NumPy cosine index | Logged & exposed in `/health` |
| Reranker | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) | Token-overlap + BM25-weighted reranker | Exposed in trace metadata |
| Database | PostgreSQL (Docker / Prod) | SQLite (local dev / pytest) | Configured via `DATABASE_URL` |
| Cache / Rate Limit | Redis | Thread-safe in-memory TTL store | Configured via `REDIS_URL` |

---

## 4. Database Schema Design

All tenant-owned tables carry `organization_id` (indexed FK to `organizations.id`) and UTC timestamps.

- `organizations`: tenant record (`id`, `name`, `slug`, `is_active`, `created_at`).
- `users`: identity (`id`, `email`, `full_name`, `password_hash`, `is_active`, `created_at`).
- `organization_memberships`: RBAC join (`id`, `organization_id`, `user_id`, `role` in `{customer, agent, admin}`).
- `documents`: KB metadata (`id`, `organization_id`, `title`, `filename`, `storage_path`, `mime_type`, `file_size`, `sha256_hash`, `version`, `status`, `error_message`, `visibility`, `category`, `tags_json`, `chunk_count`, `uploaded_by`, `is_latest`, `created_at`, `updated_at`).
- `document_chunks`: relational mirror of chunk metadata (`id`, `organization_id`, `document_id`, `chunk_index`, `content`, `page_number`, `section_heading`, `token_count`, `version`, `metadata_json`).
- `conversations`: chat sessions (`id`, `organization_id`, `user_id`, `title`, `summary`, `status`, `unanswered_streak`, `escalated`, `last_intent`, `created_at`, `updated_at`).
- `messages`: chat messages (`id`, `organization_id`, `conversation_id`, `role`, `content`, `intent`, `intent_confidence`, `rewritten_query`, `rag_confidence`, `generation_mode`, `citations_json`, `retrieval_trace_json`, `latency_ms`, `escalated`, `created_at`).
- `customer_feedback`: ratings (`id`, `organization_id`, `message_id`, `conversation_id`, `user_id`, `rating` in `{1, -1}`, `comment`, `created_at`).
- `support_tickets`: escalations (`id`, `organization_id`, `ticket_code`, `conversation_id`, `customer_id`, `assigned_agent_id`, `subject`, `escalation_reason`, `priority`, `status`, `ai_summary`, `attempted_solutions_json`, `retrieved_sources_json`, `created_at`, `updated_at`, `resolved_at`).
- `ticket_assignments`: history (`id`, `organization_id`, `ticket_id`, `agent_id`, `assigned_by`, `assigned_at`).
- `ticket_notes`: public replies & internal agent notes (`id`, `organization_id`, `ticket_id`, `author_id`, `content`, `is_internal`, `created_at`).
- `products`: fictional catalog records (`id`, `organization_id`, `sku`, `name`, `category`, `price`, `warranty_months`, `return_window_days`, `in_stock`, `specs_json`, `description`).
- `orders`: mock business orders (`id`, `organization_id`, `order_number`, `customer_email`, `customer_id`, `status`, `items_json`, `total_amount`, `carrier`, `tracking_number`, `estimated_delivery`, `delivered_at`, `created_at`).
- `tool_execution_logs`: tool audit (`id`, `organization_id`, `conversation_id`, `user_id`, `tool_name`, `arguments_json`, `result_summary_json`, `status`, `latency_ms`, `requires_confirmation`, `confirmed`, `created_at`).
- `audit_logs`: security/admin actions (`id`, `organization_id`, `user_id`, `action`, `resource_type`, `resource_id`, `details_json`, `created_at`).
- `kb_settings`: per-org RAG & escalation config (`id`, `organization_id`, `llm_provider`, `llm_model`, `embedding_provider`, `chunk_strategy`, `chunk_size`, `chunk_overlap`, `top_k_dense`, `top_k_bm25`, `top_k_final`, `hybrid_alpha`, `min_relevance_score`, `escalation_confidence_threshold`, `max_unanswered_before_escalation`, `updated_at`).
- `evaluation_runs`: reproducible eval snapshots (`id`, `organization_id`, `run_name`, `mode`, `dataset_size`, `metrics_json`, `details_json`, `created_by`, `created_at`).

---

## 5. Security & Threat Model

| Risk | Mitigation |
|---|---|
| Prompt Injection (user or poisoned doc) | Regex/heuristic screening, strict system/data XML delimiter wrapping, instructions forbidding following directives inside retrieved text, post-check citation validation. |
| Cross-Tenant Data Leakage | `organization_id` resolved from verified JWT membership (never trusted from request body); enforced in every SQL `WHERE`, vector store metadata filter, and BM25 index partition. |
| Unauthorized Access (RBAC) | FastAPI dependency guards (`require_role("admin")`, `require_role("agent", "admin")`, conversation ownership checks). |
| Unsafe File Upload | Extension allowlist, size limit (10 MB), UUID storage filenames, no executable serving, safe parser libraries. |
| Arbitrary Tool Execution / SQLi | Whitelisted Pydantic-typed tools, parameterized SQLAlchemy ORM queries, never generating raw SQL via LLM. |
| Secret Exposure | Secrets only from env vars; admin settings endpoint returns masked flags (`gemini_configured: true/false`), never API keys. |
| Brute Force / Abuse | Sliding-window rate limiter on auth and chat endpoints. |

---

## 6. Technical Risks, Environment Findings & Mitigations

### Host Environment Inspection Results (2026-12-24)
- **Available**: Python `3.13.3` (with `SQLAlchemy`, `psycopg2-binary`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `httpx`, `pytest`, `argon2-cffi`, `python-dotenv`, `python-json-logger`, `PyYAML`, `beautifulsoup4`, `openpyxl`, `pillow`), Git `2.52.0`.
- **Not currently on PATH**: `node` / `npm` / `pnpm`, `docker` / `docker-compose`, local PostgreSQL/Redis services.
- **Implication & Mitigation**:
  1. **Backend**: Build a clean FastAPI + SQLAlchemy 2.0 + Alembic codebase that runs with PostgreSQL+Redis in Docker Compose and with SQLite+in-memory fallback locally. Install Python packages (`fastapi`, `uvicorn`, `pydantic`, `pyjwt`, `alembic`, `python-multipart`, `pypdf`, `python-docx`, `rank-bm25`, `google-genai`, `chromadb`, `sentence-transformers` where supported on Python 3.13) inside a virtualenv if network access is approved, keeping optional ML packages cleanly lazy-loaded with graceful fallback adapters.
  2. **Python 3.13 wheel compatibility**: Some older pins of `chromadb` / `torch` / `sentence-transformers` lag Python 3.13. Our provider abstraction ensures the core RAG pipeline (chunking, BM25, cosine vector store, reranking, RRF hybrid fusion, grounded synthesis, evaluation) runs cleanly with zero breakage even when heavy optional native deps aren't installed, while Dockerfile pins Python `3.12-slim` for full `sentence-transformers` + `chromadb` support in containers.
  3. **Frontend**: Author the complete React + TypeScript + Vite + Tailwind CSS + shadcn-style + Lucide + Recharts application in `supportiq/frontend/`. Verify build/runtime if Node.js becomes available; document exact install/dev commands otherwise and never claim an unrun build passed.
  4. **Docker**: Provide valid `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, and `.env.example`; clearly record Docker runtime testing as pending on this host until Docker Desktop/Engine is installed.

---

## 7. API Design Summary (`/api/v1`)

- **Health**: `GET /health`, `GET /health/detailed`
- **Auth**: `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `GET /auth/users` (admin/agent)
- **Conversations & Chat**: `GET /conversations`, `POST /conversations`, `GET /conversations/{id}`, `PATCH /conversations/{id}`, `DELETE /conversations/{id}`, `POST /conversations/{id}/clear`, `POST /conversations/{id}/messages`, `POST /conversations/{id}/messages/{msg_id}/regenerate`, `POST /conversations/{id}/messages/{msg_id}/feedback`
- **Knowledge Base**: `GET /documents`, `POST /documents/upload`, `GET /documents/{id}`, `PATCH /documents/{id}`, `POST /documents/{id}/reprocess`, `DELETE /documents/{id}`, `GET /documents/{id}/chunks`, `POST /documents/search`
- **Tickets & Escalation**: `GET /tickets`, `POST /tickets`, `GET /tickets/{id}`, `PATCH /tickets/{id}`, `POST /tickets/{id}/assign`, `POST /tickets/{id}/notes`
- **Products & Orders (Tool Backing)**: `GET /products`, `GET /orders/{order_number}`
- **Admin, Analytics & Settings**: `GET /analytics/overview`, `GET /analytics/timeseries`, `GET /analytics/intents`, `GET /analytics/faqs`, `GET /analytics/unanswered`, `GET /analytics/feedback`, `GET /settings`, `PATCH /settings`, `GET /audit-logs`, `GET /tool-logs`
- **Evaluation**: `POST /evaluation/run`, `GET /evaluation/runs`, `GET /evaluation/runs/{id}`
