# SupportIQ REST API Reference (`/api/v1`)

Interactive OpenAPI / Swagger UI is automatically served by FastAPI at `http://localhost:8000/docs` when running the backend.

## Health
- `GET /health` — Lightweight liveness probe
- `GET /api/v1/health` — Detailed backend status (`llm_mode`, `configured_llm_mode`, `llm_status`, `gemini_configured`, `gemini_model`, `gemini_sdk_installed`, `embedding_backend`, `vector_store`, `reranker_backend`, `cache_backend`, `database_dialect`). Never exposes secrets.

## Authentication (`Authorization: Bearer <jwt>`)
- `POST /api/v1/auth/register` — Register a customer account in an organization
- `POST /api/v1/auth/login` — Authenticate and receive JWT token + user profile
- `GET /api/v1/auth/me` — Current authenticated user & organization membership
- `GET /api/v1/auth/users?role_filter=` — List org users (`agent`, `admin`)

## Conversations & Chat
- `GET /api/v1/conversations` — List sessions (customers see only own; agents/admins scoped to org)
- `POST /api/v1/conversations` — Create a new conversation session
- `GET /api/v1/conversations/{id}` — Load conversation metadata + ordered messages + user feedback
- `PATCH /api/v1/conversations/{id}` — Rename or update status
- `DELETE /api/v1/conversations/{id}` — Delete conversation
- `POST /api/v1/conversations/{id}/clear` — Clear messages & reset memory/escalation state
- `POST /api/v1/conversations/{id}/messages` — Run full intent + memory + tool + hybrid RAG + escalation turn
- `POST /api/v1/conversations/{id}/messages/{msg_id}/regenerate` — Re-run last prompt for an assistant turn
- `POST /api/v1/conversations/{id}/messages/{msg_id}/feedback` — Submit thumbs up (`1`) or thumbs down (`-1`); optional auto-escalation on `-1`

## Knowledge Base (`agent`/`admin` read, `admin` write)
- `GET /api/v1/documents` — List latest org documents (supports `category`, `status_filter`, `include_older_versions`)
- `POST /api/v1/documents/upload` — Multipart upload (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`), duplicate check, versioning, chunking, embedding, indexing
- `GET /api/v1/documents/{id}` — Document metadata
- `PATCH /api/v1/documents/{id}` — Update title/category/visibility/tags (auto-reindexes on category/visibility change)
- `POST /api/v1/documents/{id}/reprocess` — Re-chunk and re-embed using active KB settings
- `DELETE /api/v1/documents/{id}` — Remove document, chunks, vectors, and stored file
- `GET /api/v1/documents/{id}/chunks` — Inspect chunk records & metadata
- `POST /api/v1/documents/search` — Hybrid/dense/BM25 search enforcing role visibility & tenant isolation

## Support Tickets & Human Escalation
- `GET /api/v1/tickets?status_filter=&priority_filter=&assigned_to_me=` — List authorized tickets
- `POST /api/v1/tickets` — Manually create a queued ticket
- `GET /api/v1/tickets/{id}` — Ticket details, notes (internal hidden from customers), and linked conversation transcript
- `PATCH /api/v1/tickets/{id}` — Update status/priority/subject (`agent`, `admin`)
- `POST /api/v1/tickets/{id}/assign` — Assign ticket to an org agent/admin (`agent`, `admin`)
- `POST /api/v1/tickets/{id}/notes` — Post public reply (also appended to customer transcript) or internal note (`agent`, `admin` only)

## Analytics, Settings, Logs & Evaluation
- `GET /api/v1/analytics/overview` — KPI summary (`agent`, `admin`)
- `GET /api/v1/analytics/timeseries?days=14` — Daily AI-resolved vs escalated counts
- `GET /api/v1/analytics/intents` — Intent frequency breakdown
- `GET /api/v1/analytics/faqs` — Most frequent customer questions
- `GET /api/v1/analytics/unanswered` — Low-confidence / unanswered queries
- `GET /api/v1/analytics/feedback` — Positive vs negative feedback distribution
- `GET /api/v1/settings` & `PATCH /api/v1/settings` — RAG & escalation config (`admin`; API keys are strictly masked)
- `GET /api/v1/audit-logs` & `GET /api/v1/tool-logs` — Security & tool execution audit logs (`admin`)
- `GET /api/v1/products` & `GET /api/v1/orders/{order_number}` — Demo catalog & order records (ownership enforced)
- `POST /api/v1/evaluation/run`, `GET /api/v1/evaluation/runs`, `GET /api/v1/evaluation/runs/{id}` — Reproducible RAG benchmark (`admin`)
