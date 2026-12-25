"""SupportIQ FastAPI application entrypoint."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routers import admin, auth, conversations, documents, tickets
from app.core.cache import get_cache
from app.core.config import get_settings
from app.core.logging import get_logger, request_id_ctx, setup_logging
from app.database.session import SessionLocal, init_db
from app.rag.embeddings import get_embedding_provider, get_vector_store
from app.rag.generation import get_llm_status
from app.rag.reranking import get_reranker_status
from app.services.seed_service import seed_demo_data

settings = get_settings()
setup_logging(debug=settings.debug)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_directories()
    init_db()
    with SessionLocal() as db:
        seed_demo_data(db)
    logger.info("SupportIQ backend ready (env=%s).", settings.app_env)
    yield


app = FastAPI(
    title=f"{settings.app_name} API",
    version="1.0.0",
    description=(
        "Intelligent AI Customer Support Platform with hybrid RAG retrieval, reranking, "
        "intent classification, conversation memory, validated tool calling, and human escalation."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_ctx.set(rid)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        request_id_ctx.reset(token)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )


# Health endpoints
@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}


@app.get(f"{settings.api_v1_prefix}/health", tags=["Health"])
def api_health() -> dict[str, object]:
    llm_info = get_llm_status()
    embedder = get_embedding_provider()
    vector_store = get_vector_store()
    return {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.app_env,
        **llm_info,
        "embedding_backend": embedder.backend_name,
        "embedding_is_fallback": getattr(embedder, "is_fallback", False),
        "vector_store": vector_store.backend_name,
        "vector_store_collection": getattr(vector_store, "collection_name", ""),
        "vector_store_is_fallback": getattr(vector_store, "is_fallback", False),
        **get_reranker_status(),
        "cache_backend": get_cache().backend_name,
        "database_dialect": settings.database_url.split("://", 1)[0],
    }


# Register API v1 routers
api_prefix = settings.api_v1_prefix
app.include_router(auth.router, prefix=api_prefix)
app.include_router(documents.router, prefix=api_prefix)
app.include_router(conversations.router, prefix=api_prefix)
app.include_router(tickets.router, prefix=api_prefix)
app.include_router(admin.router, prefix=api_prefix)
