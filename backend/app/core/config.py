"""SupportIQ application configuration backed by environment variables."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "SupportIQ"
    app_env: str = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    secret_key: str = secrets.token_urlsafe(48)
    access_token_expire_minutes: int = 720
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"

    # Database & Cache
    database_url: str = "sqlite:///./data/supportiq.db"
    redis_url: str = ""

    # Storage & Vector DB
    upload_dir: str = "./data/uploads"
    vector_store_backend: str = "chromadb"  # chromadb | local-cosine
    chroma_persist_dir: str = "./data/chroma"
    chroma_persist_directory: str = ""  # Optional alias overriding chroma_persist_dir
    chroma_collection_name: str = "supportiq_chunks"
    max_upload_size_mb: int = 10
    allowed_upload_extensions: str = ".pdf,.docx,.txt,.md,.csv"

    # LLM Provider
    # LLM_MODE defaults to "demo" so local dev works without paid keys.
    # Set LLM_MODE=gemini together with GEMINI_API_KEY to activate live Gemini generation.
    llm_mode: str = "demo"
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = 0.2
    gemini_max_output_tokens: int = 1024
    gemini_timeout_seconds: float = 20.0
    gemini_max_retries: int = 2

    # Embedding & Reranking
    embedding_provider: str = "sentence-transformers"
    embedding_backend: str = ""  # Optional alias: sentence_transformers | local-tfidf
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    reranker_provider: str = "cross-encoder"
    reranker_backend: str = ""  # Optional alias: cross_encoder | lexical
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    reranker_top_n: int = 20
    reranker_batch_size: int = 16

    # Hybrid Reranking Blend (CrossEncoder + Dense + Anchored RRF) & Compound Query Decomposition
    hybrid_rerank_enabled: bool = True
    rerank_weight_cross_encoder: float = 0.50
    rerank_weight_dense: float = 0.35
    rerank_weight_rrf: float = 0.15
    compound_query_decomposition_enabled: bool = True
    compound_query_max_subqueries: int = 3

    # RAG Defaults
    default_chunk_strategy: str = "metadata_aware"
    default_chunk_size: int = 700
    default_chunk_overlap: int = 120
    default_top_k_dense: int = 10
    default_top_k_bm25: int = 10
    default_top_k_final: int = 5
    default_hybrid_alpha: float = 0.6
    default_min_relevance_score: float = 0.18
    default_escalation_confidence_threshold: float = 0.45
    default_max_unanswered_before_escalation: int = 2

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_chat_per_minute: int = 30
    rate_limit_auth_per_minute: int = 20

    # Demo Seed Data
    seed_demo_data: bool = True
    demo_admin_email: str = "admin@novatech.example.com"
    demo_admin_password: str = "AdminPass123!"
    demo_agent_email: str = "agent@novatech.example.com"
    demo_agent_password: str = "AgentPass123!"
    demo_customer_email: str = "customer@novatech.example.com"
    demo_customer_password: str = "CustomerPass123!"

    @field_validator("database_url")
    @classmethod
    def _ensure_sqlite_dir(cls, value: str) -> str:
        if value.startswith("sqlite:///") and ":memory:" not in value:
            db_path = value.replace("sqlite:///", "", 1)
            Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        return value

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {
            ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
            for ext in self.allowed_upload_extensions.split(",")
            if ext.strip()
        }

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def normalized_llm_mode(self) -> str:
        mode = (self.llm_mode or "demo").strip().lower()
        return mode if mode in ("demo", "gemini") else "demo"

    @property
    def resolved_embedding_backend(self) -> str:
        raw = (self.embedding_backend or self.embedding_provider or "sentence_transformers").strip().lower()
        if raw in ("sentence_transformers", "sentence-transformers", "st", "minilm"):
            return "sentence_transformers"
        if raw in ("local-tfidf", "local_tfidf", "local-hashed-tfidf", "fallback", "demo"):
            return "local-hashed-tfidf"
        return raw

    @property
    def resolved_vector_store_backend(self) -> str:
        raw = (self.vector_store_backend or "chromadb").strip().lower()
        if raw in ("chromadb", "chroma"):
            return "chromadb"
        if raw in ("local-cosine", "local_cosine", "local", "fallback"):
            return "local-cosine"
        return raw

    @property
    def resolved_chroma_persist_dir(self) -> str:
        return (self.chroma_persist_directory or self.chroma_persist_dir or "./data/chroma").strip()

    @property
    def resolved_reranker_backend(self) -> str:
        raw = (self.reranker_backend or self.reranker_provider or "cross_encoder").strip().lower()
        if raw in ("cross_encoder", "cross-encoder", "crossencoder", "ce"):
            return "cross_encoder"
        if raw in ("lexical", "lexical-overlap-reranker", "lexical_overlap", "fallback", "demo"):
            return "lexical"
        return raw

    def ensure_directories(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.resolved_chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///") and ":memory:" not in self.database_url:
            db_path = self.database_url.replace("sqlite:///", "", 1)
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
