"""Pydantic request/response schemas for SupportIQ API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ---------- Auth ----------

class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=8, max_length=128)
    organization_slug: str = Field(default="novatech", max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)
    organization_slug: Optional[str] = None


class UserInfo(BaseModel):
    id: str
    email: str
    full_name: str
    organization_id: str
    organization_name: str
    role: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserInfo


class OrgUserOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


# ---------- Documents / KB ----------

class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    filename: str
    mime_type: str
    file_size: int
    sha256_hash: str
    version: int
    is_latest: bool
    status: str
    error_message: Optional[str] = None
    visibility: str
    category: str
    tags_json: list[str]
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class DocumentUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    category: Optional[str] = Field(default=None, max_length=80)
    visibility: Optional[Literal["public", "internal"]] = None
    tags: Optional[list[str]] = None


class DocumentChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str
    chunk_index: int
    content: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    token_count: int
    version: int
    metadata_json: dict[str, Any]


class KBSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    category: Optional[str] = None
    document_id: Optional[str] = None
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"


class KBSearchHit(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    section_heading: Optional[str] = None
    page_number: Optional[int] = None
    content: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    version: int
    category: str


# ---------- Conversations & Chat ----------

class ConversationCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)


class ConversationUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    status: Optional[Literal["active", "escalated", "resolved", "archived"]] = None


class MessageSendRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    confirm_action: bool = False


class CitationOut(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    section_heading: Optional[str] = None
    page_number: Optional[int] = None
    score: float
    excerpt: str
    version: int = 1


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: str
    content: str
    intent: Optional[str] = None
    intent_confidence: Optional[float] = None
    rewritten_query: Optional[str] = None
    rag_confidence: Optional[float] = None
    generation_mode: Optional[str] = None
    citations_json: list[dict[str, Any]]
    retrieval_trace_json: dict[str, Any]
    latency_ms: Optional[int] = None
    escalated: bool
    unanswered: bool
    created_at: datetime
    user_feedback: Optional[int] = None


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    title: str
    summary: str
    status: str
    unanswered_streak: int
    escalated: bool
    last_intent: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetailOut(ConversationOut):
    messages: list[MessageOut] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    rating: Literal[1, -1]
    comment: Optional[str] = Field(default=None, max_length=1000)


class ChatTurnResponse(BaseModel):
    user_message: MessageOut
    assistant_message: MessageOut
    conversation: ConversationOut
    escalated_ticket_code: Optional[str] = None


# ---------- Intent Classification ----------

IntentLabel = Literal[
    "product_inquiry",
    "technical_support",
    "order_inquiry",
    "refund_request",
    "return_request",
    "shipping_inquiry",
    "payment_issue",
    "account_assistance",
    "complaint",
    "greeting",
    "general_faq",
    "human_agent_request",
    "unknown",
]


class IntentClassification(BaseModel):
    intent: IntentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    entities: dict[str, Any] = Field(default_factory=dict)
    requires_human: bool = False
    requires_tool: bool = False
    sentiment: Literal["positive", "neutral", "negative", "urgent"] = "neutral"
    reasoning: str = ""


# ---------- Tickets ----------

TicketPriority = Literal["low", "medium", "high", "urgent"]
TicketStatus = Literal["open", "assigned", "in_progress", "waiting_for_customer", "resolved", "closed"]


class TicketCreateRequest(BaseModel):
    conversation_id: Optional[str] = None
    subject: str = Field(min_length=3, max_length=255)
    escalation_reason: str = Field(min_length=3, max_length=160)
    priority: TicketPriority = "medium"
    ai_summary: str = ""


class TicketUpdateRequest(BaseModel):
    status: Optional[TicketStatus] = None
    priority: Optional[TicketPriority] = None
    subject: Optional[str] = Field(default=None, min_length=3, max_length=255)


class TicketAssignRequest(BaseModel):
    agent_id: str


class TicketNoteCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    is_internal: bool = False


class TicketNoteOut(BaseModel):
    id: str
    ticket_id: str
    author_id: str
    author_name: str
    author_role: str
    content: str
    is_internal: bool
    created_at: datetime


class TicketOut(BaseModel):
    id: str
    ticket_code: str
    conversation_id: Optional[str] = None
    customer_id: str
    customer_name: str
    customer_email: str
    assigned_agent_id: Optional[str] = None
    assigned_agent_name: Optional[str] = None
    subject: str
    escalation_reason: str
    priority: str
    status: str
    ai_summary: str
    attempted_solutions_json: list[str]
    retrieved_sources_json: list[dict[str, Any]]
    created_at: datetime
    updated_at: datetime
    resolved_at: Optional[datetime] = None
    note_count: int = 0


class TicketDetailOut(TicketOut):
    notes: list[TicketNoteOut] = Field(default_factory=list)
    conversation_messages: list[MessageOut] = Field(default_factory=list)


# ---------- Products & Orders ----------

class ProductOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    sku: str
    name: str
    category: str
    price: float
    warranty_months: int
    return_window_days: int
    in_stock: bool
    specs_json: dict[str, Any]
    description: str


class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    order_number: str
    customer_email: str
    status: str
    items_json: list[dict[str, Any]]
    total_amount: float
    carrier: Optional[str] = None
    tracking_number: Optional[str] = None
    estimated_delivery: Optional[str] = None
    delivered_at: Optional[datetime] = None
    is_final_sale: bool
    created_at: datetime


# ---------- Settings ----------

class KBSettingsOut(BaseModel):
    llm_provider: str
    llm_model: str
    embedding_provider: str
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    top_k_dense: int
    top_k_bm25: int
    top_k_final: int
    hybrid_alpha: float
    min_relevance_score: float
    escalation_confidence_threshold: float
    max_unanswered_before_escalation: int
    auto_escalate_complaints: bool
    auto_escalate_negative_feedback: bool
    gemini_api_key_status: dict[str, Any]
    active_llm_mode: str
    active_embedding_backend: str
    active_vector_store: str
    active_reranker_backend: str
    cache_backend: str
    updated_at: datetime


class KBSettingsUpdateRequest(BaseModel):
    llm_provider: Optional[Literal["gemini", "demo"]] = None
    llm_model: Optional[str] = Field(default=None, max_length=80)
    embedding_provider: Optional[Literal["sentence-transformers", "local-tfidf"]] = None
    chunk_strategy: Optional[Literal["recursive", "token_aware", "metadata_aware"]] = None
    chunk_size: Optional[int] = Field(default=None, ge=150, le=2000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=500)
    top_k_dense: Optional[int] = Field(default=None, ge=1, le=30)
    top_k_bm25: Optional[int] = Field(default=None, ge=1, le=30)
    top_k_final: Optional[int] = Field(default=None, ge=1, le=15)
    hybrid_alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_relevance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    escalation_confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_unanswered_before_escalation: Optional[int] = Field(default=None, ge=1, le=10)
    auto_escalate_complaints: Optional[bool] = None
    auto_escalate_negative_feedback: Optional[bool] = None


# ---------- Evaluation ----------

class EvaluationRunRequest(BaseModel):
    run_name: str = Field(default="SupportIQ Benchmark", max_length=160)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class EvaluationRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    run_name: str
    mode: str
    dataset_size: int
    metrics_json: dict[str, Any]
    details_json: list[dict[str, Any]]
    created_at: datetime
