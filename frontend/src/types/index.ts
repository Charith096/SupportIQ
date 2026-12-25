export type UserRole = 'customer' | 'agent' | 'admin';

export interface UserInfo {
  id: string;
  email: string;
  full_name: string;
  organization_id: string;
  organization_name: string;
  role: UserRole;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserInfo;
}

export interface OrgUser {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface Citation {
  index?: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  section_heading?: string | null;
  page_number?: number | null;
  score: number;
  excerpt: string;
  version: number;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'agent' | 'system';
  content: string;
  intent?: string | null;
  intent_confidence?: number | null;
  rewritten_query?: string | null;
  rag_confidence?: number | null;
  generation_mode?: string | null;
  citations_json: Citation[];
  retrieval_trace_json: Record<string, unknown>;
  latency_ms?: number | null;
  escalated: boolean;
  unanswered: boolean;
  created_at: string;
  user_feedback?: number | null;
}

export interface Conversation {
  id: string;
  user_id: string;
  title: string;
  summary: string;
  status: 'active' | 'escalated' | 'resolved' | 'archived';
  unanswered_streak: number;
  escalated: boolean;
  last_intent?: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[];
}

export interface ChatTurnResponse {
  user_message: ChatMessage;
  assistant_message: ChatMessage;
  conversation: Conversation;
  escalated_ticket_code?: string | null;
}

export interface KBDocument {
  id: string;
  title: string;
  filename: string;
  mime_type: string;
  file_size: number;
  sha256_hash: string;
  version: number;
  is_latest: boolean;
  status: 'pending' | 'processing' | 'indexed' | 'failed';
  error_message?: string | null;
  visibility: 'public' | 'internal';
  category: string;
  tags_json: string[];
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface KBSearchHit {
  chunk_id: string;
  document_id: string;
  document_name: string;
  section_heading?: string | null;
  page_number?: number | null;
  content: string;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number;
  version: number;
  category: string;
}

export type TicketPriority = 'low' | 'medium' | 'high' | 'urgent';
export type TicketStatus =
  | 'open'
  | 'assigned'
  | 'in_progress'
  | 'waiting_for_customer'
  | 'resolved'
  | 'closed';

export interface TicketNote {
  id: string;
  ticket_id: string;
  author_id: string;
  author_name: string;
  author_role: string;
  content: string;
  is_internal: boolean;
  created_at: string;
}

export interface Ticket {
  id: string;
  ticket_code: string;
  conversation_id?: string | null;
  customer_id: string;
  customer_name: string;
  customer_email: string;
  assigned_agent_id?: string | null;
  assigned_agent_name?: string | null;
  subject: string;
  escalation_reason: string;
  priority: TicketPriority;
  status: TicketStatus;
  ai_summary: string;
  attempted_solutions_json: string[];
  retrieved_sources_json: Citation[];
  created_at: string;
  updated_at: string;
  resolved_at?: string | null;
  note_count: number;
}

export interface TicketDetail extends Ticket {
  notes: TicketNote[];
  conversation_messages: ChatMessage[];
}

export interface AnalyticsOverview {
  total_conversations: number;
  total_messages: number;
  ai_resolved_conversations: number;
  human_escalated_conversations: number;
  open_support_tickets: number;
  avg_response_time_ms: number;
  csat_score: number;
  ai_resolution_rate: number;
  escalation_rate: number;
  indexed_documents: number;
  feedback_count: number;
}

export interface KBSettings {
  llm_provider: string;
  llm_model: string;
  embedding_provider: string;
  chunk_strategy: string;
  chunk_size: number;
  chunk_overlap: number;
  top_k_dense: number;
  top_k_bm25: number;
  top_k_final: number;
  hybrid_alpha: number;
  min_relevance_score: number;
  escalation_confidence_threshold: number;
  max_unanswered_before_escalation: number;
  auto_escalate_complaints: boolean;
  auto_escalate_negative_feedback: boolean;
  gemini_api_key_status: { configured: boolean; preview: string };
  active_llm_mode: string;
  active_embedding_backend: string;
  active_vector_store: string;
  active_reranker_backend: string;
  cache_backend: string;
  updated_at: string;
}

export interface EvaluationRun {
  id: string;
  run_name: string;
  mode: string;
  dataset_size: number;
  metrics_json: Record<string, number>;
  details_json: Array<Record<string, unknown>>;
  created_at: string;
}

export interface HealthInfo {
  status: string;
  service: string;
  environment: string;
  llm_mode: string;
  gemini_configured: boolean;
  embedding_backend: string;
  vector_store: string;
  reranker_backend: string;
  cache_backend: string;
  database_dialect: string;
}
