import type {
  AnalyticsOverview,
  AuthResponse,
  ChatMessage,
  ChatTurnResponse,
  Conversation,
  ConversationDetail,
  EvaluationRun,
  HealthInfo,
  KBDocument,
  KBSearchHit,
  KBSettings,
  OrgUser,
  Ticket,
  TicketDetail,
  TicketNote,
  TicketPriority,
  TicketStatus,
  UserInfo,
} from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

function getToken(): string | null {
  return localStorage.getItem('supportiq_token');
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (res.status === 204) return undefined as unknown as T;

  let data: unknown = null;
  const text = await res.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    if (data && typeof data === 'object' && 'detail' in data) {
      const rawDetail = (data as { detail: unknown }).detail;
      if (typeof rawDetail === 'string' && rawDetail.trim()) {
        detail = rawDetail;
      } else if (Array.isArray(rawDetail) && rawDetail.length > 0) {
        detail = rawDetail
          .map((item) =>
            item && typeof item === 'object' && 'msg' in item
              ? String((item as { msg: unknown }).msg)
              : String(item),
          )
          .join('; ');
      }
    }
    throw new ApiError(detail, res.status);
  }
  return data as T;
}

export const api = {
  health: () => request<HealthInfo>('/health'),

  // Auth
  login: (email: string, password: string) =>
    request<AuthResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),
  register: (full_name: string, email: string, password: string) =>
    request<AuthResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ full_name, email, password, organization_slug: 'novatech' }),
    }),
  me: () => request<UserInfo>('/auth/me'),
  listUsers: (roleFilter?: string) =>
    request<OrgUser[]>(`/auth/users${roleFilter ? `?role_filter=${encodeURIComponent(roleFilter)}` : ''}`),

  // Conversations & Chat
  listConversations: () => request<Conversation[]>('/conversations'),
  createConversation: (title?: string) =>
    request<Conversation>('/conversations', { method: 'POST', body: JSON.stringify({ title }) }),
  getConversation: (id: string) => request<ConversationDetail>(`/conversations/${id}`),
  deleteConversation: (id: string) => request<void>(`/conversations/${id}`, { method: 'DELETE' }),
  clearConversation: (id: string) =>
    request<Conversation>(`/conversations/${id}/clear`, { method: 'POST' }),
  sendMessage: (conversationId: string, content: string, confirm_action = false) =>
    request<ChatTurnResponse>(`/conversations/${conversationId}/messages`, {
      method: 'POST',
      body: JSON.stringify({ content, confirm_action }),
    }),
  regenerateMessage: (conversationId: string, messageId: string) =>
    request<ChatMessage>(`/conversations/${conversationId}/messages/${messageId}/regenerate`, {
      method: 'POST',
    }),
  submitFeedback: (conversationId: string, messageId: string, rating: 1 | -1, comment?: string) =>
    request<{ status: string; rating: number; escalated_ticket_code?: string | null }>(
      `/conversations/${conversationId}/messages/${messageId}/feedback`,
      { method: 'POST', body: JSON.stringify({ rating, comment }) },
    ),

  // Documents / KB
  listDocuments: () => request<KBDocument[]>('/documents'),
  uploadDocument: (formData: FormData) =>
    request<KBDocument>('/documents/upload', { method: 'POST', body: formData }),
  reprocessDocument: (id: string) =>
    request<KBDocument>(`/documents/${id}/reprocess`, { method: 'POST' }),
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: 'DELETE' }),
  searchKB: (query: string, mode: 'hybrid' | 'dense' | 'bm25' = 'hybrid', top_k = 5) =>
    request<KBSearchHit[]>('/documents/search', {
      method: 'POST',
      body: JSON.stringify({ query, mode, top_k }),
    }),

  // Tickets
  listTickets: (params?: { status?: string; priority?: string }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set('status_filter', params.status);
    if (params?.priority) qs.set('priority_filter', params.priority);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<Ticket[]>(`/tickets${suffix}`);
  },
  getTicket: (id: string) => request<TicketDetail>(`/tickets/${id}`),
  updateTicket: (id: string, body: { status?: TicketStatus; priority?: TicketPriority }) =>
    request<Ticket>(`/tickets/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  assignTicket: (id: string, agent_id: string) =>
    request<Ticket>(`/tickets/${id}/assign`, { method: 'POST', body: JSON.stringify({ agent_id }) }),
  addTicketNote: (id: string, content: string, is_internal: boolean) =>
    request<TicketNote>(`/tickets/${id}/notes`, {
      method: 'POST',
      body: JSON.stringify({ content, is_internal }),
    }),

  // Analytics & Admin
  overview: () => request<AnalyticsOverview>('/analytics/overview'),
  timeseries: (days = 14) =>
    request<Array<{ date: string; conversations: number; escalated: number; ai_resolved: number }>>(
      `/analytics/timeseries?days=${days}`,
    ),
  intents: () => request<Array<{ intent: string; count: number }>>('/analytics/intents'),
  faqs: () => request<Array<{ question: string; count: number }>>('/analytics/faqs'),
  unanswered: () =>
    request<Array<{ message_id: string; conversation_id: string; question: string; confidence: number; created_at: string }>>(
      '/analytics/unanswered',
    ),
  feedbackStats: () =>
    request<{ positive: number; negative: number; total: number; distribution: Array<{ label: string; count: number }> }>(
      '/analytics/feedback',
    ),
  getSettings: () => request<KBSettings>('/settings'),
  updateSettings: (payload: Partial<KBSettings>) =>
    request<KBSettings>('/settings', { method: 'PATCH', body: JSON.stringify(payload) }),
  listEvalRuns: () => request<EvaluationRun[]>('/evaluation/runs'),
  runEvaluation: (run_name: string, mode: 'hybrid' | 'dense' | 'bm25' = 'hybrid') =>
    request<EvaluationRun>('/evaluation/run', {
      method: 'POST',
      body: JSON.stringify({ run_name, mode, top_k: 5 }),
    }),
};
