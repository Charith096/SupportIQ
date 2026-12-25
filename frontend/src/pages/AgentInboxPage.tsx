import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Lock,
  MessageSquare,
  Send,
  UserCheck,
} from 'lucide-react';
import { AppShell } from '../components/AppShell';
import { MarkdownText } from '../components/MarkdownText';
import { api } from '../services/api';
import type { OrgUser, Ticket, TicketDetail, TicketPriority, TicketStatus } from '../types';

const PRIORITY_STYLES: Record<TicketPriority, string> = {
  low: 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300',
  medium: 'bg-blue-50 text-blue-700 dark:bg-blue-900/30 dark:text-blue-300',
  high: 'bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300',
  urgent: 'bg-rose-50 text-rose-700 dark:bg-rose-900/30 dark:text-rose-300',
};

const STATUS_OPTIONS: TicketStatus[] = [
  'open',
  'assigned',
  'in_progress',
  'waiting_for_customer',
  'resolved',
  'closed',
];

export const AgentInboxPage: React.FC = () => {
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [selected, setSelected] = useState<TicketDetail | null>(null);
  const [agents, setAgents] = useState<OrgUser[]>([]);
  const [statusFilter, setStatusFilter] = useState('');
  const [priorityFilter, setPriorityFilter] = useState('');
  const [noteText, setNoteText] = useState('');
  const [isInternal, setIsInternal] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  const loadList = async () => {
    setLoading(true);
    try {
      const list = await api.listTickets({
        status: statusFilter || undefined,
        priority: priorityFilter || undefined,
      });
      setTickets(list);
      if (selected && list.some((t) => t.id === selected.id)) {
        const d = await api.getTicket(selected.id);
        setSelected(d);
      } else if (list[0]) {
        const d = await api.getTicket(list[0].id);
        setSelected(d);
      } else {
        setSelected(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load tickets.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadList();
  }, [statusFilter, priorityFilter]);

  useEffect(() => {
    api
      .listUsers()
      .then((users) => setAgents(users.filter((u) => u.role === 'agent' || u.role === 'admin')))
      .catch(() => {});
  }, []);

  const openTicket = async (id: string) => {
    try {
      const detail = await api.getTicket(id);
      setSelected(detail);
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load ticket details.');
    }
  };

  const handleStatusChange = async (status: TicketStatus) => {
    if (!selected) return;
    setSaving(true);
    try {
      await api.updateTicket(selected.id, { status });
      await loadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Status update failed.');
    } finally {
      setSaving(false);
    }
  };

  const handleAssign = async (agentId: string) => {
    if (!selected || !agentId) return;
    setSaving(true);
    try {
      await api.assignTicket(selected.id, agentId);
      await loadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Assignment failed.');
    } finally {
      setSaving(false);
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected || !noteText.trim()) return;
    setSaving(true);
    try {
      await api.addTicketNote(selected.id, noteText.trim(), isInternal);
      setNoteText('');
      await openTicket(selected.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to post note.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <AppShell>
      <div className="flex-1 flex flex-col lg:flex-row h-[calc(100vh-4rem)] min-h-0">
        {/* Queue Sidebar */}
        <aside className="w-full lg:w-96 shrink-0 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-col min-h-[260px] lg:h-full">
          <div className="p-4 border-b border-slate-200 dark:border-slate-800 space-y-3">
            <div className="flex items-center justify-between">
              <h1 className="text-base font-bold text-slate-900 dark:text-white">Support Queue</h1>
              <span className="text-xs font-medium text-slate-500">{tickets.length} tickets</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select
                className="input py-1.5 text-xs"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
              >
                <option value="">All statuses</option>
                {STATUS_OPTIONS.map((st) => (
                  <option key={st} value={st}>
                    {st.replace(/_/g, ' ')}
                  </option>
                ))}
              </select>
              <select
                className="input py-1.5 text-xs"
                value={priorityFilter}
                onChange={(e) => setPriorityFilter(e.target.value)}
              >
                <option value="">All priorities</option>
                <option value="urgent">Urgent</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
              </select>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800">
            {loading ? (
              <div className="p-6 text-center text-sm text-slate-400">Loading tickets...</div>
            ) : tickets.length === 0 ? (
              <div className="p-6 text-center text-sm text-slate-400">No matching tickets.</div>
            ) : (
              tickets.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => openTicket(t.id)}
                  className={`w-full text-left p-4 hover:bg-slate-50 dark:hover:bg-slate-800/60 transition ${
                    selected?.id === t.id ? 'bg-brand-50/70 dark:bg-brand-900/20' : ''
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-mono font-semibold text-brand-600 dark:text-brand-400">
                      {t.ticket_code}
                    </span>
                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${PRIORITY_STYLES[t.priority]}`}>
                      {t.priority}
                    </span>
                  </div>
                  <div className="mt-1 text-sm font-semibold text-slate-900 dark:text-white line-clamp-1">
                    {t.subject}
                  </div>
                  <div className="mt-1 text-xs text-slate-500 line-clamp-1">{t.customer_name} · {t.status.replace(/_/g, ' ')}</div>
                  <div className="mt-1.5 text-[11px] text-slate-400 flex items-center gap-1">
                    {t.assigned_agent_name ? (
                      <>
                        <UserCheck className="h-3 w-3 text-emerald-500" />
                        <span>{t.assigned_agent_name}</span>
                      </>
                    ) : (
                      <>
                        <Clock className="h-3 w-3 text-amber-500" />
                        <span>Queued (unassigned)</span>
                      </>
                    )}
                  </div>
                </button>
              ))
            )}
          </div>
        </aside>

        {/* Ticket Detail Workspace */}
        <section className="flex-1 overflow-y-auto p-6 space-y-6">
          {error && (
            <div className="rounded-xl bg-rose-50 dark:bg-rose-900/20 border border-rose-200 dark:border-rose-800 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300 flex items-center gap-2">
              <AlertCircle className="h-4 w-4" />
              {error}
            </div>
          )}

          {!selected ? (
            <div className="h-full flex flex-col items-center justify-center text-slate-400 py-20">
              <CheckCircle2 className="h-10 w-10 mb-3 opacity-40" />
              <p className="text-sm">Select a support ticket from the queue to review context and respond.</p>
            </div>
          ) : (
            <div className="max-w-4xl mx-auto space-y-6">
              {/* Header */}
              <div className="card p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-brand-600 dark:text-brand-400">
                        {selected.ticket_code}
                      </span>
                      <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold uppercase ${PRIORITY_STYLES[selected.priority]}`}>
                        {selected.priority}
                      </span>
                      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                        {selected.status.replace(/_/g, ' ')}
                      </span>
                    </div>
                    <h2 className="mt-1.5 text-xl font-bold text-slate-900 dark:text-white">
                      {selected.subject}
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      {selected.customer_name} ({selected.customer_email}) · Escalated: {selected.escalation_reason}
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <select
                      className="input py-1.5 text-xs w-44"
                      value={selected.assigned_agent_id || ''}
                      disabled={saving}
                      onChange={(e) => handleAssign(e.target.value)}
                    >
                      <option value="">Assign agent...</option>
                      {agents.map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.full_name}
                        </option>
                      ))}
                    </select>
                    <select
                      className="input py-1.5 text-xs w-44"
                      value={selected.status}
                      disabled={saving}
                      onChange={(e) => handleStatusChange(e.target.value as TicketStatus)}
                    >
                      {STATUS_OPTIONS.map((st) => (
                        <option key={st} value={st}>
                          {st.replace(/_/g, ' ')}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {selected.ai_summary && (
                  <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/70 dark:border-slate-700/70 p-3.5 text-sm">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                      AI Escalation Summary
                    </div>
                    <p className="text-slate-700 dark:text-slate-200">{selected.ai_summary}</p>
                    {selected.attempted_solutions_json?.length > 0 && (
                      <div className="mt-2 text-xs text-slate-500">
                        <span className="font-semibold">Attempted:</span> {selected.attempted_solutions_json.join(' · ')}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Linked Conversation Transcript */}
              {selected.conversation_messages.length > 0 && (
                <div className="card p-5 space-y-3">
                  <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                    <MessageSquare className="h-4 w-4 text-brand-600" />
                    Conversation Transcript
                  </div>
                  <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                    {selected.conversation_messages.map((m) => (
                      <div
                        key={m.id}
                        className={`rounded-xl p-3 text-sm ${
                          m.role === 'user'
                            ? 'bg-brand-50 dark:bg-brand-900/20 border border-brand-100 dark:border-brand-900/40'
                            : 'bg-slate-50 dark:bg-slate-800/60 border border-slate-200/60 dark:border-slate-700/60'
                        }`}
                      >
                        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                          {m.role} {m.intent ? `· ${m.intent}` : ''}
                        </div>
                        <MarkdownText text={m.content} />
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Notes & Replies */}
              <div className="card p-5 space-y-4">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Agent Replies &amp; Internal Notes ({selected.notes.length})
                </h3>
                <div className="space-y-2.5">
                  {selected.notes.length === 0 ? (
                    <p className="text-xs text-slate-400">No replies or notes yet.</p>
                  ) : (
                    selected.notes.map((n) => (
                      <div
                        key={n.id}
                        className={`rounded-xl p-3.5 text-sm border ${
                          n.is_internal
                            ? 'bg-amber-50/70 dark:bg-amber-950/30 border-amber-200 dark:border-amber-800'
                            : 'bg-emerald-50/60 dark:bg-emerald-950/20 border-emerald-200 dark:border-emerald-800'
                        }`}
                      >
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
                            {n.is_internal && <Lock className="h-3 w-3 text-amber-600" />}
                            {n.author_name} ({n.author_role})
                          </span>
                          <span className="text-[11px] text-slate-500">
                            {n.is_internal ? 'Internal note' : 'Sent to customer'} ·{' '}
                            {new Date(n.created_at).toLocaleString()}
                          </span>
                        </div>
                        <p className="text-slate-700 dark:text-slate-200 whitespace-pre-wrap">{n.content}</p>
                      </div>
                    ))
                  )}
                </div>

                <form onSubmit={handleAddNote} className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-3">
                  <div className="flex items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => setIsInternal(false)}
                      className={`px-3 py-1.5 rounded-lg font-medium transition ${
                        !isInternal
                          ? 'bg-emerald-600 text-white'
                          : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      Reply to Customer
                    </button>
                    <button
                      type="button"
                      onClick={() => setIsInternal(true)}
                      className={`px-3 py-1.5 rounded-lg font-medium inline-flex items-center gap-1 transition ${
                        isInternal
                          ? 'bg-amber-600 text-white'
                          : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      <Lock className="h-3 w-3" />
                      Internal Note
                    </button>
                  </div>
                  <textarea
                    className="input min-h-[84px]"
                    value={noteText}
                    onChange={(e) => setNoteText(e.target.value)}
                    placeholder={
                      isInternal
                        ? 'Add a private note visible only to agents and admins...'
                        : 'Write a response visible to the customer...'
                    }
                  />
                  <div className="flex justify-end">
                    <button type="submit" disabled={saving || !noteText.trim()} className="btn-primary">
                      <Send className="h-4 w-4" />
                      {isInternal ? 'Save Internal Note' : 'Send Customer Reply'}
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </section>
      </div>
    </AppShell>
  );
};
