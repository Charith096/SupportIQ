import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Check,
  Copy,
  Eraser,
  Menu,
  MessageSquarePlus,
  RefreshCw,
  Send,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  User,
  X,
} from 'lucide-react';
import { AppShell } from '../components/AppShell';
import { CitationCards } from '../components/CitationCards';
import { MarkdownText } from '../components/MarkdownText';
import { api } from '../services/api';
import type { ChatMessage, Conversation } from '../types';

const SUGGESTED_PROMPTS = [
  'What is the standard return window at NovaTech?',
  'Where is my order ORD-10421?',
  'Is order ORD-10510 eligible for return?',
  'How do I reset Bluetooth pairing on NovaSound Pro?',
  'How much does Express 2-Day shipping cost?',
  'What is the warranty period on NovaPulse Smartwatch X2?',
];

export const ChatPage: React.FC = () => {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [llmMode, setLlmMode] = useState<string>('');
  const bottomRef = useRef<HTMLDivElement>(null);

  const loadConversations = async (selectId?: string) => {
    try {
      const list = await api.listConversations();
      setConversations(list);
      const target = selectId || activeId || list[0]?.id;
      if (target) {
        await selectConversation(target);
      } else {
        setMessages([]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load conversations.');
    } finally {
      setLoading(false);
    }
  };

  const selectConversation = async (id: string) => {
    setActiveId(id);
    setDrawerOpen(false);
    setError('');
    try {
      const detail = await api.getConversation(id);
      setMessages(detail.messages);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load conversation.');
    }
  };

  useEffect(() => {
    api.health().then((h) => setLlmMode(h.llm_mode)).catch(() => {});
    loadConversations();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  const handleNewChat = async () => {
    try {
      const created = await api.createConversation();
      setConversations((prev) => [created, ...prev]);
      setActiveId(created.id);
      setMessages([]);
      setDrawerOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create conversation.');
    }
  };

  const handleSend = async (promptOverride?: string) => {
    const content = (promptOverride ?? input).trim();
    if (!content || sending) return;
    setError('');
    setInput('');

    let targetId = activeId;
    let optimisticId: string | null = null;
    try {
      if (!targetId) {
        const created = await api.createConversation();
        targetId = created.id;
        setActiveId(targetId);
        setConversations((prev) => [created, ...prev]);
      }

      optimisticId = `temp-${Date.now()}`;
      const optimisticUser: ChatMessage = {
        id: optimisticId,
        conversation_id: targetId,
        role: 'user',
        content,
        citations_json: [],
        retrieval_trace_json: {},
        escalated: false,
        unanswered: false,
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, optimisticUser]);
      setSending(true);

      const res = await api.sendMessage(targetId, content);
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== optimisticId),
        res.user_message,
        res.assistant_message,
      ]);
      setConversations((prev) => {
        const others = prev.filter((c) => c.id !== res.conversation.id);
        return [res.conversation, ...others];
      });
    } catch (err) {
      if (optimisticId) {
        setMessages((prev) => prev.filter((m) => m.id !== optimisticId));
      }
      setInput(content);
      setError(err instanceof Error ? err.message : 'Failed to send message.');
    } finally {
      setSending(false);
    }
  };

  const handleCopy = (msg: ChatMessage) => {
    navigator.clipboard.writeText(msg.content);
    setCopiedId(msg.id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleRegenerate = async (msg: ChatMessage) => {
    if (!activeId || sending) return;
    setSending(true);
    try {
      const updated = await api.regenerateMessage(activeId, msg.id);
      setMessages((prev) => prev.map((m) => (m.id === msg.id ? updated : m)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to regenerate response.');
    } finally {
      setSending(false);
    }
  };

  const handleFeedback = async (msg: ChatMessage, rating: 1 | -1) => {
    if (!activeId) return;
    try {
      const res = await api.submitFeedback(activeId, msg.id, rating);
      setMessages((prev) => prev.map((m) => (m.id === msg.id ? { ...m, user_feedback: rating } : m)));
      if (res.escalated_ticket_code) {
        setError(`Negative feedback logged — support ticket ${res.escalated_ticket_code} has been queued.`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Feedback submission failed.');
    }
  };

  const handleClear = async () => {
    if (!activeId) return;
    try {
      const updated = await api.clearConversation(activeId);
      setMessages([]);
      setConversations((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear conversation.');
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteConversation(id);
      const next = conversations.filter((c) => c.id !== id);
      setConversations(next);
      if (activeId === id) {
        if (next[0]) await selectConversation(next[0].id);
        else {
          setActiveId(null);
          setMessages([]);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete conversation.');
    }
  };

  const sidebarContent = (
    <div className="h-full flex flex-col bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-800">
      <div className="p-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center gap-2">
        <button type="button" onClick={handleNewChat} className="btn-primary flex-1">
          <MessageSquarePlus className="h-4 w-4" />
          New Chat
        </button>
        <button
          type="button"
          onClick={() => setDrawerOpen(false)}
          className="lg:hidden h-9 w-9 rounded-xl flex items-center justify-center border border-slate-200 dark:border-slate-700"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-2 space-y-1">
        {conversations.length === 0 ? (
          <div className="p-4 text-xs text-center text-slate-400">No conversations yet.</div>
        ) : (
          conversations.map((c) => (
            <div
              key={c.id}
              className={`group flex items-center justify-between gap-1 rounded-xl px-3 py-2.5 text-sm cursor-pointer transition ${
                activeId === c.id
                  ? 'bg-brand-50 dark:bg-brand-900/30 text-brand-700 dark:text-brand-200 font-medium'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
              }`}
              onClick={() => selectConversation(c.id)}
            >
              <div className="min-w-0 flex-1">
                <div className="truncate">{c.title}</div>
                <div className="text-[11px] text-slate-400 flex items-center gap-1.5 mt-0.5">
                  <span>{c.message_count} msgs</span>
                  {c.escalated && (
                    <span className="text-amber-600 dark:text-amber-400 font-medium">· Escalated</span>
                  )}
                </div>
              </div>
              <button
                type="button"
                aria-label="Delete conversation"
                onClick={(e) => {
                  e.stopPropagation();
                  handleDelete(c.id);
                }}
                className="opacity-0 group-hover:opacity-100 p-1 rounded-lg hover:bg-rose-100 dark:hover:bg-rose-900/40 text-slate-400 hover:text-rose-600 transition"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );

  return (
    <AppShell llmMode={llmMode}>
      <div className="flex-1 flex min-h-0 h-[calc(100vh-4rem)] relative">
        <aside className="hidden lg:block w-72 shrink-0 h-full">{sidebarContent}</aside>

        {drawerOpen && (
          <div className="lg:hidden fixed inset-0 z-40 flex">
            <div className="w-72 h-full shadow-2xl">{sidebarContent}</div>
            <div className="flex-1 bg-slate-900/40" onClick={() => setDrawerOpen(false)} />
          </div>
        )}

        <section className="flex-1 flex flex-col min-w-0 h-full">
          {/* Chat toolbar */}
          <div className="h-12 px-4 border-b border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/70 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <button
                type="button"
                onClick={() => setDrawerOpen(true)}
                className="lg:hidden h-8 w-8 rounded-lg flex items-center justify-center border border-slate-200 dark:border-slate-700"
              >
                <Menu className="h-4 w-4" />
              </button>
              <span className="text-sm font-semibold truncate text-slate-800 dark:text-slate-100">
                {conversations.find((c) => c.id === activeId)?.title || 'SupportIQ Assistant'}
              </span>
            </div>
            {activeId && messages.length > 0 && (
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 px-2.5 py-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 transition"
              >
                <Eraser className="h-3.5 w-3.5" />
                Clear Chat
              </button>
            )}
          </div>

          {/* Messages */}
          <div className="flex-1 overflow-y-auto px-4 py-6">
            <div className="max-w-3xl mx-auto space-y-5">
              {loading ? (
                <div className="text-center py-20 text-sm text-slate-400">Loading conversations...</div>
              ) : messages.length === 0 ? (
                <div className="text-center py-12 space-y-6">
                  <div className="inline-flex h-14 w-14 rounded-2xl bg-brand-600 text-white items-center justify-center shadow-sm">
                    <Bot className="h-7 w-7" />
                  </div>
                  <div>
                    <h2 className="text-2xl font-bold text-slate-900 dark:text-white">
                      How can we help today?
                    </h2>
                    <p className="mt-2 text-sm text-slate-500 dark:text-slate-400 max-w-md mx-auto">
                      Ask about NovaTech products, order tracking, shipping, returns, warranties, or
                      troubleshooting — every policy answer includes verifiable citations.
                    </p>
                  </div>
                  <div className="grid sm:grid-cols-2 gap-2.5 text-left max-w-2xl mx-auto">
                    {SUGGESTED_PROMPTS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => handleSend(q)}
                        className="card p-3.5 text-sm text-slate-700 dark:text-slate-200 hover:border-brand-400 hover:bg-brand-50/40 dark:hover:bg-brand-900/20 transition text-left"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((msg) => {
                  const isUser = msg.role === 'user';
                  const isAgent = msg.role === 'agent';
                  return (
                    <div key={msg.id} className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}>
                      {!isUser && (
                        <div
                          className={`h-8 w-8 shrink-0 rounded-xl flex items-center justify-center mt-0.5 ${
                            isAgent
                              ? 'bg-emerald-600 text-white'
                              : 'bg-brand-600 text-white'
                          }`}
                        >
                          {isAgent ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
                        </div>
                      )}
                      <div className={`max-w-[85%] sm:max-w-[78%] ${isUser ? 'items-end' : 'items-start'} flex flex-col`}>
                        <div
                          className={`rounded-2xl px-4 py-3 shadow-sm ${
                            isUser
                              ? 'bg-brand-600 text-white rounded-br-sm'
                              : isAgent
                                ? 'bg-emerald-50 dark:bg-emerald-950/50 border border-emerald-200 dark:border-emerald-800 rounded-bl-sm'
                                : 'bg-white dark:bg-slate-900 border border-slate-200/80 dark:border-slate-800 rounded-bl-sm'
                          }`}
                        >
                          {isAgent && (
                            <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-400 mb-1">
                              Human Support Agent
                            </div>
                          )}
                          {isUser ? (
                            <p className="text-sm leading-relaxed whitespace-pre-wrap">{msg.content}</p>
                          ) : (
                            <MarkdownText text={msg.content} />
                          )}
                          {!isUser && msg.citations_json?.length > 0 && (
                            <CitationCards citations={msg.citations_json} />
                          )}
                        </div>

                        <div className="mt-1.5 px-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                          <span>
                            {new Date(msg.created_at).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                            })}
                          </span>
                          {!isUser && msg.intent && (
                            <span className="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                              {msg.intent.replace(/_/g, ' ')}
                            </span>
                          )}
                          {!isUser && typeof msg.rag_confidence === 'number' && !isAgent && (
                            <span>{Math.round(msg.rag_confidence * 100)}% conf.</span>
                          )}
                          {!isUser && msg.generation_mode && (
                            <span className="uppercase tracking-wide">{msg.generation_mode}</span>
                          )}
                          {!isUser && !isAgent && (
                            <div className="flex items-center gap-1 ml-1">
                              <button
                                type="button"
                                onClick={() => handleCopy(msg)}
                                title="Copy response"
                                className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 hover:text-slate-700"
                              >
                                {copiedId === msg.id ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                              </button>
                              <button
                                type="button"
                                onClick={() => handleRegenerate(msg)}
                                title="Regenerate response"
                                className="p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 hover:text-slate-700"
                              >
                                <RefreshCw className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => handleFeedback(msg, 1)}
                                title="Helpful"
                                className={`p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 ${
                                  msg.user_feedback === 1 ? 'text-emerald-600' : ''
                                }`}
                              >
                                <ThumbsUp className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => handleFeedback(msg, -1)}
                                title="Needs improvement"
                                className={`p-1 rounded hover:bg-slate-200 dark:hover:bg-slate-800 ${
                                  msg.user_feedback === -1 ? 'text-rose-600' : ''
                                }`}
                              >
                                <ThumbsDown className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })
              )}
              {sending && (
                <div className="flex items-center gap-3">
                  <div className="h-8 w-8 rounded-xl bg-brand-600 text-white flex items-center justify-center">
                    <Bot className="h-4 w-4" />
                  </div>
                  <div className="card px-4 py-3 flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full bg-brand-500 animate-bounce" />
                    <span className="h-2 w-2 rounded-full bg-brand-500 animate-bounce [animation-delay:150ms]" />
                    <span className="h-2 w-2 rounded-full bg-brand-500 animate-bounce [animation-delay:300ms]" />
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          </div>

          {error && (
            <div className="mx-4 mb-2 rounded-xl bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 px-3.5 py-2 text-xs text-amber-800 dark:text-amber-300 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span className="flex-1">{error}</span>
              <button type="button" onClick={() => setError('')} className="hover:opacity-70">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {/* Composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
            className="p-4 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900"
          >
            <div className="max-w-3xl mx-auto flex items-center gap-2.5">
              <input
                className="input flex-1 py-3"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about products, orders (e.g. ORD-10421), returns, shipping, or ask for a human agent..."
                disabled={sending}
              />
              <button
                type="submit"
                disabled={sending || !input.trim()}
                className="btn-primary h-[46px] px-5"
              >
                <Send className="h-4 w-4" />
                <span className="hidden sm:inline">Send</span>
              </button>
            </div>
          </form>
        </section>
      </div>
    </AppShell>
  );
};
