import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Clock,
  FlaskConical,
  MessageSquare,
  Play,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  ThumbsUp,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AppShell } from '../components/AppShell';
import { api } from '../services/api';
import type { AnalyticsOverview, EvaluationRun, KBDocument, KBSearchHit, KBSettings } from '../types';

type Tab = 'overview' | 'kb' | 'eval' | 'settings';

export const AdminDashboardPage: React.FC = () => {
  const [tab, setTab] = useState<Tab>('overview');
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [timeseries, setTimeseries] = useState<Array<{ date: string; conversations: number; escalated: number; ai_resolved: number }>>([]);
  const [intents, setIntents] = useState<Array<{ intent: string; count: number }>>([]);
  const [faqs, setFaqs] = useState<Array<{ question: string; count: number }>>([]);
  const [unanswered, setUnanswered] = useState<Array<{ message_id: string; question: string; confidence: number }>>([]);
  const [fbDist, setFbDist] = useState<Array<{ label: string; count: number }>>([]);

  const [docs, setDocs] = useState<KBDocument[]>([]);
  const [uploadTitle, setUploadTitle] = useState('');
  const [uploadCategory, setUploadCategory] = useState('general');
  const [uploadVisibility, setUploadVisibility] = useState<'public' | 'internal'>('public');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchHits, setSearchHits] = useState<KBSearchHit[]>([]);

  const [evalRuns, setEvalRuns] = useState<EvaluationRun[]>([]);
  const [evalMode, setEvalMode] = useState<'hybrid' | 'dense' | 'bm25'>('hybrid');
  const [evalBusy, setEvalBusy] = useState(false);

  const [settings, setSettings] = useState<KBSettings | null>(null);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  const loadAnalytics = async () => {
    const [ov, ts, it, fq, un, fb] = await Promise.all([
      api.overview(),
      api.timeseries(14),
      api.intents(),
      api.faqs(),
      api.unanswered(),
      api.feedbackStats(),
    ]);
    setOverview(ov);
    setTimeseries(ts);
    setIntents(it);
    setFaqs(fq);
    setUnanswered(un);
    setFbDist(fb.distribution);
  };

  const loadDocs = async () => setDocs(await api.listDocuments());
  const loadEval = async () => setEvalRuns(await api.listEvalRuns());
  const loadSettings = async () => setSettings(await api.getSettings());

  useEffect(() => {
    loadAnalytics().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load analytics.'));
    loadDocs().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load documents.'));
    loadEval().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load evaluation runs.'));
    loadSettings().catch((e) => setError(e instanceof Error ? e.message : 'Failed to load settings.'));
  }, []);

  const flash = (msg: string) => {
    setError('');
    setNotice(msg);
    setTimeout(() => setNotice(''), 3500);
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    const fd = new FormData();
    fd.append('file', uploadFile);
    if (uploadTitle.trim()) fd.append('title', uploadTitle.trim());
    fd.append('category', uploadCategory);
    fd.append('visibility', uploadVisibility);
    try {
      await api.uploadDocument(fd);
      setUploadFile(null);
      setUploadTitle('');
      if (fileInputRef.current) fileInputRef.current.value = '';
      await loadDocs();
      flash('Document uploaded, chunked, and indexed successfully.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    }
  };

  const handleKBSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    try {
      setSearchHits(await api.searchKB(searchQuery.trim(), 'hybrid', 5));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Search failed.');
    }
  };

  const handleRunEval = async () => {
    setEvalBusy(true);
    setError('');
    try {
      await api.runEvaluation(`Dashboard Eval (${evalMode})`, evalMode);
      await loadEval();
      flash('RAG evaluation completed and metrics saved.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation failed.');
    } finally {
      setEvalBusy(false);
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!settings) return;
    try {
      const updated = await api.updateSettings({
        llm_provider: settings.llm_provider,
        llm_model: settings.llm_model,
        chunk_strategy: settings.chunk_strategy,
        chunk_size: settings.chunk_size,
        chunk_overlap: settings.chunk_overlap,
        top_k_final: settings.top_k_final,
        hybrid_alpha: settings.hybrid_alpha,
        min_relevance_score: settings.min_relevance_score,
        escalation_confidence_threshold: settings.escalation_confidence_threshold,
        max_unanswered_before_escalation: settings.max_unanswered_before_escalation,
        auto_escalate_complaints: settings.auto_escalate_complaints,
        auto_escalate_negative_feedback: settings.auto_escalate_negative_feedback,
      });
      setSettings(updated);
      flash('RAG & escalation settings updated.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save settings.');
    }
  };

  const navTabs: Array<{ id: Tab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    { id: 'overview', label: 'Overview & Analytics', icon: BarChart3 },
    { id: 'kb', label: 'Knowledge Base', icon: BookOpen },
    { id: 'eval', label: 'RAG Evaluation', icon: FlaskConical },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return (
    <AppShell llmMode={settings?.active_llm_mode}>
      <div className="max-w-[1500px] w-full mx-auto px-4 py-6 flex flex-col md:flex-row gap-6">
        <aside className="md:w-60 shrink-0 space-y-1">
          {navTabs.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`w-full flex items-center gap-2.5 px-3.5 py-2.5 rounded-xl text-sm font-medium transition ${
                tab === id
                  ? 'bg-brand-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-slate-200/60 dark:hover:bg-slate-800'
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </aside>

        <div className="flex-1 min-w-0 space-y-6">
          {notice && (
            <div className="rounded-xl bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-200 dark:border-emerald-800 px-4 py-2.5 text-sm text-emerald-700 dark:text-emerald-300">
              {notice}
            </div>
          )}
          {error && (
            <div className="rounded-xl bg-rose-50 dark:bg-rose-900/20 border border-rose-200 dark:border-rose-800 px-4 py-2.5 text-sm text-rose-700 dark:text-rose-300">
              {error}
            </div>
          )}

          {tab === 'overview' && overview && (
            <div className="space-y-6">
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                {[
                  { label: 'Total Conversations', value: overview.total_conversations, icon: MessageSquare },
                  { label: 'AI Resolution Rate', value: `${overview.ai_resolution_rate}%`, icon: ShieldCheck },
                  { label: 'Avg Response Time', value: `${overview.avg_response_time_ms} ms`, icon: Clock },
                  { label: 'CSAT Score', value: `${overview.csat_score}%`, icon: ThumbsUp },
                ].map(({ label, value, icon: Icon }) => (
                  <div key={label} className="card p-5 min-w-0">
                    <div className="flex items-center justify-between text-slate-500 text-xs font-medium">
                      <span>{label}</span>
                      <Icon className="h-4 w-4 text-brand-500" />
                    </div>
                    <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">{value}</div>
                  </div>
                ))}
              </div>

              <div className="grid lg:grid-cols-3 gap-6">
                <div className="card p-5 lg:col-span-2 min-w-0 overflow-hidden">
                  <h3 className="text-sm font-semibold mb-4">Conversations Over Time (14 Days)</h3>
                  <div className="h-64 w-full min-w-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={timeseries}>
                        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                        <XAxis dataKey="date" tick={{ fontSize: 11 }} tickFormatter={(d) => String(d).slice(5)} />
                        <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                        <Tooltip />
                        <Area type="monotone" dataKey="ai_resolved" stroke="#4f46e5" fill="#4f46e5" fillOpacity={0.15} name="AI Resolved" />
                        <Area type="monotone" dataKey="escalated" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.2} name="Escalated" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card p-5 min-w-0 overflow-hidden">
                  <h3 className="text-sm font-semibold mb-4">Customer Feedback</h3>
                  <div className="h-64 w-full min-w-0 flex items-center justify-center">
                    {fbDist.some((d) => d.count > 0) ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie data={fbDist} dataKey="count" nameKey="label" outerRadius={80} label>
                            <Cell fill="#10b981" />
                            <Cell fill="#ef4444" />
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                    ) : (
                      <p className="text-xs text-slate-400">No customer feedback recorded yet.</p>
                    )}
                  </div>
                </div>
              </div>

              <div className="grid lg:grid-cols-2 gap-6">
                <div className="card p-5 min-w-0 overflow-hidden">
                  <h3 className="text-sm font-semibold mb-4">Top Customer Intents</h3>
                  <div className="h-60 w-full min-w-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={intents} layout="vertical" margin={{ left: 30 }}>
                        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                        <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                        <YAxis type="category" dataKey="intent" tick={{ fontSize: 11 }} width={120} />
                        <Tooltip />
                        <Bar dataKey="count" fill="#6366f1" radius={[0, 6, 6, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card p-5 min-w-0 overflow-hidden space-y-4">
                  <div>
                    <h3 className="text-sm font-semibold mb-2">Unanswered Questions ({unanswered.length})</h3>
                    {unanswered.length === 0 ? (
                      <p className="text-xs text-slate-400">No unanswered questions recorded.</p>
                    ) : (
                      <ul className="space-y-2 text-xs">
                        {unanswered.slice(0, 5).map((u) => (
                          <li key={u.message_id} className="p-2.5 rounded-xl bg-amber-50/60 dark:bg-amber-900/20 flex justify-between gap-2">
                            <span className="truncate">{u.question}</span>
                            <span className="shrink-0 font-mono text-amber-700 dark:text-amber-300">
                              {Math.round((u.confidence || 0) * 100)}%
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <div className="pt-2 border-t border-slate-200 dark:border-slate-800">
                    <h3 className="text-sm font-semibold mb-2">Most Frequently Asked</h3>
                    <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300">
                      {faqs.slice(0, 4).map((f) => (
                        <li key={f.question} className="flex justify-between gap-2">
                          <span className="truncate">{f.question}</span>
                          <span className="font-semibold text-slate-400">×{f.count}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}

          {tab === 'kb' && (
            <div className="space-y-6">
              <form onSubmit={handleUpload} className="card p-5 space-y-4">
                <h3 className="text-sm font-semibold flex items-center gap-2">
                  <Upload className="h-4 w-4 text-brand-600" />
                  Upload Knowledge Base Document (PDF, DOCX, TXT, MD, CSV)
                </h3>
                <div className="grid sm:grid-cols-4 gap-3">
                  <input
                    className="input"
                    placeholder="Document title (optional)"
                    value={uploadTitle}
                    onChange={(e) => setUploadTitle(e.target.value)}
                  />
                  <input
                    className="input"
                    placeholder="Category"
                    value={uploadCategory}
                    onChange={(e) => setUploadCategory(e.target.value)}
                  />
                  <select
                    className="input"
                    value={uploadVisibility}
                    onChange={(e) => setUploadVisibility(e.target.value as 'public' | 'internal')}
                  >
                    <option value="public">Public (Customers + Agents)</option>
                    <option value="internal">Internal (Agents + Admins only)</option>
                  </select>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".pdf,.docx,.txt,.md,.csv"
                    className="input py-1.5 text-xs"
                    onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                    required
                  />
                </div>
                <button type="submit" disabled={!uploadFile} className="btn-primary">
                  <Upload className="h-4 w-4" />
                  Upload &amp; Index
                </button>
              </form>

              <div className="card p-5 space-y-3">
                <form onSubmit={handleKBSearch} className="flex gap-2">
                  <input
                    className="input"
                    placeholder="Test hybrid search across indexed documents..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                  <button type="submit" className="btn-secondary shrink-0">
                    <Search className="h-4 w-4" />
                    Search
                  </button>
                </form>
                {searchHits.length > 0 && (
                  <div className="space-y-2 pt-2">
                    {searchHits.map((h) => (
                      <div key={h.chunk_id} className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 text-xs">
                        <div className="flex justify-between font-semibold">
                          <span>{h.document_name} {h.section_heading ? `· ${h.section_heading}` : ''}</span>
                          <span className="text-emerald-600">
                            rerank {h.rerank_score.toFixed(2)} | dense {h.dense_score.toFixed(2)} | bm25 {h.bm25_score.toFixed(2)}
                          </span>
                        </div>
                        <p className="mt-1 text-slate-600 dark:text-slate-300 line-clamp-2">{h.content}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="card overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                    <tr>
                      <th className="px-4 py-3">Document</th>
                      <th className="px-4 py-3">Category</th>
                      <th className="px-4 py-3">Visibility</th>
                      <th className="px-4 py-3">Ver</th>
                      <th className="px-4 py-3">Chunks</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {docs.map((d) => (
                      <tr key={d.id}>
                        <td className="px-4 py-3 font-medium">
                          {d.title}
                          <div className="text-xs text-slate-400">{d.filename}</div>
                        </td>
                        <td className="px-4 py-3 text-xs">{d.category}</td>
                        <td className="px-4 py-3 text-xs">
                          <span className={`px-2 py-0.5 rounded-full ${d.visibility === 'internal' ? 'bg-amber-100 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300' : 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300'}`}>
                            {d.visibility}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-xs">v{d.version}</td>
                        <td className="px-4 py-3 text-xs">{d.chunk_count}</td>
                        <td className="px-4 py-3 text-xs capitalize">{d.status}</td>
                        <td className="px-4 py-3 text-right space-x-1">
                          <button
                            type="button"
                            title="Reprocess"
                            onClick={() => api.reprocessDocument(d.id).then(loadDocs).then(() => flash('Document reprocessed.'))}
                            className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500"
                          >
                            <RefreshCw className="h-4 w-4" />
                          </button>
                          <button
                            type="button"
                            title="Delete"
                            onClick={() => api.deleteDocument(d.id).then(loadDocs).then(() => flash('Document deleted.'))}
                            className="p-1.5 rounded-lg hover:bg-rose-50 dark:hover:bg-rose-900/30 text-rose-500"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === 'eval' && (
            <div className="space-y-6">
              <div className="card p-5 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-base font-bold">RAG Pipeline Evaluation Suite</h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Runs the 24-case reproducible benchmark (direct, multi-doc, no-answer, escalation, and prompt-injection tests).
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <select className="input py-2 text-xs w-32" value={evalMode} onChange={(e) => setEvalMode(e.target.value as 'hybrid' | 'dense' | 'bm25')}>
                    <option value="hybrid">Hybrid RRF</option>
                    <option value="dense">Dense Only</option>
                    <option value="bm25">BM25 Only</option>
                  </select>
                  <button type="button" onClick={handleRunEval} disabled={evalBusy} className="btn-primary">
                    <Play className="h-4 w-4" />
                    {evalBusy ? 'Running...' : 'Run Benchmark'}
                  </button>
                </div>
              </div>

              {evalRuns.length === 0 ? (
                <div className="card p-10 text-center text-sm text-slate-400">
                  No evaluation runs recorded yet. Click "Run Benchmark" to compute real metrics.
                </div>
              ) : (
                evalRuns.map((run) => (
                  <div key={run.id} className="card p-5 space-y-4">
                    <div className="flex items-center justify-between">
                      <div>
                        <h4 className="font-semibold text-sm">{run.run_name}</h4>
                        <p className="text-xs text-slate-400">
                          Mode: {run.mode} · {run.dataset_size} cases · {new Date(run.created_at).toLocaleString()}
                        </p>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
                      {Object.entries(run.metrics_json)
                        .filter(([k]) => k !== 'total_cases')
                        .map(([k, v]) => (
                          <div key={k} className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
                            <div className="text-[10px] uppercase tracking-wider text-slate-500">{k.replace(/_/g, ' ')}</div>
                            <div className="mt-1 text-lg font-bold text-slate-900 dark:text-white">
                              {(Number(v) * 100).toFixed(1)}%
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {tab === 'settings' && settings && (
            <form onSubmit={handleSaveSettings} className="card p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-slate-200 dark:border-slate-800">
                <div>
                  <h3 className="text-base font-bold">RAG &amp; Escalation Configuration</h3>
                  <p className="text-xs text-slate-500">
                    Active stack: <strong>{settings.active_llm_mode}</strong> · {settings.active_embedding_backend} · {settings.active_vector_store} · {settings.active_reranker_backend}
                  </p>
                </div>
                <span className="text-xs px-2.5 py-1 rounded-full bg-slate-100 dark:bg-slate-800">
                  Gemini Key: {settings.gemini_api_key_status.configured ? 'Configured' : 'Not configured (Demo Mode)'}
                </span>
              </div>

              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4 text-sm">
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">LLM Provider</span>
                  <select className="input" value={settings.llm_provider} onChange={(e) => setSettings({ ...settings, llm_provider: e.target.value })}>
                    <option value="gemini">Gemini (auto-fallback to Demo)</option>
                    <option value="demo">Demo Grounded Mode</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">Chunk Strategy</span>
                  <select className="input" value={settings.chunk_strategy} onChange={(e) => setSettings({ ...settings, chunk_strategy: e.target.value })}>
                    <option value="metadata_aware">Metadata Aware</option>
                    <option value="recursive">Recursive Character</option>
                    <option value="token_aware">Token Aware</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">Top-K Final</span>
                  <input type="number" className="input" min={1} max={15} value={settings.top_k_final} onChange={(e) => setSettings({ ...settings, top_k_final: Number(e.target.value) })} />
                </label>
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">Chunk Size</span>
                  <input type="number" className="input" min={150} max={2000} value={settings.chunk_size} onChange={(e) => setSettings({ ...settings, chunk_size: Number(e.target.value) })} />
                </label>
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">Chunk Overlap</span>
                  <input type="number" className="input" min={0} max={500} value={settings.chunk_overlap} onChange={(e) => setSettings({ ...settings, chunk_overlap: Number(e.target.value) })} />
                </label>
                <label className="space-y-1">
                  <span className="text-xs font-medium text-slate-500">Escalation Confidence Threshold</span>
                  <input type="number" step="0.05" min={0} max={1} className="input" value={settings.escalation_confidence_threshold} onChange={(e) => setSettings({ ...settings, escalation_confidence_threshold: Number(e.target.value) })} />
                </label>
              </div>

              <div className="flex flex-wrap gap-6 text-sm">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" checked={settings.auto_escalate_complaints} onChange={(e) => setSettings({ ...settings, auto_escalate_complaints: e.target.checked })} />
                  Auto-escalate urgent/negative complaints
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" checked={settings.auto_escalate_negative_feedback} onChange={(e) => setSettings({ ...settings, auto_escalate_negative_feedback: e.target.checked })} />
                  Auto-escalate thumbs-down feedback
                </label>
              </div>

              <div className="pt-2">
                <button type="submit" className="btn-primary">Save Settings</button>
              </div>
            </form>
          )}
        </div>
      </div>
    </AppShell>
  );
};
