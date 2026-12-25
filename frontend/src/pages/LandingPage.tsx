import React from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BarChart3,
  Bot,
  FileSearch,
  Headphones,
  Moon,
  ShieldCheck,
  Sun,
  Wrench,
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { useAuth } from '../context/AuthContext';

const FEATURES = [
  {
    icon: FileSearch,
    title: 'Hybrid RAG Pipeline',
    desc: 'Combines semantic vector search, BM25 keyword retrieval, Reciprocal Rank Fusion, and cross-encoder reranking with verified source citations.',
  },
  {
    icon: Wrench,
    title: 'Validated Tool Calling',
    desc: 'Pydantic-typed, permission-aware tools for order tracking, return eligibility, catalog lookup, and support tickets with full audit logs.',
  },
  {
    icon: Headphones,
    title: 'Smart Human Escalation',
    desc: 'Detects low confidence, repeated unanswered turns, negative feedback, or urgent complaints — queueing context-rich tickets honestly.',
  },
  {
    icon: ShieldCheck,
    title: 'Multi-Tenant Security',
    desc: 'JWT + Argon2 auth, strict RBAC, SQL & vector tenant isolation, internal vs. public visibility filtering, and prompt-injection defense.',
  },
  {
    icon: BarChart3,
    title: 'Executive Analytics',
    desc: 'Real-time KPI tracking for AI resolution rate, escalation rate, intents, unanswered questions, CSAT, and reproducible RAG evaluation.',
  },
  {
    icon: Bot,
    title: 'Intent-Aware Memory',
    desc: '13-intent classification, entity extraction, contextual query rewriting, token-budgeted rolling windows, and conversation summaries.',
  },
];

export const LandingPage: React.FC = () => {
  const { theme, toggleTheme } = useTheme();
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950">
      <header className="max-w-7xl mx-auto px-6 h-20 flex items-center justify-between">
        <div className="flex items-center gap-2.5 font-bold text-slate-900 dark:text-white text-xl">
          <span className="h-9 w-9 rounded-xl bg-brand-600 text-white flex items-center justify-center">
            <Bot className="h-5 w-5" />
          </span>
          SupportIQ
        </div>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={toggleTheme}
            className="h-9 w-9 rounded-xl border border-slate-200 dark:border-slate-700 flex items-center justify-center text-slate-600 dark:text-slate-300"
            aria-label="Toggle theme"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
          <Link to={user ? '/chat' : '/login'} className="btn-primary">
            {user ? 'Open Workspace' : 'Sign In'}
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
      </header>

      <section className="max-w-7xl mx-auto px-6 pt-12 pb-20 text-center">
        <div className="inline-flex items-center gap-2 rounded-full bg-brand-50 dark:bg-brand-900/30 border border-brand-200 dark:border-brand-800 px-3.5 py-1 text-xs font-medium text-brand-700 dark:text-brand-200 mb-6">
          NovaTech Electronics Demo Environment · Fictional Data
        </div>
        <h1 className="text-4xl sm:text-6xl font-extrabold tracking-tight text-slate-900 dark:text-white max-w-4xl mx-auto leading-[1.1]">
          AI Customer Support Built on{' '}
          <span className="text-brand-600 dark:text-brand-400">Grounded RAG</span> &amp; Trust
        </h1>
        <p className="mt-6 text-lg text-slate-600 dark:text-slate-300 max-w-2xl mx-auto leading-relaxed">
          Automate product, shipping, billing, and troubleshooting queries with source-cited answers,
          validated business actions, and seamless human escalation when confidence drops.
        </p>
        <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
          <Link to={user ? '/chat' : '/login'} className="btn-primary px-6 py-3 text-base">
            Try Customer Chat
            <ArrowRight className="h-4 w-4" />
          </Link>
          <Link to="/login" className="btn-secondary px-6 py-3 text-base">
            Explore Admin &amp; Agent Inbox
          </Link>
        </div>

        <div className="mt-16 grid sm:grid-cols-2 lg:grid-cols-3 gap-6 text-left">
          {FEATURES.map(({ icon: Icon, title, desc }) => (
            <div key={title} className="card p-6 hover:border-brand-300 dark:hover:border-brand-700 transition">
              <div className="h-11 w-11 rounded-xl bg-brand-50 dark:bg-brand-900/30 text-brand-600 dark:text-brand-300 flex items-center justify-center mb-4">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-white">{title}</h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-400 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
