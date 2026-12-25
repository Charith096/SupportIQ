import React, { useState } from 'react';
import { ChevronDown, ChevronUp, FileText } from 'lucide-react';
import type { Citation } from '../types';

export const CitationCards: React.FC<{ citations: Citation[] }> = ({ citations }) => {
  const [openIdx, setOpenIdx] = useState<string | null>(null);
  if (!citations || citations.length === 0) return null;

  return (
    <div className="mt-3 pt-3 border-t border-slate-200/70 dark:border-slate-700/70 space-y-2">
      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
        Sources ({citations.length})
      </div>
      <div className="grid gap-1.5">
        {citations.map((c, idx) => {
          const key = `${c.chunk_id}-${idx}`;
          const expanded = openIdx === key;
          const pct = Math.round(Math.max(0, Math.min(1, c.score || 0)) * 100);
          return (
            <div
              key={key}
              className="rounded-xl border border-slate-200/80 dark:border-slate-700/80 bg-slate-50/80 dark:bg-slate-800/50 overflow-hidden"
            >
              <button
                type="button"
                onClick={() => setOpenIdx(expanded ? null : key)}
                className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left text-xs hover:bg-slate-100/80 dark:hover:bg-slate-800 transition"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-brand-100 dark:bg-brand-900/40 text-brand-700 dark:text-brand-200 font-semibold text-[11px]">
                    {c.index ?? idx + 1}
                  </span>
                  <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  <span className="font-medium text-slate-800 dark:text-slate-100 truncate">
                    {c.document_name}
                  </span>
                  {c.section_heading && (
                    <span className="hidden sm:inline text-slate-500 dark:text-slate-400 truncate">
                      · {c.section_heading}
                    </span>
                  )}
                  {c.page_number ? (
                    <span className="text-slate-400 shrink-0">p.{c.page_number}</span>
                  ) : null}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
                    {pct}% match
                  </span>
                  {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                </div>
              </button>
              {expanded && (
                <div className="px-3 pb-2.5 pt-1 text-xs text-slate-600 dark:text-slate-300 border-t border-slate-200/60 dark:border-slate-700/60 leading-relaxed">
                  <p className="italic">"{c.excerpt}"</p>
                  <div className="mt-1.5 text-[11px] text-slate-400">
                    Document v{c.version} · Relevance score {c.score.toFixed(3)}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
