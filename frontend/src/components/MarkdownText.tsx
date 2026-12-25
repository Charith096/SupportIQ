import React from 'react';

function renderInline(line: string): React.ReactNode[] {
  const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith('**') && tok.endsWith('**')) {
      return (
        <strong key={i} className="font-semibold text-slate-900 dark:text-white">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    if (tok.startsWith('`') && tok.endsWith('`')) {
      return (
        <code
          key={i}
          className="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-700/70 font-mono text-[12px]"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (/^\[\d+\]$/.test(tok)) {
      return (
        <span
          key={i}
          className="inline-flex items-center justify-center px-1.5 py-0.2 mx-0.5 rounded bg-brand-100 dark:bg-brand-900/50 text-brand-700 dark:text-brand-200 text-[11px] font-semibold align-baseline"
        >
          {tok}
        </span>
      );
    }
    return <React.Fragment key={i}>{tok}</React.Fragment>;
  });
}

export const MarkdownText: React.FC<{ text: string }> = ({ text }) => {
  const lines = (text || '').split('\n');
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (key: string) => {
    if (listItems.length > 0) {
      blocks.push(
        <ul key={key} className="list-disc pl-5 space-y-1 my-1.5">
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>,
      );
      listItems = [];
    }
  };

  lines.forEach((raw, idx) => {
    const trimmed = raw.trim();
    if (trimmed === '---') {
      flushList(`ul-${idx}`);
      blocks.push(<hr key={`hr-${idx}`} className="my-2.5 border-slate-200 dark:border-slate-700" />);
    } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      listItems.push(trimmed.slice(2));
    } else if (trimmed === '') {
      flushList(`ul-${idx}`);
    } else {
      flushList(`ul-${idx}`);
      blocks.push(
        <p key={`p-${idx}`} className="my-1 leading-relaxed">
          {renderInline(trimmed)}
        </p>,
      );
    }
  });
  flushList('ul-end');

  return <div className="text-sm leading-relaxed space-y-0.5">{blocks}</div>;
};
