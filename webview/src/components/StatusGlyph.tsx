/**
 * One small status vocabulary for the whole UI (Linear/GitHub style): a
 * circle that is checked, crossed, flagged, dashed, spinning or dotted.
 * Color only says state; shape says it too, so it reads without color.
 */
export type GlyphKind = 'pass' | 'fail' | 'warn' | 'skip' | 'working' | 'neutral' | 'reviewed' | 'ask';

const COLOR: Record<GlyphKind, string> = {
  pass: 'var(--tb-green)', fail: 'var(--tb-red)', warn: 'var(--tb-amber)', skip: 'var(--tb-text-dim)',
  working: 'var(--tb-blue)', neutral: 'var(--tb-text-muted)', reviewed: 'var(--tb-text-muted)', ask: 'var(--tb-blue)',
};

export default function StatusGlyph({ kind, size = 14, title }: { kind: GlyphKind; size?: number; title?: string }) {
  const c = COLOR[kind];
  const common = { width: size, height: size, viewBox: '0 0 16 16', fill: 'none', style: { flexShrink: 0, display: 'block', color: c } } as const;
  const ring = <circle cx="8" cy="8" r="6.25" stroke="currentColor" strokeWidth="1.5" />;
  return (
    <span title={title} className={kind === 'working' ? 'tb-glyph-spin' : undefined} style={{ display: 'inline-flex' }}>
      {kind === 'pass' && (
        <svg {...common}>{ring}<path d="M5.4 8.2l1.8 1.8 3.5-3.7" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
      )}
      {kind === 'fail' && (
        <svg {...common}><circle cx="8" cy="8" r="7" fill="currentColor" /><path d="M5.8 5.8l4.4 4.4M10.2 5.8l-4.4 4.4" stroke="var(--tb-bg)" strokeWidth="1.6" strokeLinecap="round" /></svg>
      )}
      {kind === 'warn' && (
        <svg {...common}>{ring}<path d="M8 4.9v3.6" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /><circle cx="8" cy="10.9" r="0.95" fill="currentColor" /></svg>
      )}
      {kind === 'skip' && (
        <svg {...common}><circle cx="8" cy="8" r="6.25" stroke="currentColor" strokeWidth="1.4" strokeDasharray="2.2 2.2" /></svg>
      )}
      {kind === 'working' && (
        <svg {...common}><circle cx="8" cy="8" r="6.25" stroke="currentColor" strokeOpacity="0.25" strokeWidth="1.5" /><path d="M8 1.75a6.25 6.25 0 0 1 6.25 6.25" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>
      )}
      {kind === 'neutral' && (
        <svg {...common}>{ring}<circle cx="8" cy="8" r="2" fill="currentColor" /></svg>
      )}
      {kind === 'reviewed' && (
        <svg {...common}><circle cx="8" cy="8" r="7" fill="currentColor" fillOpacity="0.22" /><path d="M5.2 8.2l1.9 1.9 3.7-3.9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
      )}
      {kind === 'ask' && (
        <svg {...common}>{ring}<path d="M6.3 6.4a1.8 1.8 0 1 1 2.4 1.7c-.5.2-.7.6-.7 1.1v.3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /><circle cx="8" cy="11.4" r="0.9" fill="currentColor" /></svg>
      )}
    </span>
  );
}
