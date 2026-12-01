import { useEffect, useMemo, useRef, useState } from 'react';

import EmptyState from './components/EmptyState';
import SessionPicker from './components/SessionPicker';
import { DotsIcon, PanelIcon } from './components/Icons';
import { sessionTitle } from '../../src/promptText';
import StatusGlyph, { GlyphKind } from './components/StatusGlyph';
import { buildReport, Verdict, VERDICT_TEXT } from './report';
import { computeChapters } from './chapters';
import { computeFileChanges, summarizeChanges } from './fileChanges';
import { useSessionFeed } from './useSessionFeed';
import { useInbox } from './useInbox';

/**
 * Lean sidebar: a glanceable status + launcher, NOT a squished copy of the
 * panel. It answers "is my agent OK, and what is it on?" at a glance — status,
 * the current chapter, a couple of counts, an anomaly badge, a live pause —
 * then hands off to the roomy Action Map for chapters, files, decisions, and
 * review. The panel auto-opens on first activity (traceback.autoOpenMap), so in
 * practice this stays a quiet status strip while the real work happens there.
 */
export default function SidebarApp() {
  const feed = useSessionFeed();
  useInbox(feed.sessions, feed.reviewed);
  const { sessions, archived, display, pinnedId } = feed;

  const traceNodes = display?.nodes ?? [];
  const hasData    = traceNodes.length > 0;
  const isLive     = display ? !display.stopped && !archived : false;
  const anomaly    = archived ? undefined : display?.anomaly;
  const isAnomalous = !!anomaly?.isAnomalous && anomaly.type !== 'stall';
  const realCount  = traceNodes.filter((n) => !n.toolName.startsWith('__')).length;

  const chapters = useMemo(() => computeChapters(traceNodes), [traceNodes]);
  const liveChapter = chapters[chapters.length - 1] ?? null;
  const chapterTitle = firstLine(liveChapter?.text) || (isLive ? 'Working…' : 'Session');

  const changes = useMemo(() => computeFileChanges(traceNodes), [traceNodes]);

  // The current request's report, in the same words as the panel.
  const report = useMemo(() => {
    if (!liveChapter) return null;
    const finalText = [...(display?.turnEnds ?? [])].reverse().find((e) => e.timestamp >= liveChapter.timestamp)?.text;
    return buildReport(liveChapter, { live: isLive, finalText, records: display?.anomalyHistory, ledger: display?.ledger });
  }, [liveChapter, display?.turnEnds, display?.anomalyHistory, display?.ledger, isLive]);
  const waiting = archived || !display ? [] : feed.approvals.filter((a) => a.sessionId === display.id);
  const changesSummary = summarizeChanges(changes);

  const statusLabel = archived ? 'Archived' : display?.paused ? 'Paused' : display?.awaitingInput && isLive ? 'Waiting for you' : isLive ? 'Working' : 'Done';
  const statusColor = display?.paused ? 'var(--tb-amber)'
    : archived ? 'var(--tb-purple, #a371f7)'
    : isLive ? 'var(--tb-green)' : 'var(--tb-text-dim)';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', width: '100vw', height: '100vh' }}>

      {/* ── Compact header ── */}
      <div style={{
        display: 'flex', alignItems: 'center', gap: 8,
        padding: '0 10px', height: 30,
        borderBottom: '1px solid var(--tb-border)',
        background: 'var(--tb-surface)',
        fontFamily: 'var(--tb-ui-font)',
        flexShrink: 0,
      }}>
        <div
          className={isLive && !display?.paused ? 'live-dot' : ''}
          style={{ width: 6, height: 6, borderRadius: '50%', flexShrink: 0, background: statusColor }}
        />
        <span
          title={display ? sessionTitle(display.nodes) ?? display.label : undefined}
          style={{
            fontSize: 12, fontWeight: 600,
            color: 'var(--tb-text)',
            overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', minWidth: 0,
          }}
        >
          {display?.label || 'TraceBack'}
        </span>
        <div style={{ flex: 1 }} />
        {hasData && <OverflowMenu feed={feed} />}
        <HeaderButton title="Open Action Map" onClick={feed.openFullPanel}><PanelIcon /></HeaderButton>
      </div>

      {sessions.length > 1 && (
        <SessionPicker
          sessions={sessions.map((s) => ({
            id: s.id, label: s.label, title: sessionTitle(s.nodes) ?? undefined, startedAt: s.startedAt,
            nodeCount: s.nodeCount, stopped: s.stopped,
            anomalous: !!s.anomaly?.isAnomalous && s.anomaly?.type !== 'stall',
          }))}
          displayId={display?.id ?? null}
          pinnedId={pinnedId}
          onSelect={feed.selectSession}
        />
      )}

      {/* ── Body: glance card + launcher ── */}
      <div style={{ flex: 1, minHeight: 0, overflowY: 'auto', padding: hasData ? 12 : 0 }}>
        {!hasData ? (
          <EmptyState />
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, fontFamily: 'var(--tb-ui-font)' }}>
            {/* status + project */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
              <span style={{ color: statusColor, fontWeight: 600, flexShrink: 0 }}>{statusLabel}</span>
              <span style={{ color: 'var(--tb-text-dim)' }}>in</span>
              <span style={{ color: 'var(--tb-text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {display?.label}
              </span>
            </div>

            {/* what the agent is working on: the latest prompt */}
            <div key={liveChapter?.id ?? ''} className="tb-enter" style={{
              fontSize: 13, color: 'var(--tb-text)', fontWeight: 500, lineHeight: 1.45,
              display: '-webkit-box', WebkitLineClamp: 3, WebkitBoxOrient: 'vertical', overflow: 'hidden',
              overflowWrap: 'anywhere',
            }}>
              {chapterTitle}
            </div>

            {/* key counts */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', fontSize: 12, color: 'var(--tb-text-muted)' }}>
              <span><b style={{ color: 'var(--tb-text)' }}>{realCount}</b> actions</span>
              {changes.length > 0 && (
                <span><b style={{ color: 'var(--tb-text)' }}>{changes.length}</b> files changed</span>
              )}
              {changesSummary && <span style={{ color: 'var(--tb-text-dim)' }}>{changesSummary}</span>}
            </div>

            {/* verdict for the current request */}
            {report && (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 13, fontWeight: 600, color: SIDEBAR_VERDICT_COLOR[report.verdict] }}>
                  <StatusGlyph kind={SIDEBAR_VERDICT_GLYPH[report.verdict]} size={14} />
                  {VERDICT_TEXT[report.verdict]}
                </div>
                <div style={{ fontSize: 12, color: 'var(--tb-text-muted)', marginTop: 3, paddingLeft: 21 }}>{report.headline}</div>
              </div>
            )}

            {/* a held call: answer it right here */}
            {waiting.map((a) => (
              <div key={a.id} style={{ padding: '9px 10px', borderRadius: 6, background: 'var(--tb-hover)' }}>
                <div style={{ display: 'flex', gap: 7, fontSize: 12.5, color: 'var(--tb-text)', lineHeight: 1.4 }}>
                  <StatusGlyph kind="ask" size={13} /> Wants to {a.what}
                </div>
                <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                  <button className="tb-btn is-primary" onClick={() => feed.resolveApproval(a.id, 'allow')}>Approve</button>
                  <button className="tb-btn" onClick={() => feed.resolveApproval(a.id, 'deny')}>Deny</button>
                </div>
              </div>
            ))}

            {/* the most important thing to look at */}
            {report && report.items.length > 0 && (
              <button
                className="tb-row"
                onClick={feed.openFullPanel}
                title="Open the review"
                style={{
                  display: 'flex', alignItems: 'flex-start', gap: 8, textAlign: 'left',
                  padding: '8px 10px', borderRadius: 6, border: 'none', cursor: 'pointer',
                  background: 'var(--tb-hover)', fontFamily: 'var(--tb-ui-font)',
                }}
              >
                <StatusGlyph kind={report.items[0].level === 'fix' ? 'fail' : 'warn'} size={13} />
                <span style={{ fontSize: 12.5, color: 'var(--tb-text)', lineHeight: 1.4 }}>
                  {report.items[0].title}
                  {report.items.length > 1 && <span style={{ color: 'var(--tb-text-dim)' }}> · +{report.items.length - 1} more</span>}
                </span>
              </button>
            )}

            {/* live trouble right now */}
            {isAnomalous && (
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: 7, fontSize: 12.5, color: 'var(--tb-red)', lineHeight: 1.4 }}>
                <StatusGlyph kind="fail" size={13} />
                <span>{anomaly?.title ?? 'Looks stuck'}</span>
              </div>
            )}

            {/* live control: freeze without leaving the sidebar */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 2 }}>
              <button className="tb-btn is-primary" onClick={feed.openFullPanel} style={{ justifyContent: 'center', height: 32 }}>
                Open TraceBack
              </button>
              {isLive && !archived && (
                <button
                  className={`tb-btn${display?.paused ? '' : ' is-warn'}`}
                  onClick={feed.pauseToggle}
                  style={{ justifyContent: 'center', height: 30, border: '1px solid var(--tb-border-2)' }}
                >
                  {display?.paused ? 'Resume agent' : 'Pause agent'}
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/** First non-empty line of a prompt, trimmed and length-capped for a chip. */
function firstLine(text?: string): string {
  if (!text) return '';
  const line = text.split('\n').map((l) => l.trim()).find(Boolean) ?? '';
  return line.length > 240 ? line.slice(0, 239).trimEnd() + "…" : line;
}

function HeaderButton({ children, title, onClick }: {
  children: React.ReactNode; title: string; onClick: () => void;
}) {
  const [hovered, setHovered] = useState(false);
  return (
    <button
      title={title}
      onClick={onClick}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      style={{
        background: hovered ? 'var(--tb-surface-2)' : 'none',
        border: 'none',
        borderRadius: 3,
        color: hovered ? 'var(--tb-text)' : 'var(--tb-text-muted)',
        fontSize: 13,
        padding: '2px 5px',
        cursor: 'pointer',
        flexShrink: 0,
        lineHeight: 1,
      }}
    >
      {children}
    </button>
  );
}

/** ⋯ dropdown holding the export + clear actions in the compact sidebar. */
function OverflowMenu({ feed }: { feed: ReturnType<typeof useSessionFeed> }) {
  const [open, setOpen] = useState(false);
  const [confirmingClear, setConfirmingClear] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onDocClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false);
        setConfirmingClear(false);
      }
    }
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [open]);

  function item(label: string, action: () => void, danger = false) {
    return (
      <div
        onClick={() => { action(); setOpen(false); }}
        style={{
          padding: '5px 12px',
          fontSize: 12,
          color: danger ? '#f85149' : 'var(--tb-text)',
          cursor: 'pointer',
          whiteSpace: 'nowrap',
        }}
        onMouseEnter={(e) => { e.currentTarget.style.background = 'var(--tb-surface-2)'; }}
        onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
      >
        {label}
      </div>
    );
  }

  return (
    <div ref={ref} style={{ position: 'relative', flexShrink: 0 }}>
      <HeaderButton title="More actions" onClick={() => setOpen((v) => !v)}><DotsIcon /></HeaderButton>
      {open && (
        <div style={{
          position: 'absolute', right: 0, top: 22,
          background: 'var(--tb-surface)',
          border: '1px solid var(--tb-border-2)',
          borderRadius: 5,
          boxShadow: '0 6px 20px rgba(0,0,0,0.5)',
          zIndex: 100,
          padding: '4px 0',
          animation: 'tbPop var(--tb-dur-1) var(--tb-ease) both', transformOrigin: 'top right',
        }}>
          {item('Export PNG', feed.exportPng)}
          {item('Export HTML', feed.exportHtml)}
          {item('Export JSON', feed.exportJson)}
          {item('Copy MD report', feed.copyReport)}
          <div style={{ height: 1, background: 'var(--tb-border)', margin: '4px 0' }} />
          {confirmingClear
            ? item('✕ Confirm clear?', () => { feed.clear(); setConfirmingClear(false); }, true)
            : (
              <div
                onClick={() => setConfirmingClear(true)}
                style={{
                  padding: '5px 12px', fontSize: 12,
                  color: '#f85149', cursor: 'pointer', whiteSpace: 'nowrap',
                }}
                onMouseEnter={(e) => { e.currentTarget.style.background = 'var(--tb-surface-2)'; }}
                onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
              >
                Clear session…
              </div>
            )}
        </div>
      )}
    </div>
  );
}

const SIDEBAR_VERDICT_GLYPH: Record<Verdict, GlyphKind> = {
  working: 'working', good: 'pass', check: 'warn', fix: 'fail', answered: 'neutral', empty: 'skip',
};
const SIDEBAR_VERDICT_COLOR: Record<Verdict, string> = {
  working: 'var(--tb-blue)', good: 'var(--tb-green)', check: 'var(--tb-amber)', fix: 'var(--tb-red)', answered: 'var(--tb-text)', empty: 'var(--tb-text-muted)',
};
