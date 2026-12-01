import { useEffect, useMemo, useRef, useState } from 'react';

import EmptyState from './components/EmptyState';
import PromptList from './components/PromptList';
import TaskReport from './components/TaskReport';
import StatusGlyph, { GlyphKind } from './components/StatusGlyph';
import { buildReport, Verdict, VERDICT_TEXT } from './report';
import ReviewPanel from './components/ReviewPanel';
import RulesView from './components/RulesView';
import Collapse from './components/Collapse';
import { PauseIcon, PlayIcon } from './components/Icons';
import { sessionTitle, shortId } from '../../src/promptText';
import { anomaliesFor, computeChapters } from './chapters';
import { useSessionFeed, FullSessionData, ArchivedMeta } from './useSessionFeed';
import { useInbox } from './useInbox';

/**
 * Full editor panel — a single prompt-chapter view: prompts on the left, the
 * focused prompt's tasks + action cards in the middle, and the
 * Anomalies/Files/Guards tabs on the right. There is no other view.
 */
export default function PanelApp() {
  const feed = useSessionFeed();
  useInbox(feed.sessions, feed.reviewed);
  const {
    sessions, history, archived, display,
    timelineRef, scrollRef, handleScroll,
  } = feed;

  const traceNodes = display?.nodes ?? [];
  const hasData    = traceNodes.length > 0;
  const isLive     = display ? !display.stopped && !archived : false;
  const anomaly    = archived ? undefined : display?.anomaly;
  const records    = display?.anomalyHistory ?? [];

  // ── Replay: step through the session as it happened ──
  // A cursor over the real (non-thinking) nodes; every derived view below is
  // computed from the sliced list, so the whole UI time-travels together.
  const replayNodes = useMemo(
    () => traceNodes.filter((n) => n.toolName !== '__thinking__'),
    [traceNodes],
  );
  const [replayCursor, setReplayCursor] = useState<number | null>(null);
  useEffect(() => setReplayCursor(null), [display?.id]);
  const replayActive = replayCursor !== null && !isLive;
  const effectiveNodes = replayActive
    ? replayNodes.slice(0, replayCursor)
    : traceNodes;

  // ── Prompt chapters ──
  const chapters = useMemo(() => computeChapters(effectiveNodes), [effectiveNodes]);
  const anomalyCounts = useMemo(() => {
    const map = new Map<number, number>();
    for (const c of chapters) map.set(c.index, anomaliesFor(c, records).length);
    return map;
  }, [chapters, records]);

  // Focused chapter: user-picked, else follow the latest prompt.
  const [pickedChapter, setPickedChapter] = useState<number | null>(null);
  useEffect(() => setPickedChapter(null), [display?.id]); // reset per session

  // Net-change review mode: replaces the chapter body in the main column.
  const [reviewOpen, setReviewOpen] = useState(false);
  useEffect(() => setReviewOpen(false), [display?.id]);
  const hasEdits = useMemo(
    () => traceNodes.some((n) =>
      ['Edit', 'Write', 'MultiEdit', 'NotebookEdit', 'FileWrite'].includes(n.toolName)),
    [traceNodes],
  );
  function openReview() {
    feed.requestReview();
    setReviewOpen(true);
  }
  const selectedIndex =
    replayActive ? chapters.length   // replay always follows the moving edge
    : pickedChapter !== null && pickedChapter <= chapters.length
      ? pickedChapter
      : chapters.length;
  const selectedChapter = chapters.find((c) => c.index === selectedIndex) ?? null;

  // The agent's closing message per request — used only to check its claims.
  const turnEnds = display?.turnEnds;
  const turnEndOf = useMemo(() => (c: { timestamp: number; endTimestamp: number }) => {
    const end = c.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : c.endTimestamp;
    return [...(turnEnds ?? [])].reverse().find((e) => e.timestamp >= c.timestamp && e.timestamp <= end);
  }, [turnEnds]);
  const finalTextOf = (c: { timestamp: number; endTimestamp: number }) => turnEndOf(c)?.text;
  // Files whose first change this session happened in the selected request (safe to restore whole).
  const firstTouch = useMemo(() => {
    const seen = new Set<string>();
    const mine = new Set<string>();
    for (const c of chapters) {
      for (const n of c.nodes) {
        const items = n.isBatch && n.batchItems ? n.batchItems : [n];
        for (const it of items) {
          const fp = it.toolInput?.file_path ?? it.toolInput?.path;
          if (typeof fp !== 'string' || !/^(?:Edit|MultiEdit|Write|FileWrite|NotebookEdit)$/.test(n.toolName) || seen.has(fp)) continue;
          seen.add(fp);
          if (c.index === selectedIndex) mine.add(fp);
        }
      }
    }
    return mine;
  }, [chapters, selectedIndex]);
  // One verdict per request for the rail: the boss scans these first.
  const verdicts = useMemo(() => {
    const map = new Map<number, Verdict>();
    for (const c of chapters) {
      const live = isLive && c.index === chapters.length;
      map.set(c.index, buildReport(c, { live, finalText: finalTextOf(c), records, ledger: display?.ledger }).verdict);
    }
    return map;
  }, [chapters, isLive, turnEndOf, records, display?.ledger]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Replay transport ──
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [replaySpeed, setReplaySpeed]     = useState(1);
  useEffect(() => {
    if (!replayActive || !replayPlaying) return;
    const t = setInterval(() => {
      setReplayCursor((c) => {
        if (c === null || c >= replayNodes.length) { setReplayPlaying(false); return c; }
        return c + 1;
      });
    }, 900 / replaySpeed);
    return () => clearInterval(t);
  }, [replayActive, replayPlaying, replaySpeed, replayNodes.length]);

  useEffect(() => {
    if (!replayActive) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === 'ArrowRight') setReplayCursor((c) => Math.min((c ?? 0) + 1, replayNodes.length));
      if (e.key === 'ArrowLeft')  setReplayCursor((c) => Math.max((c ?? 1) - 1, 1));
      if (e.key === 'Escape')     setReplayCursor(null);
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [replayActive, replayNodes.length]);

  function toggleReplay() {
    setReviewOpen(false);
    setReplayPlaying(false);
    setReplayCursor((c) => (c === null ? Math.min(1, replayNodes.length) : null));
  }

  // j / k: next / previous request (never while typing).
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement | null;
      if (e.metaKey || e.ctrlKey || e.altKey || (t && /^(?:INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      if (e.key !== 'j' && e.key !== 'k') return;
      if (!chapters.length) return;
      const next = Math.max(1, Math.min(chapters.length, selectedIndex + (e.key === 'j' ? 1 : -1)));
      setGuardsOpen(false); setReviewOpen(false);
      setPickedChapter(next === chapters.length ? null : next);
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [chapters.length, selectedIndex]);

  // Guards is a view of its own now (top bar), not a rail beside every session.
  const [guardsOpen, setGuardsOpen]     = useState(false);
  const [redirectOpen, setRedirectOpen] = useState(false);
  useEffect(() => { if (!isLive) setRedirectOpen(false); }, [isLive]);

  // Archived metas whose session isn't currently live (avoid double listing)
  const liveIds     = new Set(sessions.map((s) => s.id));
  const pastEntries = history.filter((h) => !liveIds.has(h.id));
  // History stays folded while something is live — it's reference, not focus.
  const [historyOpen, setHistoryOpen] = useState(sessions.length === 0);

  const title = display ? sessionTitle(display.nodes) : null;
  const canSteer = isLive && !archived;

  // Files other live agents are editing — feeds the collision signal.
  const otherSessionEdits = useMemo(() => {
    if (!display || archived) return [];
    const out: { path: string; who: string; timestamp: number }[] = [];
    for (const s of sessions) {
      if (s.id === display.id) continue;
      const who = sessionTitle(s.nodes) ?? s.label;
      for (const n of s.nodes) {
        const items = n.isBatch && n.batchItems ? n.batchItems : [n];
        for (const it of items) {
          const p = it.toolInput?.file_path ?? it.toolInput?.path;
          if (typeof p === 'string' && /^(?:Edit|Write|MultiEdit|NotebookEdit|FileWrite)$/.test(n.toolName)) {
            out.push({ path: p, who, timestamp: n.timestamp });
          }
        }
      }
    }
    return out;
  }, [sessions, display, archived]);

  return (
    <div style={{
      display: 'flex', width: '100vw', height: '100vh',
      fontFamily: 'var(--tb-ui-font)',
    }}>
      {/* ── Left rail: who, which prompt, past sessions ── */}
      <div className="tb-rail" style={{
        flexShrink: 0,
        borderRight: '1px solid var(--tb-border)',
        background: 'var(--tb-surface)',
        display: 'flex', flexDirection: 'column',
        minHeight: 0,
      }}>
        <div
          title={display?.label}
          style={{
            height: BAR_H, flexShrink: 0,
            padding: '0 16px',
            borderBottom: '1px solid var(--tb-border)',
            display: 'flex', alignItems: 'center', gap: 9,
          }}
        >
          <div
            className={isLive && !display?.paused ? 'live-dot' : ''}
            style={{
              width: 7, height: 7, borderRadius: '50%', flexShrink: 0,
              background: isLive ? (display?.paused ? 'var(--tb-amber)' : 'var(--tb-green)') : 'var(--tb-text-dim)',
              transition: 'background var(--tb-dur-2) ease',
            }}
          />
          <span style={{
            fontSize: 13, fontWeight: 600, color: 'var(--tb-text)',
            overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
          }}>
            {display?.label || 'TraceBack'}
          </span>
        </div>

        <div style={{ flex: 1, minHeight: 0, overflowY: 'auto', paddingBottom: 12 }}>
          {feed.approvals.length > 0 && (
            <>
              <RailLabel count={feed.approvals.length}>Waiting for you</RailLabel>
              <div style={{ padding: '0 8px 4px' }}>
                {feed.approvals.map((a) => (
                  <div key={a.id} className="tb-row tb-rise" onClick={() => { feed.selectSession(a.sessionId); setGuardsOpen(false); setReviewOpen(false); setPickedChapter(null); }}
                    style={{ display: 'flex', gap: 9, padding: '8px 10px', borderRadius: 6, cursor: 'pointer' }}>
                    <span style={{ marginTop: 1 }}><StatusGlyph kind="ask" size={13} /></span>
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: 13, color: 'var(--tb-text)', lineHeight: 1.4 }}>Wants to {a.what}</div>
                      <div style={{ fontSize: 11.5, color: 'var(--tb-text-dim)', marginTop: 1 }}>{a.cwd?.split('/').filter(Boolean).pop() ?? 'agent'} · {a.rule}</div>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          {sessions.length > 0 && (
            <>
              <RailLabel>Agents</RailLabel>
              {sessions.map((s) => (
                <SessionRailCard
                  key={s.id}
                  session={s}
                  active={!archived && s.id === display?.id}
                  reviewed={feed.reviewed}
                  waiting={feed.approvals.filter((a) => a.sessionId === s.id).length}
                  onClick={() => feed.selectSession(s.id)}
                />
              ))}
            </>
          )}

          {hasData && chapters.length > 0 && (
            <>
              <RailLabel>Prompts</RailLabel>
              <PromptList
                chapters={chapters}
                selectedIndex={selectedIndex}
                isLive={isLive}
                anomalyCounts={anomalyCounts}
                verdicts={verdicts}
                reviewed={new Set(chapters.filter((c) => display && feed.reviewed.has(`${display.id}:${c.id}`)).map((c) => c.index))}
                onSelect={(i) => { setGuardsOpen(false); setReviewOpen(false); setPickedChapter(i === chapters.length ? null : i); }}
              />
            </>
          )}

          {pastEntries.length > 0 && (
            <>
              <RailLabel
                count={pastEntries.length}
                open={historyOpen}
                onToggle={() => setHistoryOpen((v) => !v)}
              >
                History
              </RailLabel>
              <Collapse open={historyOpen}>
                {pastEntries.map((h) => (
                  <HistoryRailCard
                    key={h.id}
                    meta={h}
                    active={archived?.id === h.id}
                    onClick={() => feed.selectArchived(h.id)}
                  />
                ))}
              </Collapse>
            </>
          )}

        </div>
      </div>

      {/* ── Main column ── */}
      <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
        {/* One bar for every action: steer the agent on the left, review and
            share on the right. */}
        <div className="tb-topbar" style={{
          display: 'flex', alignItems: 'center', gap: 4,
          padding: '0 10px 0 16px', height: BAR_H,
          borderBottom: '1px solid var(--tb-border)',
          flexShrink: 0,
        }}>
          <span
            title={display ? `${title ?? 'Untitled session'}\nSession ${display.id}` : undefined}
            style={{
              fontSize: 13, color: 'var(--tb-text)', marginRight: 6,
              overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
              minWidth: 90, flex: '0 1 auto',
            }}
          >
            {display ? (title ?? 'Untitled session') : ''}
          </span>
          {display && (
            <span style={{
              fontSize: 11.5, fontFamily: 'var(--tb-mono-font)', color: 'var(--tb-text-dim)',
              marginRight: 8, flexShrink: 0,
            }}>
              {shortId(display.id)}
            </span>
          )}
          {archived && (
            <span style={{
              fontSize: 11, color: 'var(--tb-text-muted)',
              border: '1px solid var(--tb-border-2)',
              borderRadius: 4, padding: '2px 6px', marginRight: 6,
            }}>
              Archived
            </span>
          )}

          {canSteer && (
            <>
              <button
                className={`tb-btn${display?.paused ? ' is-warn' : ''}`}
                aria-pressed={!!display?.paused}
                title={display?.paused ? 'Let the agent continue' : 'Hold the agent before its next tool call'}
                onClick={feed.pauseToggle}
              >
                {display?.paused ? <PlayIcon size={12} /> : <PauseIcon size={12} />}
                {display?.paused ? 'Resume' : 'Pause'}
              </button>
              <button
                className="tb-btn"
                aria-pressed={redirectOpen}
                title="Send the agent a correction"
                onClick={() => setRedirectOpen((v) => !v)}
              >
                <span style={{ fontSize: 13, lineHeight: 1 }}>↵</span>
                Redirect
              </button>
            </>
          )}

          <div style={{ flex: 1 }} />

          {hasData && hasEdits && !replayActive && (
            <button
              className="tb-btn"
              aria-pressed={reviewOpen}
              title="Net effect of this session: baseline → now diff per file, with reasoning"
              onClick={() => { setGuardsOpen(false); if (reviewOpen) setReviewOpen(false); else openReview(); }}
            >
              {reviewOpen ? 'Back to timeline' : 'Review changes'}
            </button>
          )}
          {hasData && !isLive && (
            <button
              className="tb-btn"
              aria-pressed={replayActive}
              title="Step through the session as it happened (←/→ keys)"
              onClick={toggleReplay}
            >
              {replayActive ? 'Exit replay' : 'Replay'}
            </button>
          )}
          {hasData && (
            <ExportMenu
              onJson={feed.exportJson}
              onMarkdown={feed.copyReport}
              onPr={feed.copyPrDescription}
              onHtml={feed.exportHtml}
              onPng={feed.exportPng}
            />
          )}
          {hasData && !archived && <ClearPanelButton onClear={feed.clear} />}
          <button
            className="tb-btn"
            aria-pressed={guardsOpen}
            title="What agents may do: ask first, never allowed, before saying done"
            onClick={() => { setReviewOpen(false); setGuardsOpen((v) => !v); }}
          >
            Rules
          </button>
        </div>

        {canSteer && (
          <Collapse open={redirectOpen}>
            <RedirectBar
              onSend={(msg) => { feed.redirect(msg); setRedirectOpen(false); }}
              onCancel={() => setRedirectOpen(false)}
            />
          </Collapse>
        )}

        <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
          {!guardsOpen && hasData && !reviewOpen && selectedChapter && display ? (
            // The report owns the whole area: two panes that scroll on their own.
            <div key={`${display.id}:${selectedChapter.id}`} className="tb-enter" style={{ flex: 1, minWidth: 0, minHeight: 0 }}>
              <TaskReport
                chapter={selectedChapter}
                sessionId={display.id}
                live={isLive && selectedIndex === chapters.length}
                finalText={finalTextOf(selectedChapter)}
                usage={turnEndOf(selectedChapter)?.usage}
                otherSessionEdits={otherSessionEdits.filter((e) => e.timestamp >= selectedChapter.timestamp && e.timestamp <= (selectedChapter.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : selectedChapter.endTimestamp))}
                records={records}
                ledger={display.ledger ?? []}
                multiAgent={sessions.length > 1}
                clickable={!archived}
                alert={selectedIndex === chapters.length ? anomaly : undefined}
                paused={display.paused ?? false}
                onPauseToggle={archived ? undefined : feed.pauseToggle}
                approvals={archived ? [] : feed.approvals.filter((a) => a.sessionId === display.id)}
                onResolve={feed.resolveApproval}
                reviewed={feed.reviewed.has(`${display.id}:${selectedChapter.id}`)}
                onReviewed={(v) => feed.markReviewed(`${display.id}:${selectedChapter.id}`, v)}
                firstTouch={firstTouch}
                onRevert={archived ? undefined : (edits) => feed.revertRequest(selectedChapter.text.slice(0, 80), display.id, edits)}
                footer={replayActive ? (
                  <ReplayBar
                    cursor={replayCursor ?? 0}
                    total={replayNodes.length}
                    playing={replayPlaying}
                    speed={replaySpeed}
                    currentLabel={replayCursor ? `${replayNodes[replayCursor - 1]?.toolName ?? ''} — ${replayNodes[replayCursor - 1]?.label ?? ''}` : ''}
                    onStep={(d) => setReplayCursor((c) => Math.max(1, Math.min((c ?? 1) + d, replayNodes.length)))}
                    onJump={(to) => setReplayCursor(Math.max(1, Math.min(to, replayNodes.length)))}
                    onPlayToggle={() => setReplayPlaying((v) => !v)}
                    onSpeed={() => setReplaySpeed((s) => (s === 4 ? 1 : s * 2))}
                  />
                ) : undefined}
              />
            </div>
          ) : (
            <div ref={scrollRef} onScroll={handleScroll} style={{ position: 'relative', flex: 1, minWidth: 0, overflowY: 'auto' }}>
              {guardsOpen ? (
                <div key="rules" className="tb-enter">
                  <RulesView
                    guards={feed.guards}
                    onSetGuard={feed.setGuard}
                    onAddGuard={feed.addGuard}
                    onRemoveGuard={feed.removeGuard}
                    onSetAskFirst={feed.setAskFirst}
                    onSetVerifyGate={feed.setVerifyGate}
                  />
                </div>
              ) : !hasData ? (
                <EmptyState />
              ) : (
                <div ref={timelineRef} style={{ maxWidth: 1100 }}>
                  {reviewOpen && (
                    <div key="review" className="tb-enter">
                      <ReviewPanel files={feed.reviewFiles} nodes={traceNodes} clickable={!archived} onClose={() => setReviewOpen(false)} />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const BAR_H = 44;

// ── Rail pieces ─────────────────────────────────────────────────────────────

function RailLabel({ children, count, open, onToggle }: {
  children: React.ReactNode; count?: number; open?: boolean; onToggle?: () => void;
}) {
  const style: React.CSSProperties = {
    display: 'flex', alignItems: 'center', gap: 6, width: '100%',
    padding: '14px 16px 6px',
    fontSize: 11.5, fontWeight: 600, fontFamily: 'var(--tb-ui-font)',
    color: 'var(--tb-text-muted)',
    background: 'none', border: 'none', textAlign: 'left',
  };
  if (!onToggle) return <div style={style}>{children}</div>;
  return (
    <button onClick={onToggle} style={{ ...style, cursor: 'pointer' }}>
      <span>{children}</span>
      {count !== undefined && <span style={{ color: 'var(--tb-text-dim)', fontWeight: 500 }}>{count}</span>}
      <span style={{ flex: 1 }} />
      <span className={`tb-chevron${open ? ' is-open' : ''}`} style={{ color: 'var(--tb-text-dim)' }}>
        <ChevronGlyph />
      </span>
    </button>
  );
}

function ChevronGlyph() {
  return (
    <svg width={11} height={11} viewBox="0 0 24 24" fill="none"
         stroke="currentColor" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round"
         style={{ display: 'block' }}>
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}


/** Correction box under the top bar; Enter sends, Esc cancels. */
function RedirectBar({ onSend, onCancel }: { onSend: (msg: string) => void; onCancel: () => void }) {
  const [value, setValue] = useState('');
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => { const t = setTimeout(() => ref.current?.focus(), 60); return () => clearTimeout(t); }, []);
  const send = () => { const msg = value.trim(); if (msg) { onSend(msg); setValue(''); } };
  return (
    <div style={{
      display: 'flex', gap: 8, padding: '10px 16px',
      borderBottom: '1px solid var(--tb-border)',
    }}>
      <input
        ref={ref}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') send();
          if (e.key === 'Escape') { setValue(''); onCancel(); }
        }}
        placeholder="Tell the agent what to do instead, e.g. use the native fetch, don't add a dependency"
        style={{
          flex: 1, height: 30,
          background: 'var(--tb-bg)',
          border: '1px solid var(--tb-border-2)',
          borderRadius: 6,
          color: 'var(--tb-text)',
          fontSize: 12.5, fontFamily: 'var(--tb-ui-font)', padding: '0 10px',
          outline: 'none',
        }}
      />
      <button className="tb-btn is-primary" disabled={!value.trim()} onClick={send}>Send</button>
    </div>
  );
}

function railCardStyle(active: boolean): React.CSSProperties {
  return {
    margin: '0 8px 2px',
    padding: '7px 10px',
    borderRadius: 6,
    background: active ? 'var(--tb-selected)' : undefined,
    cursor: 'pointer',
  };
}

/** One agent: what it's on now, and its state in a word — the boss's roll call. */
function SessionRailCard({ session, active, reviewed, waiting, onClick }: {
  session: FullSessionData; active: boolean; reviewed: Set<string>; waiting: number; onClick: () => void;
}) {
  const live = !session.stopped;
  const chapters = useMemo(() => computeChapters(session.nodes), [session.nodes]);
  const last = chapters[chapters.length - 1];
  // Latest request's verdict, plus earlier requests still flagged — so a good
  // last answer never hides three earlier problems.
  const { verdict, toFix, toReview } = useMemo(() => {
    let toFix = 0, toReview = 0;
    let verdict: Verdict | null = null;
    chapters.forEach((c, i) => {
      const isLast = i === chapters.length - 1;
      const end = c.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : c.endTimestamp;
      const finalText = [...(session.turnEnds ?? [])].reverse().find((e) => e.timestamp >= c.timestamp && e.timestamp <= end)?.text;
      const v = buildReport(c, { live: live && isLast, finalText, records: session.anomalyHistory, ledger: session.ledger }).verdict;
      const done = reviewed.has(`${session.id}:${c.id}`);
      if (isLast) verdict = v; else if (v === 'fix' && !done) toFix++;
      if (!done && (v === 'fix' || v === 'check' || v === 'good')) toReview++;
    });
    return { verdict: verdict as Verdict | null, toFix, toReview };
  }, [chapters, live, session.turnEnds, session.anomalyHistory, session.ledger, session.id, reviewed]);
  const a = session.anomaly;
  const state =
    waiting > 0 ? { text: 'Needs your OK', color: 'var(--tb-blue)', glyph: 'ask' as GlyphKind }
    : live && a?.isAnomalous && a.type === 'stall' ? { text: 'Waiting for you', color: 'var(--tb-blue)', glyph: 'ask' as GlyphKind }
    : live && a?.isAnomalous ? { text: 'Looks stuck', color: 'var(--tb-red)', glyph: 'fail' as GlyphKind }
    : live && session.paused ? { text: 'Paused', color: 'var(--tb-amber)', glyph: 'warn' as GlyphKind }
    : verdict ? { text: VERDICT_TEXT[verdict], color: VERDICT_DOT_COLOR[verdict], glyph: VERDICT_GLYPH_RAIL[verdict] }
    : { text: 'Idle', color: 'var(--tb-text-dim)', glyph: 'skip' as GlyphKind };
  const current = last?.text.replace(/\s+/g, ' ').trim() || sessionTitle(session.nodes) || 'Untitled session';

  return (
    <div className="tb-row" onClick={onClick} style={railCardStyle(active)}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11.5, color: 'var(--tb-text-dim)' }}>
        <StatusGlyph kind={state.glyph} size={12} />
        <span style={{ fontWeight: 600, color: 'var(--tb-text-muted)' }}>{session.label}</span>
        <span style={{ flex: 1 }} />
        <span style={{ color: state.color, whiteSpace: 'nowrap' }}>{state.text}</span>
      </div>
      {(toFix > 0 || toReview > 0) && (
        <div style={{ fontSize: 11.5, paddingLeft: 14, marginTop: 2, display: 'flex', gap: 8 }}>
          {toFix > 0 && <span style={{ color: 'var(--tb-red)' }}>{toFix} earlier to fix</span>}
          {toReview > 0 && <span style={{ color: 'var(--tb-text-dim)' }}>{toReview} to review</span>}
        </div>
      )}
      <div style={{
        fontSize: 13, color: 'var(--tb-text)', paddingLeft: 14, marginTop: 3, lineHeight: 1.4,
        overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
      }}>
        {current}
      </div>
    </div>
  );
}

const VERDICT_GLYPH_RAIL: Record<Verdict, GlyphKind> = {
  working: 'working', good: 'pass', check: 'warn', fix: 'fail', answered: 'neutral', empty: 'skip',
};

const VERDICT_DOT_COLOR: Record<Verdict, string> = {
  working: 'var(--tb-blue)', good: 'var(--tb-green)', check: 'var(--tb-amber)',
  fix: 'var(--tb-red)', answered: 'var(--tb-text-dim)', empty: 'var(--tb-text-dim)',
};

function HistoryRailCard({ meta, active, onClick }: {
  meta: ArchivedMeta; active: boolean; onClick: () => void;
}) {
  const when = new Date(meta.startedAt).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });

  return (
    <div className="tb-row" onClick={onClick} style={railCardStyle(active)} title={meta.title}>
      <div style={{
        fontSize: 13, color: 'var(--tb-text)',
        overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
      }}>
        {meta.title ?? 'Untitled session'}
      </div>
      <div style={{
        display: 'flex', gap: 6, fontSize: 12, color: 'var(--tb-text-dim)', marginTop: 1,
        overflow: 'hidden', whiteSpace: 'nowrap',
      }}>
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{meta.label}</span>
        <span>·</span>
        <span style={{ flexShrink: 0 }}>{when}</span>
        <span style={{ flex: 1 }} />
        {meta.errorCount > 0
          ? <span style={{ color: 'var(--tb-amber)', flexShrink: 0 }}>{meta.errorCount} error{meta.errorCount === 1 ? '' : 's'}</span>
          : <span style={{ flexShrink: 0 }}>{meta.nodeCount} actions</span>}
      </div>
    </div>
  );
}

// ── Buttons ─────────────────────────────────────────────────────────────────


/**
 * One export entry point in the top bar: a dropdown with the four formats.
 * Markdown copies (with inline confirmation); the rest download.
 */
function ExportMenu({ onJson, onMarkdown, onHtml, onPng, onPr }: {
  onJson: () => void;
  onMarkdown: () => Promise<void>;
  onPr: () => Promise<void>;
  onHtml: () => void;
  onPng: () => void;
}) {
  const [open, setOpen]     = useState(false);
  const [copied, setCopied] = useState<'md' | 'pr' | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  function run(action: () => void) {
    action();
    setOpen(false);
  }

  async function runCopy(which: 'md' | 'pr', action: () => Promise<void>) {
    await action();
    setCopied(which);
    setTimeout(() => { setCopied(null); setOpen(false); }, 900);
  }

  return (
    <div style={{ position: 'relative' }}>
      {open && <div onClick={() => setOpen(false)} style={{ position: 'fixed', inset: 0, zIndex: 30 }} />}

      {open && (
        <div className="tb-pop" style={{
          position: 'absolute', top: 'calc(100% + 6px)', right: 0, width: 230,
          zIndex: 31, padding: 4,
          background: 'var(--tb-surface-2)',
          border: '1px solid var(--tb-border-2)',
          borderRadius: 8,
          boxShadow: '0 12px 32px rgba(0,0,0,0.5)',
        }}>
          <ExportMenuItem
            label={copied === 'pr' ? 'Copied to clipboard' : 'PR description'}
            hint={copied === 'pr' ? '✓' : 'copy'}
            onClick={() => void runCopy('pr', onPr)}
          />
          <ExportMenuItem label="Shareable HTML"  hint=".html" onClick={() => run(onHtml)} />
          <ExportMenuItem
            label={copied === 'md' ? 'Copied to clipboard' : 'Markdown report'}
            hint={copied === 'md' ? '✓' : 'copy'}
            onClick={() => void runCopy('md', onMarkdown)}
          />
          <ExportMenuItem label="PNG snapshot"    hint=".png"  onClick={() => run(onPng)} />
          <ExportMenuItem label="JSON file"       hint=".json" onClick={() => run(onJson)} />
        </div>
      )}

      <button className="tb-btn" aria-pressed={open} onClick={() => setOpen((v) => !v)}>
        <DownloadIcon size={13} />
        Export
        <span className={`tb-chevron${open ? ' is-open' : ''}`} style={{ color: 'var(--tb-text-dim)' }}>
          <ChevronGlyph />
        </span>
      </button>
    </div>
  );
}

function ExportMenuItem({ label, hint, onClick }: {
  label: string; hint: string; onClick: () => void;
}) {
  return (
    <div
      className="tb-row"
      onClick={onClick}
      style={{
        display: 'flex', alignItems: 'center', gap: 8,
        padding: '8px 10px', borderRadius: 5,
        fontSize: 12.5, fontFamily: 'var(--tb-ui-font)', fontWeight: 500,
        color: 'var(--tb-text)',
        cursor: 'pointer',
      }}
    >
      <span style={{ flex: 1 }}>{label}</span>
      <span style={{
        fontSize: 11, fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
        color: 'var(--tb-text-dim)',
      }}>
        {hint}
      </span>
    </div>
  );
}

function DownloadIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
         stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round"
         style={{ display: 'block' }}>
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <path d="M7 10l5 5 5-5" />
      <path d="M12 15V3" />
    </svg>
  );
}

/** Sticky transport bar for replay: step / play / speed, with the current
 *  action named so the viewer can predict-then-check. */
function ReplayBar({ cursor, total, playing, speed, currentLabel, onStep, onJump, onPlayToggle, onSpeed }: {
  cursor: number; total: number; playing: boolean; speed: number; currentLabel: string;
  onStep: (delta: number) => void;
  onJump: (to: number) => void;
  onPlayToggle: () => void;
  onSpeed: () => void;
}) {
  const btn: React.CSSProperties = {
    background: 'transparent',
    border: '1px solid var(--tb-border-2)',
    borderRadius: 6,
    color: 'var(--tb-text)',
    fontSize: 13, fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
    padding: '5px 10px', cursor: 'pointer',
    lineHeight: 1,
  };
  return (
    <div style={{
      position: 'sticky', bottom: 0, zIndex: 5,
      display: 'flex', alignItems: 'center', gap: 8,
      padding: '10px 16px',
      background: 'var(--tb-surface)',
      borderTop: '1px solid var(--tb-border-2)',
      fontFamily: 'var(--tb-ui-font)',
    }}>
      <button style={btn} title="Jump to start" onClick={() => onJump(1)}>⏮</button>
      <button style={btn} title="Previous step (←)" onClick={() => onStep(-1)}>◀</button>
      <button
        style={{ ...btn, color: '#a371f7', borderColor: '#a371f788', minWidth: 34 }}
        title={playing ? 'Pause' : 'Auto-play'}
        onClick={onPlayToggle}
      >
        {playing ? '❚❚' : '▶'}
      </button>
      <button style={btn} title="Next step (→)" onClick={() => onStep(1)}>▶▶</button>
      <button style={btn} title="Jump to end" onClick={() => onJump(total)}>⏭</button>
      <button style={btn} title="Playback speed" onClick={onSpeed}>{speed}×</button>
      <span style={{
        fontSize: 12, fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
        color: 'var(--tb-text-muted)', flexShrink: 0,
      }}>
        {cursor} / {total}
      </span>
      <span style={{
        fontSize: 12.5, color: 'var(--tb-text)',
        overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
        minWidth: 0,
      }}>
        {currentLabel}
      </span>
    </div>
  );
}

function ClearPanelButton({ onClear }: { onClear: () => void }) {
  const [confirming, setConfirming] = useState(false);
  return (
    <button
      className="tb-btn is-danger"
      title={confirming ? 'Click again to clear this session' : 'Clear current session'}
      onClick={() => {
        if (!confirming) {
          setConfirming(true);
          setTimeout(() => setConfirming(false), 2200);
          return;
        }
        onClear();
        setConfirming(false);
      }}
      style={confirming ? { color: 'var(--tb-red)', background: 'var(--tb-red-dim)', borderColor: 'rgba(248,81,73,0.45)' } : undefined}
    >
      {confirming ? 'Clear session?' : 'Clear'}
    </button>
  );
}
