import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import TimelineCard, { TimelineNode, formatDuration } from './TimelineCard';
import Collapse from './Collapse';
import { anomaliesFor, ChapterTaskGroup, computePhaseBlocks, pendingPlanItems, PhaseBlock, PromptChapter } from '../chapters';
import { computeFileChanges } from '../fileChanges';
import { computeMetrics, formatTokens } from '../metrics';
import { AnomalyStateUI } from './SessionOdometer';
import { AnomalyRecordUI, LedgerItemUI } from '../useSessionFeed';
import { Changes, lookItems, Notes, Section, WorthALook } from './ReviewSections';
import vscode from '../vscodeApi';
import type { PromptSegment } from '../../../src/promptText';
import { verifyFiles, Verification } from '../../../src/verify';
import { detectSignals } from '../../../src/signals';
import {
  AlertIcon, CheckIcon, ChevronIcon, ClockIcon, FileIcon, PauseIcon, PlayIcon,
} from './Icons';

interface Props {
  chapter:     PromptChapter;
  isLive:      boolean;
  /** Real session tokens shown only for the live (last) chapter. */
  realTokens?: number;
  isLast:      boolean;
  expandedId:  string | null;
  onToggle:    (id: string) => void;
  /** Live-session state — only meaningful on the last, live chapter. */
  anomaly?:       AnomalyStateUI;
  paused?:        boolean;
  onPauseToggle?: () => void;
  /** Files are clickable (opens in the editor) for live sessions only. */
  filesClickable?: boolean;
  /** Session-wide evidence, scoped to this prompt inside. */
  records?:  AnomalyRecordUI[];
  ledger?:   LedgerItemUI[];
  turnEnds?: { timestamp: number; text: string }[];
  /** Files other live agents edited — for collision signals. */
  otherSessionEdits?: { path: string; who: string; timestamp: number }[];
}

/**
 * One prompt, reviewed. Header: what was asked and a one-line verdict. Then
 * Worth a look (signals + anomalies), Changes (files with verification),
 * Steps (every action — open while running, folded once done) and Notes
 * (the agent's stated decisions). Every finding links to its step.
 */
export default function PromptChapterView({
  chapter, isLive, realTokens, isLast, expandedId, onToggle,
  anomaly, paused = false, onPauseToggle, filesClickable = true,
  records = [], ledger = [], turnEnds = [], otherSessionEdits = [],
}: Props) {
  const done  = chapter.plan.filter((p) => p.status === 'completed').length;
  const total = chapter.plan.length;
  const m     = computeMetrics(chapter.nodes);
  const tokens = isLast && realTokens !== undefined ? realTokens : m.estTokens;
  const pending = pendingPlanItems(chapter);
  const end = chapter.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : chapter.endTimestamp;

  // ── Review data (pure, deterministic) ──
  const actions = useMemo(() => chapter.nodes.filter((n) => !n.toolName.startsWith('__')), [chapter.nodes]);
  const verification = useMemo(() => verifyFiles(actions), [actions]);
  const changes = useMemo(() => computeFileChanges(chapter.nodes), [chapter.nodes]);
  const finalText = useMemo(
    () => [...turnEnds].reverse().find((e) => e.timestamp >= chapter.timestamp && e.timestamp <= end)?.text,
    [turnEnds, chapter.timestamp, end],
  );
  const signals = useMemo(() => detectSignals({
    actions, prompt: chapter.text, finalText, live: isLive, verification,
    otherSessionEdits: otherSessionEdits.filter((e) => e.timestamp >= chapter.timestamp && e.timestamp <= end),
  }), [actions, chapter.text, finalText, isLive, verification, otherSessionEdits, chapter.timestamp, end]);
  const nodeOfEvent = useMemo(() => {
    const map = new Map<string, string>();
    for (const n of chapter.nodes) for (const id of n.eventIds ?? []) map.set(id, n.id);
    return (id: string) => map.get(id);
  }, [chapter.nodes]);
  const look = useMemo(
    () => lookItems(signals, anomaliesFor(chapter, records), nodeOfEvent),
    [signals, chapter, records, nodeOfEvent],
  );
  const notes = useMemo(
    () => ledger.filter((l) => l.timestamp >= chapter.timestamp && l.timestamp <= end),
    [ledger, chapter.timestamp, end],
  );
  const stepOf = useMemo(() => {
    const map = new Map(actions.map((a, i) => [a.id, i + 1]));
    return (id: string) => map.get(id);
  }, [actions]);

  // ── Section state: steps lead while running; findings lead once done ──
  const [stepsOpen, setStepsOpen]     = useState(isLive);
  const [lookOpen, setLookOpen]       = useState(true);
  const [changesOpen, setChangesOpen] = useState(!isLive);
  const [notesOpen, setNotesOpen]     = useState(false);
  const wasLive = useRef(isLive);
  useEffect(() => {
    // The moment a prompt finishes, flip from "watching" to "reviewing".
    if (wasLive.current && !isLive) { setStepsOpen(false); setChangesOpen(true); }
    wasLive.current = isLive;
  }, [isLive]);

  // "step N" links: open Steps, expand the card, scroll it into view, flash it.
  const [focusId, setFocusId] = useState<string | null>(null);
  function jumpTo(id: string) {
    setStepsOpen(true);
    setFocusId(id);
    if (expandedId !== id) onToggle(id);
    window.setTimeout(() => {
      const el = document.querySelector<HTMLElement>(`[data-node-id="${CSS.escape(id)}"]`);
      if (!el) return;
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      el.classList.remove('tb-flash'); void el.offsetWidth; el.classList.add('tb-flash');
    }, 260);
  }

  // Live edge: the most recent action card slides in once.
  const newestId = isLive
    ? [...chapter.nodes].reverse().find(
        (n) => !n.toolName.startsWith('__') && !n.isPlanUpdate)?.id ?? null
    : null;

  const steps = (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
      {chapter.nodes.length === 0 && (
        <div style={{ fontSize: 12.5, color: 'var(--tb-text-muted)', padding: '6px 10px' }}>
          {isLive ? 'Waiting for the first action…' : 'No actions recorded for this prompt.'}
        </div>
      )}
      {chapter.taskGroups.map((g, i) => (
        <TaskBlock
          key={i}
          group={g}
          isLast={i === chapter.taskGroups.length - 1}
          isLive={isLive && isLast}
          newestId={newestId}
          focusId={focusId}
          expandedId={expandedId}
          onToggle={onToggle}
        />
      ))}
      {pending.map((p, i) => (
        <div key={`pending-${i}`} className="tb-step is-done" style={{ cursor: 'default', minHeight: 34 }}>
          <span className="lead"><StatusMark isDone={false} isActive={false} isLive={false} /></span>
          <span className="label" style={{ gridColumn: '2 / 4' }}>{p.content}</span>
          <span className="meta">not started</span>
        </div>
      ))}
    </div>
  );

  const sections = [
    look.length > 0 && (
      <Section key="look" title="Worth a look" count={look.length} open={lookOpen} onToggle={() => setLookOpen((v) => !v)}>
        <WorthALook items={look} stepOf={stepOf} onJump={jumpTo} />
      </Section>
    ),
    changes.length > 0 && (
      <Section key="changes" title="Changes" count={changes.length} open={changesOpen} onToggle={() => setChangesOpen((v) => !v)}>
        <Changes changes={changes} verification={verification} actions={actions} clickable={filesClickable} />
      </Section>
    ),
    <Section key="steps" title="Steps" count={actions.length} open={stepsOpen} onToggle={() => setStepsOpen((v) => !v)}>
      {steps}
    </Section>,
    notes.length > 0 && (
      <Section key="notes" title="Notes" count={notes.length} open={notesOpen} onToggle={() => setNotesOpen((v) => !v)}>
        <Notes items={notes} />
      </Section>
    ),
  ];
  // While running, the live Steps lead; once done, findings and changes lead.
  const ordered = isLive ? [sections[2], sections[0], sections[1], sections[3]] : sections;

  return (
    <div style={{ fontFamily: 'var(--tb-ui-font)' }}>
      {/* ── Chapter header ── */}
      <div style={{ padding: '24px 24px 6px' }}>
        <PromptText chapter={chapter} />

        {chapter.prompt && chapter.prompt.files.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
            {chapter.prompt.files.map((f) => (
              <button
                key={`${f.path}:${f.lines ?? ''}`}
                className="tb-btn"
                title={filesClickable ? `Open ${f.path}` : f.path}
                disabled={!filesClickable}
                onClick={() => vscode.postMessage({ type: 'open_file', filePath: f.path })}
                style={{ height: 24, padding: '0 8px', fontSize: 12, background: 'var(--tb-hover)' }}
              >
                <FileIcon size={11} />
                <span style={{ fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)' }}>
                  {f.path.split('/').pop()}{f.lines ? `:${f.lines}` : ''}
                </span>
              </button>
            ))}
          </div>
        )}

        {/* ── Verdict: the review in one line ── */}
        <Verdict
          isLive={isLive}
          changes={changes.length}
          verification={verification}
          lookHigh={look.filter((l) => l.severity === 'high').length}
          lookTotal={look.length}
        />

        {/* ── Stats ── */}
        <div style={{
          display: 'flex', alignItems: 'center', gap: 16, marginTop: 8,
          flexWrap: 'wrap', fontSize: 12, color: 'var(--tb-text-muted)',
        }}>
          {total > 0 && (
            <TaskSteps plan={chapter.plan} done={done} total={total} isLive={isLive} />
          )}
          <Stat value={String(chapter.actionCount)} label={chapter.actionCount === 1 ? 'action' : 'actions'} />
          {chapter.errorCount > 0 && (
            <Stat value={String(chapter.errorCount)} label={chapter.errorCount === 1 ? 'error' : 'errors'} color="var(--tb-red)" />
          )}
          {formatDuration(chapter.durationMs) && <Stat value={formatDuration(chapter.durationMs)!} label="" />}
          <Stat
            value={formatTokens(tokens)}
            label={isLast && realTokens !== undefined ? 'tokens' : 'tokens (est.)'}
          />
        </div>
      </div>

      {/* ── Body ── */}
      <div style={{ padding: '0 14px 48px' }}>
        {anomaly?.isAnomalous && (
          <div className="tb-enter" style={{ marginTop: 12 }}>
            <AnomalyBanner anomaly={anomaly} paused={paused} onPauseToggle={onPauseToggle} />
          </div>
        )}
        {ordered}
      </div>
    </div>
  );
}

/** "3 files changed · 2 tested · 1 not checked since edit · 2 worth a look". */
function Verdict({ isLive, changes, verification, lookHigh, lookTotal }: {
  isLive: boolean; changes: number; verification: Map<string, Verification>; lookHigh: number; lookTotal: number;
}) {
  if (isLive) return null;
  const all = [...verification.values()];
  const count = (st: Verification['status']) => all.filter((v) => v.status === st && !v.noTestImportsIt).length;
  const uncovered = all.filter((v) => v.noTestImportsIt).length;
  const parts: { text: string; color?: string }[] = [];
  if (changes) parts.push({ text: `${changes} file${changes === 1 ? '' : 's'} changed` });
  if (count('tested')) parts.push({ text: `${count('tested')} tested`, color: 'var(--tb-green)' });
  if (uncovered) parts.push({ text: `${uncovered} not covered by the tests that ran`, color: 'var(--tb-amber)' });
  if (count('checked')) parts.push({ text: `${count('checked')} checked without tests` });
  if (count('unverified')) parts.push({ text: `${count('unverified')} not checked since edit`, color: 'var(--tb-amber)' });
  if (count('failed')) parts.push({ text: `${count('failed')} failing`, color: 'var(--tb-red)' });
  if (lookTotal) parts.push({ text: `${lookTotal} worth a look`, color: lookHigh ? 'var(--tb-red)' : 'var(--tb-amber)' });
  else if (changes) parts.push({ text: 'nothing unusual', color: 'var(--tb-text-muted)' });
  if (!parts.length) return null;
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '2px 0', marginTop: 12, fontSize: 13 }}>
      {parts.map((p, i) => (
        <span key={i} style={{ color: p.color ?? 'var(--tb-text)' }}>
          {i > 0 && <span style={{ color: 'var(--tb-text-dim)', margin: '0 7px' }}>·</span>}
          {p.text}
        </span>
      ))}
    </div>
  );
}

// ── Prompt text ──────────────────────────────────────────────────────────────

const CLAMP_PX = 132; // title + ~4 body lines — only genuinely long prompts clamp

/**
 * What the user asked, without IDE boilerplate. Long prompts clamp to three
 * lines with a smooth "Show more"; pasted blocks are chips that expand below
 * instead of flooding the header.
 */
function PromptText({ chapter }: { chapter: PromptChapter }) {
  const segments: PromptSegment[] = chapter.prompt?.segments ?? [{ type: 'text', text: chapter.text }];
  const ref = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded]   = useState(false);
  const [fullHeight, setFullHeight] = useState(0);
  const [openPaste, setOpenPaste] = useState<number | null>(null);

  useLayoutEffect(() => {
    setExpanded(false);
    setOpenPaste(null);
  }, [chapter.id]);
  useLayoutEffect(() => {
    if (ref.current) setFullHeight(ref.current.scrollHeight);
  }, [chapter.text]);

  const clamps = fullHeight > CLAMP_PX + 4;
  const pasted = segments.filter((seg) => seg.type === 'pasted') as Extract<PromptSegment, { type: 'pasted' }>[];
  let pasteIndex = -1;

  return (
    <div>
      <div
        ref={ref}
        style={{
          fontSize: 16, fontWeight: 600, lineHeight: 1.45, letterSpacing: '-0.005em',
          color: 'var(--tb-text)',
          overflowWrap: 'anywhere',
          overflow: 'hidden',
          maxHeight: clamps ? (expanded ? fullHeight : CLAMP_PX) : undefined,
          transition: 'max-height var(--tb-dur-3) var(--tb-ease)',
          ...(clamps && !expanded ? {
            WebkitMaskImage: 'linear-gradient(to bottom, #000 55%, transparent)',
            maskImage: 'linear-gradient(to bottom, #000 55%, transparent)',
          } : {}),
        }}
      >
        {segments.map((seg, i) => {
          if (seg.type === 'text') {
            // First line reads as the title; everything after is body text.
            const lead = i === 0;
            return (
              <div key={i} style={{
                whiteSpace: 'pre-wrap', marginTop: lead ? 0 : 8,
                ...(lead ? {} : { fontSize: 14, fontWeight: 400, lineHeight: 1.55, color: 'var(--tb-text)' }),
              }}>
                {seg.text}
              </div>
            );
          }
          pasteIndex += 1;
          const idx = pasteIndex;
          return (
            <button
              key={i}
              className="tb-btn"
              aria-pressed={openPaste === idx}
              onClick={() => setOpenPaste(openPaste === idx ? null : idx)}
              style={{
                height: 24, margin: '6px 0 0', padding: '0 8px', fontSize: 11.5,
                border: '1px solid var(--tb-border-2)',
              }}
            >
              Pasted text · {seg.lines} line{seg.lines === 1 ? '' : 's'}
              <span className={`tb-chevron${openPaste === idx ? ' is-open' : ''}`}><ChevronIcon size={10} /></span>
            </button>
          );
        })}
      </div>

      {clamps && (
        <button
          className="tb-btn"
          onClick={() => setExpanded((v) => !v)}
          style={{ height: 22, padding: '0 6px', marginTop: 4, marginLeft: -6, fontSize: 12 }}
        >
          {expanded ? 'Show less' : 'Show more'}
        </button>
      )}

      {pasted.map((seg, i) => (
        <Collapse key={i} open={openPaste === i}>
          <pre style={{
            margin: '10px 0 0',
            padding: '10px 12px',
            maxHeight: 260, overflowY: 'auto',
            background: 'var(--tb-bg)',
            border: '1px solid var(--tb-border)',
            borderRadius: 6,
            fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
            fontSize: 11.5, lineHeight: 1.5,
            color: 'var(--tb-text-muted)',
            whiteSpace: 'pre-wrap', wordBreak: 'break-word',
          }}>
            {seg.text}
          </pre>
        </Collapse>
      ))}
    </div>
  );
}

// ── Segmented task steps ──────────────────────────────────────────────────────

/**
 * Discrete progress, never a percent bar: agent tasks have no honest
 * denominator (sizes differ, plans grow mid-flight). Each segment claims only
 * what is true — done, active, or pending — and a plan that grows appends a
 * hollow segment instead of moving anything backwards.
 */
function TaskSteps({ plan, done, total, isLive }: {
  plan: PromptChapter['plan']; done: number; total: number; isLive: boolean;
}) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <div style={{ display: 'flex', gap: 3 }}>
        {plan.map((p, i) => {
          const isDone   = p.status === 'completed';
          const isActive = p.status === 'in_progress';
          return (
            <span
              key={i}
              className={isActive && isLive ? 'tb-seg-active' : ''}
              title={p.content}
              style={{
                width: 14, height: 4, borderRadius: 2,
                background: isDone ? 'var(--tb-green)' : isActive ? 'var(--tb-blue)' : 'var(--tb-border-2)',
                transition: 'background var(--tb-dur-2) ease',
              }}
            />
          );
        })}
      </div>
      <span style={{ color: done === total ? 'var(--tb-green)' : 'var(--tb-text-muted)' }}>
        <b style={{ color: done === total ? 'var(--tb-green)' : 'var(--tb-text)', fontWeight: 600 }}>{done}</b> of {total} tasks
      </span>
    </div>
  );
}

// ── Live anomaly banner ───────────────────────────────────────────────────────

function AnomalyBanner({ anomaly, paused, onPauseToggle }: {
  anomaly: AnomalyStateUI; paused?: boolean; onPauseToggle?: () => void;
}) {
  // A stall is "Claude is waiting on you", not misbehavior — quiet notice,
  // no alarm styling, no pause button (pausing a waiting agent is meaningless).
  if (anomaly.type === 'stall') {
    return (
      <div style={{
        display: 'flex', alignItems: 'center', gap: 12,
        margin: '4px 0 10px', padding: '12px 14px',
        borderRadius: 8,
        background: 'var(--tb-hover)',
      }}>
        <span style={{
          width: 32, height: 32, borderRadius: 8, flexShrink: 0,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          background: 'var(--tb-surface-2)', color: 'var(--tb-blue)',
        }}>
          <ClockIcon size={16} />
        </span>
        <div style={{ minWidth: 0 }}>
          <div style={{ fontSize: 13.5, fontWeight: 650, color: 'var(--tb-text)', marginBottom: 2 }}>
            {anomaly.title ?? 'Waiting'}
          </div>
          <div style={{ fontSize: 12.5, lineHeight: 1.5, color: 'var(--tb-text-muted)', wordBreak: 'break-word' }}>
            {anomaly.description ?? anomaly.reason}
          </div>
        </div>
      </div>
    );
  }

  const high  = (anomaly.severity ?? 'high') === 'high';
  const color = high ? 'var(--tb-red)' : 'var(--tb-amber)';
  const title = (anomaly.title ?? String(anomaly.type ?? 'Anomaly').replace(/_/g, ' '));

  return (
    <div style={{
      display: 'flex', alignItems: 'flex-start', gap: 12,
      margin: '4px 0 10px', padding: '12px 14px',
      borderRadius: 8,
      background: high ? 'var(--tb-red-dim)' : 'var(--tb-amber-dim)',
    }}>
      <span style={{ color, display: 'flex', marginTop: 2 }}><AlertIcon size={15} /></span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color, marginBottom: 2 }}>{title}</div>
        <div style={{ fontSize: 12.5, lineHeight: 1.5, color: 'var(--tb-text)', wordBreak: 'break-word' }}>
          {anomaly.description ?? anomaly.reason}
        </div>
      </div>
      {onPauseToggle && (
        <button className="tb-btn" onClick={onPauseToggle} style={{ color, alignSelf: 'center' }}>
          {paused ? <PlayIcon size={12} /> : <PauseIcon size={12} />}
          {paused ? 'Resume' : 'Pause'}
        </button>
      )}
    </div>
  );
}

// ── Task group ────────────────────────────────────────────────────────────────

const ACTION = (n: number) => `${n} action${n === 1 ? '' : 's'}`;
const isRealAction = (n: TimelineNode) => !n.toolName.startsWith('__') && !n.isPlanUpdate;

function TaskBlock({ group, isLast, isLive, newestId, focusId, expandedId, onToggle }: {
  group:      ChapterTaskGroup;
  focusId:    string | null;
  /** Whether this is the chapter's final group — the live edge. */
  isLast:     boolean;
  isLive:     boolean;
  newestId:   string | null;
  expandedId: string | null;
  onToggle:   (id: string) => void;
}) {
  // Task state comes ONLY from the todo/task tools; a failed action inside the
  // group shows on its own row and never demotes the task itself.
  const isDone   = group.status === 'completed';
  const isActive = group.status === 'in_progress';
  const [open, setOpen] = useState(!isDone);
  useEffect(() => { if (focusId && group.nodes.some((n) => n.id === focusId)) setOpen(true); }, [focusId, group.nodes]);

  // Unattributed actions (no task was in_progress when they ran) group by
  // phase: consecutive reads, runs, edits.
  if (!group.objective) {
    const blocks = computePhaseBlocks(group.nodes);
    return (
      <>
        {blocks.map((b, i) => (
          <PhaseBlockRow
            key={i}
            block={b}
            live={isLive}
            defaultOpen={isLive && isLast && i === blocks.length - 1}
            newestId={newestId}
            focusId={focusId}
            expandedId={expandedId}
            onToggle={onToggle}
          />
        ))}
      </>
    );
  }

  const count = group.nodes.filter(isRealAction).length;
  return (
    <div style={{ marginTop: 6 }}>
      <div
        className={`tb-step${isDone ? ' is-done' : ''}`}
        onClick={() => setOpen((v) => !v)}
        style={{ minHeight: 34 }}
      >
        <span className="lead"><StatusMark isDone={isDone} isActive={isActive} isLive={isLive} /></span>
        <span className="label" style={{ gridColumn: '2 / 4', fontWeight: isDone ? 400 : 500 }}>
          {group.objective}
        </span>
        <span className="meta">
          {group.errorCount > 0 && (
            <span style={{ color: 'var(--tb-red)' }}>
              {group.errorCount} error{group.errorCount === 1 ? '' : 's'}
            </span>
          )}
          <span>{ACTION(count)}</span>
          <span className="tb-chevron" style={{ transform: open ? 'none' : 'rotate(-90deg)' }}><ChevronIcon size={11} /></span>
        </span>
      </div>

      <Collapse open={open}>
        <div className="tb-step-children">
          {group.nodes.map((n) => (
            <ActionCardRow key={n.id} node={n} highlight={n.id === newestId}
                           expandedId={expandedId} onToggle={onToggle} />
          ))}
        </div>
      </Collapse>
    </div>
  );
}

// ── Phase group (fallback grouping when the agent made no plan) ──────────────

const PHASE_VERB: Record<PhaseBlock['kind'], string> = {
  reading: 'Read',
  editing: 'Edited',
  running: 'Ran',
  actions: '',
};

function PhaseBlockRow({ block, live = false, defaultOpen, newestId, focusId, expandedId, onToggle }: {
  block:       PhaseBlock;
  focusId:     string | null;
  live?:       boolean;
  defaultOpen: boolean;
  newestId:    string | null;
  expandedId:  string | null;
  onToggle:    (id: string) => void;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const real = block.nodes.filter(isRealAction);
  useEffect(() => { if (focusId && block.nodes.some((n) => n.id === focusId)) setOpen(true); }, [focusId, block.nodes]);

  // A group of one is just that action — no wrapper row to click through.
  if (real.length === 1 && (real[0].count ?? 1) === 1) {
    return <ActionCardRow node={real[0]} highlight={real[0].id === newestId}
                          expandedId={expandedId} onToggle={onToggle} />;
  }

  const duration = formatDuration(block.durationMs);
  const running  = live && real.some((n) => n.status === 'pending');
  const verb     = PHASE_VERB[block.kind];

  return (
    <div>
      <div className={`tb-step${open ? ' is-open' : ''}`} onClick={() => setOpen((v) => !v)}>
        <span className="lead">
          {running ? <span className="tb-spinner" />
            : <span className="tb-chevron" style={{ transform: open ? 'none' : 'rotate(-90deg)' }}>
                <ChevronIcon size={11} />
              </span>}
        </span>
        {verb && <span className="verb">{verb}</span>}
        <span className="label" style={verb ? undefined : { gridColumn: '2 / 4' }}><code>{block.summary ?? block.label}</code></span>
        <span className="meta">
          {block.errorCount > 0 && (
            <span style={{ color: 'var(--tb-red)' }}>
              {block.errorCount} error{block.errorCount === 1 ? '' : 's'}
            </span>
          )}
          {duration && <span>{duration}</span>}
        </span>
      </div>

      <Collapse open={open}>
        <div className="tb-step-children">
          {block.nodes.map((n) => (
            <ActionCardRow key={n.id} node={n} highlight={n.id === newestId}
                           expandedId={expandedId} onToggle={onToggle} />
          ))}
        </div>
      </Collapse>
    </div>
  );
}

/** Task status: check (done), spinner (active, live), ring (pending).
 *  Reflects the todo status only — action errors show on their own rows. */
function StatusMark({ isDone, isActive, isLive }: {
  isDone: boolean; isActive: boolean; isLive: boolean;
}) {
  if (isDone) return <span style={{ color: 'var(--tb-green)', display: 'flex' }}><CheckIcon size={13} /></span>;
  if (isActive && isLive) return <span className="tb-spinner" />;
  return (
    <span style={{
      width: 11, height: 11, borderRadius: '50%',
      border: `1.5px solid ${isActive ? 'var(--tb-blue)' : 'var(--tb-line)'}`,
    }} />
  );
}

/** One action. The newest live one slides in once. */
function ActionCardRow({ node, highlight = false, expandedId, onToggle }: {
  node: TimelineNode; highlight?: boolean;
  expandedId: string | null; onToggle: (id: string) => void;
}) {
  return (
    <div data-node-id={node.id} className={highlight ? 'tb-node-arrive' : undefined}>
      <TimelineCard
        node={node}
        expanded={expandedId === node.id}
        onToggle={onToggle}
      />
    </div>
  );
}

function Stat({ value, label, color }: { value: string; label: string; color?: string }) {
  return (
    <span>
      <b style={{ color: color ?? 'var(--tb-text)', fontWeight: 600 }}>{value}</b>
      {label && <span style={{ color: color ?? undefined }}> {label}</span>}
    </span>
  );
}
