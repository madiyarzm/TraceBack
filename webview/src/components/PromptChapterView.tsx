import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import TimelineCard, { TimelineNode, formatDuration } from './TimelineCard';
import Collapse from './Collapse';
import { ChapterTaskGroup, computePhaseBlocks, pendingPlanItems, PhaseBlock, PromptChapter } from '../chapters';
import { summarizeVerification, verifyChanges } from '../fileChanges';
import { computeMetrics, formatTokens } from '../metrics';
import { AnomalyStateUI } from './SessionOdometer';
import vscode from '../vscodeApi';
import type { PromptSegment } from '../../../src/promptText';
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
}

/**
 * The main-panel chapter view: what the user asked (clean text, attached
 * files, pasted blocks), one quiet stats line, an anomaly banner when one is
 * live, then the agent's work grouped into collapsible task blocks.
 */
export default function PromptChapterView({
  chapter, isLive, realTokens, isLast, expandedId, onToggle,
  anomaly, paused = false, onPauseToggle, filesClickable = true,
}: Props) {
  const done  = chapter.plan.filter((p) => p.status === 'completed').length;
  const total = chapter.plan.length;
  const m     = computeMetrics(chapter.nodes);
  const tokens = isLast && realTokens !== undefined ? realTokens : m.estTokens;
  const pending = pendingPlanItems(chapter);
  // Evidence line: changed files never exercised after their last edit. Only
  // shown once the turn is over — mid-flight everything is trivially unverified.
  const verifyLine = useMemo(
    () => (isLive ? '' : summarizeVerification(verifyChanges(chapter.nodes))),
    [chapter.nodes, isLive],
  );

  // Live edge: the most recent action card slides in once.
  const newestId = isLive
    ? [...chapter.nodes].reverse().find(
        (n) => !n.toolName.startsWith('__') && !n.isPlanUpdate)?.id ?? null
    : null;

  return (
    <div style={{ fontFamily: 'var(--tb-ui-font)' }}>
      {/* ── Chapter header ── */}
      <div style={{ padding: '24px 24px 18px' }}>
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

        {/* ── One quiet stats line ── */}
        <div style={{
          display: 'flex', alignItems: 'center', gap: 16, marginTop: 12,
          flexWrap: 'wrap', fontSize: 12.5, color: 'var(--tb-text-muted)',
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

        {verifyLine && (
          <div style={{
            display: 'flex', alignItems: 'center', gap: 7,
            marginTop: 10, fontSize: 12, color: 'var(--tb-amber)',
          }}>
            <AlertIcon size={12} />
            <span>{verifyLine}</span>
          </div>
        )}
      </div>

      {/* ── Body ── */}
      <div style={{ padding: '4px 14px 48px', display: 'flex', flexDirection: 'column', gap: 1 }}>
        {anomaly?.isAnomalous && (
          <div className="tb-enter">
            <AnomalyBanner anomaly={anomaly} paused={paused} onPauseToggle={onPauseToggle} />
          </div>
        )}

        {chapter.nodes.length === 0 && (
          <div style={{ fontSize: 12.5, color: 'var(--tb-text-muted)', padding: '8px 8px' }}>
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

function TaskBlock({ group, isLast, isLive, newestId, expandedId, onToggle }: {
  group:      ChapterTaskGroup;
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

function PhaseBlockRow({ block, live = false, defaultOpen, newestId, expandedId, onToggle }: {
  block:       PhaseBlock;
  live?:       boolean;
  defaultOpen: boolean;
  newestId:    string | null;
  expandedId:  string | null;
  onToggle:    (id: string) => void;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const real = block.nodes.filter(isRealAction);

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
    <div className={highlight ? 'tb-node-arrive' : undefined}>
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
