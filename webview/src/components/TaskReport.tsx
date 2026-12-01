import { CSSProperties, ReactNode, useEffect, useMemo, useState } from 'react';
import Collapse from './Collapse';
import DiffViewer from './DiffViewer';
import TimelineCard, { formatDuration } from './TimelineCard';
import StatusGlyph, { GlyphKind } from './StatusGlyph';
import { CheckIcon, CopyIcon, FileIcon, PencilIcon, TerminalIcon, QuestionIcon, ListChecksIcon } from './Icons';
import vscode from '../vscodeApi';
import { copyText } from '../payloadParser';
import type { PromptChapter } from '../chapters';
import type { AnomalyRecordUI, AnomalyStateUI, ApprovalUI, LedgerItemUI, RevertEditUI } from '../useSessionFeed';
import { ActivityStep, buildReport, Check, FileRow, Jump, ReportItem, TaskReport as Report, TEST_TEXT, Verdict, VERDICT_TEXT } from '../report';

/**
 * One request, for the person in charge. Middle: the verdict, what needs
 * them, what TraceBack checked, what the agent decided alone, what changed,
 * every step. Right: whatever they pick, down to the line. Nothing repeats
 * the agent's own summary; it is only checked against what happened.
 */
export interface TaskReportProps {
  chapter: PromptChapter;
  sessionId: string;
  live: boolean;
  finalText?: string;
  usage?: { input: number; output: number };
  otherSessionEdits?: { path: string; who: string }[];
  records?: AnomalyRecordUI[];
  ledger?: LedgerItemUI[];
  multiAgent?: boolean;
  /** Files are real and openable (false for History). */
  clickable: boolean;
  alert?: AnomalyStateUI;
  paused?: boolean;
  onPauseToggle?: () => void;
  approvals?: ApprovalUI[];
  onResolve?: (id: string, decision: 'allow' | 'deny', note?: string) => void;
  reviewed?: boolean;
  onReviewed?: (value: boolean) => void;
  /** Paths whose first change this session happened in this request. */
  firstTouch?: Set<string>;
  onRevert?: (edits: RevertEditUI[]) => void;
  footer?: ReactNode;
}

type Sel =
  | { kind: 'approval'; id: string }
  | { kind: 'item'; key: string }
  | { kind: 'file'; path: string }
  | { kind: 'step'; index: number }
  | null;

export default function TaskReport(p: TaskReportProps) {
  const report = useMemo(
    () => buildReport(p.chapter, { live: p.live, finalText: p.finalText, usage: p.usage, otherSessionEdits: p.otherSessionEdits, records: p.records, ledger: p.ledger, multiAgent: p.multiAgent }),
    [p.chapter, p.live, p.finalText, p.usage, p.otherSessionEdits, p.records, p.ledger, p.multiAgent],
  );
  const approvals = p.approvals ?? [];
  const defaultSel = (): Sel =>
    approvals[0] ? { kind: 'approval', id: approvals[0].id }
    : report.items[0] ? { kind: 'item', key: report.items[0].key }
    : report.files[0] ? { kind: 'file', path: report.files[0].path }
    : null;
  const [sel, setSel] = useState<Sel>(defaultSel);
  useEffect(() => { setSel(defaultSel()); }, [p.chapter.id]); // eslint-disable-line react-hooks/exhaustive-deps
  // A new approval jumps to the front: it's blocking an agent.
  useEffect(() => { if (approvals[0]) setSel({ kind: 'approval', id: approvals[0].id }); }, [approvals[0]?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const open = p.clickable ? (j: Jump) => vscode.postMessage({ type: 'open_file', filePath: j.file, find: j.find }) : undefined;
  const isSel = (s: Sel) => JSON.stringify(s) === JSON.stringify(sel);

  // ── Keyboard: ↑/↓ move through everything pickable, o open, c copy,
  //    a/d approve/deny, r reviewed, ? shortcuts. Never while typing. ──
  const picks: Sel[] = useMemo(() => [
    ...approvals.map((a) => ({ kind: 'approval' as const, id: a.id })),
    ...report.items.map((it) => ({ kind: 'item' as const, key: it.key })),
    ...report.files.map((f) => ({ kind: 'file' as const, path: f.path })),
    ...report.activity.map((_, index) => ({ kind: 'step' as const, index })),
  ], [approvals, report]);
  const [help, setHelp] = useState(false);
  const [flash, setFlash] = useState<string | null>(null);
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target as HTMLElement | null;
      if (e.metaKey || e.ctrlKey || e.altKey || (t && /^(?:INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      const at = picks.findIndex((x) => JSON.stringify(x) === JSON.stringify(sel));
      const say = (msg: string) => { setFlash(msg); window.setTimeout(() => setFlash(null), 1400); };
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (!picks.length) return;
        e.preventDefault();
        const next = picks[Math.max(0, Math.min(picks.length - 1, at + (e.key === 'ArrowDown' ? 1 : -1)))];
        setSel(next);
        requestAnimationFrame(() => document.querySelector(`[data-sel='${CSS.escape(JSON.stringify(next))}']`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
      } else if (e.key === 'o' && open) {
        const j = sel?.kind === 'item' ? report.items.find((x) => x.key === sel.key)?.jump
          : sel?.kind === 'file' ? { file: sel.path, find: firstLine(report.files.find((f) => f.path === sel.path)?.edits.at(-1)?.new ?? '') } : undefined;
        if (j) { open(j); say('Opened in the editor'); }
      } else if (e.key === 'c' && sel?.kind === 'item') {
        const text = report.items.find((x) => x.key === sel.key)?.sendBack;
        if (text) void copyText(text).then((ok) => ok && say('Message copied. Paste it to Claude'));
      } else if ((e.key === 'a' || e.key === 'd') && approvals[0] && p.onResolve) {
        const target = sel?.kind === 'approval' ? sel.id : approvals[0].id;
        p.onResolve(target, e.key === 'a' ? 'allow' : 'deny');
        say(e.key === 'a' ? 'Approved' : 'Denied');
      } else if (e.key === 'r' && p.onReviewed && !p.live) {
        p.onReviewed(!p.reviewed);
        say(p.reviewed ? 'Marked not reviewed' : 'Marked reviewed');
      } else if (e.key === '?') {
        setHelp((v) => !v);
      } else if (e.key === 'Escape') {
        setHelp(false);
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [picks, sel, report, approvals, open, p]);

  return (
    <div className="tb-split">
      <div className="tb-center">
        <div className="tb-center-inner">
          <Header {...p} report={report} />

          {approvals.length > 0 && (
            <Block label="Waiting for your OK" count={approvals.length} i={2}>
              {approvals.map((a) => (
                <Row key={a.id} sel={{ kind: 'approval', id: a.id }} selected={isSel({ kind: 'approval', id: a.id })} onClick={() => setSel({ kind: 'approval', id: a.id })}
                  glyph="ask" title={`Wants to ${a.what}`} sub={`${a.rule} needs your approval. The agent is paused until you answer.`} />
              ))}
            </Block>
          )}

          {p.live && p.alert?.isAnomalous && (
            <div className="tb-alert tb-rise" style={{ ['--i' as string]: 2, ['--c' as string]: p.alert.type === 'stall' ? 'var(--tb-blue)' : p.alert.severity === 'medium' ? 'var(--tb-amber)' : 'var(--tb-red)' }}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--tb-text)' }}>{p.alert.type === 'stall' ? 'Waiting for you' : p.alert.title ?? 'Looks stuck'}</div>
                {(p.alert.description ?? p.alert.reason) && <div style={{ fontSize: 12.5, color: 'var(--tb-text-muted)', marginTop: 2, lineHeight: 1.5 }}>{p.alert.description ?? p.alert.reason}</div>}
              </div>
              {p.alert.type !== 'stall' && p.onPauseToggle && (
                <button className={`tb-btn${p.paused ? '' : ' is-primary'}`} onClick={p.onPauseToggle} style={{ height: 28, padding: '0 12px' }}>
                  {p.paused ? 'Resume' : 'Pause agent'}
                </button>
              )}
            </div>
          )}

          {report.items.length > 0 && (
            <Block label="Needs your OK" count={report.items.length} i={3}>
              {report.items.map((it) => (
                <Row key={it.key} sel={{ kind: 'item', key: it.key }} selected={isSel({ kind: 'item', key: it.key })} onClick={() => setSel({ kind: 'item', key: it.key })}
                  glyph={it.level === 'fix' ? 'fail' : 'warn'} title={it.title} sub={it.detail} />
              ))}
            </Block>
          )}

          {report.checks.length > 0 && (
            <Block label="Checks" count={summarizeChecks(report.checks)} i={4}>
              <div className="tb-checks">
                {report.checks.map((c) => (
                  <CheckRow key={c.id} c={c} onClick={c.itemKey ? () => setSel({ kind: 'item', key: c.itemKey! }) : undefined} />
                ))}
              </div>
            </Block>
          )}

          {report.decisions.length > 0 && (
            <Block label="Decided without asking you" count={report.decisions.length} i={5}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {report.decisions.map((d, k) => (
                  <div key={k} style={{ display: 'grid', gridTemplateColumns: '68px 1fr', gap: 10, fontSize: 13, lineHeight: 1.5 }}>
                    <span style={{ color: 'var(--tb-text-dim)', fontSize: 12, paddingTop: 1 }}>{d.kind === 'assumption' ? 'Assumed' : 'Decided'}</span>
                    <span style={{ color: 'var(--tb-text)' }}>{d.text}</span>
                  </div>
                ))}
              </div>
            </Block>
          )}

          {report.files.length > 0 && (
            <Block label="What changed" count={report.files.length} i={6}>
              <div className="tb-files">
                {report.files.map((f) => (
                  <FileLine key={f.path} f={f} live={p.live} max={Math.max(...report.files.map((x) => x.added + x.removed), 1)}
                    selected={isSel({ kind: 'file', path: f.path })} onClick={() => setSel({ kind: 'file', path: f.path })} />
                ))}
              </div>
            </Block>
          )}

          {report.activity.length > 0 && (
            <Block label="Steps" count={report.activity.length} i={7}>
              <Steps steps={report.activity} live={p.live} selected={sel?.kind === 'step' ? sel.index : null} onPick={(index) => setSel({ kind: 'step', index })} />
            </Block>
          )}
          {p.footer}
          <div className="tb-keys-hint">
            <button className="tb-link" onClick={() => setHelp((v) => !v)}>Keyboard shortcuts <kbd>?</kbd></button>
          </div>
          <Collapse open={help}>
            <div className="tb-keys">
              {[['j / k', 'Next / previous request'], ['↑ / ↓', 'Move through findings, files and steps'], ['o', 'Open in the editor at the line'],
                ['c', 'Copy the message for Claude'], ['a / d', 'Approve / deny a waiting step'], ['r', 'Mark reviewed']].map(([k, v]) => (
                <div key={k}><kbd>{k}</kbd><span>{v}</span></div>
              ))}
            </div>
          </Collapse>
        </div>
      </div>
      {flash && <div key={flash} className="tb-toast">{flash}</div>}

      <aside className="tb-inspector">
        <Inspector sel={sel} report={report} chapter={p.chapter} live={p.live} approvals={approvals} onResolve={p.onResolve} open={open} onPickStep={(index) => setSel({ kind: 'step', index })} />
      </aside>
    </div>
  );
}

// ─── header ──────────────────────────────────────────────────────────────────

const VERDICT_GLYPH: Record<Verdict, GlyphKind> = {
  working: 'working', good: 'pass', check: 'warn', fix: 'fail', answered: 'neutral', empty: 'skip',
};
const VERDICT_COLOR: Record<Verdict, string> = {
  working: 'var(--tb-blue)', good: 'var(--tb-green)', check: 'var(--tb-amber)', fix: 'var(--tb-red)', answered: 'var(--tb-text)', empty: 'var(--tb-text-muted)',
};

const fmtTokens = (n: number) => (n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(n));

function Header(p: TaskReportProps & { report: Report }) {
  const { chapter, report } = p;
  const [more, setMore] = useState(false);
  const [paste, setPaste] = useState<number | null>(null);
  const segments = chapter.prompt?.segments ?? [{ type: 'text' as const, text: chapter.text }];
  const typed = segments.filter((x) => x.type === 'text').map((x) => x.text.trim()).filter(Boolean).join('\n\n') || 'Untitled request';
  const pasted = segments.filter((x): x is Extract<typeof x, { type: 'pasted' }> => x.type === 'pasted');
  const long = typed.length > 240;
  const duration = formatDuration(chapter.durationMs);
  const meta = [
    duration && (p.live ? `working for ${duration}` : `took ${duration}`),
    p.usage && `${fmtTokens(p.usage.input)} tokens read, ${fmtTokens(p.usage.output)} written`,
    `${report.activity.length} step${report.activity.length === 1 ? '' : 's'}`,
  ].filter(Boolean).join(' · ');
  const canRevert = !!p.onRevert && !p.live && report.files.length > 0;
  const waiting = p.approvals?.[0];
  return (
    <div className="tb-rise" style={{ ['--i' as string]: 0 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, minHeight: 26 }}>
        <span style={{ fontSize: 12, color: 'var(--tb-text-dim)' }}>{meta}</span>
        <span style={{ flex: 1 }} />
        {p.onReviewed && !p.live && (
          <button className="tb-btn" aria-pressed={p.reviewed} onClick={() => p.onReviewed!(!p.reviewed)}
            title="Mark this request as reviewed. Unreviewed requests are counted on each agent.">
            <StatusGlyph kind={p.reviewed ? 'reviewed' : 'skip'} size={13} />
            {p.reviewed ? 'Reviewed' : 'Mark reviewed'}
          </button>
        )}
        {canRevert && (
          <button className="tb-btn is-danger" title="Put back what this request changed. Asks first; undoable."
            onClick={() => p.onRevert!(report.files.flatMap((f) => f.edits.map((e) => ({ path: f.path, old: e.old, new: e.new, created: e.created, firstTouch: p.firstTouch?.has(f.path) }))))}>
            Revert changes
          </button>
        )}
      </div>

      <div style={{ fontSize: 18, lineHeight: 1.42, fontWeight: 600, color: 'var(--tb-text)', letterSpacing: '-0.012em', overflowWrap: 'anywhere', whiteSpace: 'pre-wrap', marginTop: 8 }}>
        {long && !more ? `${typed.slice(0, 240).trimEnd()}…` : typed}
        {long && <button className="tb-link" onClick={() => setMore((v) => !v)} style={{ marginLeft: 6, fontSize: 12.5, fontWeight: 400 }}>{more ? 'less' : 'more'}</button>}
      </div>
      {pasted.length > 0 && (
        <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
          {pasted.map((x, k) => (
            <button key={k} className="tb-chip" aria-pressed={paste === k} onClick={() => setPaste(paste === k ? null : k)}>
              Pasted text · {x.lines} line{x.lines === 1 ? '' : 's'}
            </button>
          ))}
        </div>
      )}
      {pasted.map((x, k) => <Collapse key={k} open={paste === k}><pre className="tb-paste">{x.text}</pre></Collapse>)}

      <div className="tb-verdict-line">
        {waiting ? (
          <span key="waiting" className="tb-verdict-in" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, color: 'var(--tb-blue)', fontWeight: 600, fontSize: 14 }}>
            <StatusGlyph kind="ask" size={16} />
            Waiting for you
          </span>
        ) : (
          <span key={report.verdict} className="tb-verdict-in" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, color: VERDICT_COLOR[report.verdict], fontWeight: 600, fontSize: 14 }}>
            <StatusGlyph kind={VERDICT_GLYPH[report.verdict]} size={16} />
            {VERDICT_TEXT[report.verdict]}
          </span>
        )}
        <span style={{ color: 'var(--tb-text-dim)' }}>·</span>
        <span style={{ fontSize: 13, color: 'var(--tb-text-muted)' }}>{report.headline}</span>
      </div>
      {(waiting || report.now) && (
        <div style={{ marginTop: 8, fontSize: 13, display: 'flex', gap: 8, alignItems: 'baseline' }}>
          <span style={{ color: 'var(--tb-text-dim)' }}>Now</span>
          {waiting
            ? <span className="tb-swap" style={{ color: 'var(--tb-text)' }}>Paused until you approve: {waiting.what}</span>
            : <span key={report.now} className="tb-shimmer tb-swap">{report.now}</span>}
        </div>
      )}
    </div>
  );
}

function Block({ label, count, i, children }: { label: string; count?: number | string; i: number; children: ReactNode }) {
  return (
    <section className="tb-rise" style={{ ['--i' as string]: i, marginTop: 30 }}>
      <div className="tb-block-label">
        <span>{label}</span>
        {count !== undefined && <span style={{ color: 'var(--tb-text-dim)', fontWeight: 400 }}>{count}</span>}
      </div>
      {children}
    </section>
  );
}

function Row({ sel, glyph, title, sub, selected, onClick }: { sel: Sel; glyph: GlyphKind; title: string; sub?: string; selected: boolean; onClick: () => void }) {
  return (
    <div className={`tb-pick${selected ? ' is-selected' : ''}`} data-sel={JSON.stringify(sel)} onClick={onClick} role="button" aria-pressed={selected}>
      <span style={{ marginTop: 2 }}><StatusGlyph kind={glyph} /></span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 13.5, lineHeight: 1.45, fontWeight: 500, color: 'var(--tb-text)' }}>{title}</div>
        {sub && <div style={{ fontSize: 12.5, lineHeight: 1.5, color: 'var(--tb-text-muted)', marginTop: 1 }}>{sub}</div>}
      </div>
    </div>
  );
}

// ─── checks ──────────────────────────────────────────────────────────────────

function summarizeChecks(checks: Check[]): string {
  const ran = checks.filter((c) => c.state !== 'skip');
  const passed = ran.filter((c) => c.state === 'pass').length;
  return `${passed} of ${ran.length} passed`;
}

function CheckRow({ c, onClick }: { c: Check; onClick?: () => void }) {
  return (
    <div className={`tb-check${onClick ? ' is-link' : ''}${c.state === 'skip' ? ' is-skip' : ''}`} onClick={onClick} title={c.note}>
      <StatusGlyph kind={c.state} size={13} />
      <span style={{ color: c.state === 'skip' ? 'var(--tb-text-dim)' : 'var(--tb-text)' }}>{c.label}</span>
      {c.note && <span className="tb-check-note">{c.note}</span>}
    </div>
  );
}

// ─── files ───────────────────────────────────────────────────────────────────

const TEST_COLOR: Record<FileRow['test'], string> = {
  tested: 'var(--tb-text-muted)', partly: 'var(--tb-amber)', untested: 'var(--tb-amber)', failing: 'var(--tb-red)', checked: 'var(--tb-text-muted)', na: 'var(--tb-text-dim)',
};
const TEST_GLYPH: Record<FileRow['test'], GlyphKind> = { tested: 'pass', partly: 'warn', untested: 'warn', failing: 'fail', checked: 'skip', na: 'skip' };

function FileLine({ f, live, max, selected, onClick }: { f: FileRow; live: boolean; max: number; selected: boolean; onClick: () => void }) {
  const pending = live && f.test === 'untested';
  return (
    <div className={`tb-file${selected ? ' is-selected' : ''}`} data-sel={JSON.stringify({ kind: 'file', path: f.path })} onClick={onClick} role="button" aria-pressed={selected}>
      <span style={{ minWidth: 0, display: 'flex', alignItems: 'baseline', gap: 8, overflow: 'hidden' }}>
        <span style={{ fontSize: 13.5, color: 'var(--tb-text)', whiteSpace: 'nowrap' }}>{f.name}</span>
        {f.created && <span style={{ fontSize: 11, color: 'var(--tb-green)' }}>new</span>}
        <span style={{ fontSize: 12, color: 'var(--tb-text-dim)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.dir}</span>
      </span>
      <span className="tb-bar" title={`${f.added} added, ${f.removed} removed`}>
        <span className="tb-bar-add" style={{ width: `${(f.added / max) * 100}%` }} />
        <span className="tb-bar-del" style={{ width: `${(f.removed / max) * 100}%` }} />
      </span>
      <span style={{ fontSize: 12, fontVariantNumeric: 'tabular-nums', color: 'var(--tb-text-dim)', textAlign: 'right' }}>+{f.added} −{f.removed}</span>
      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, justifyContent: 'flex-end', fontSize: 12.5, color: pending ? 'var(--tb-text-dim)' : TEST_COLOR[f.test], whiteSpace: 'nowrap' }} title={f.testNote}>
        <StatusGlyph kind={pending ? 'skip' : TEST_GLYPH[f.test]} size={12} />
        {pending ? 'Not tested yet' : f.isTest && f.test === 'tested' ? 'Ran' : TEST_TEXT[f.test]}
      </span>
    </div>
  );
}

// ─── steps ───────────────────────────────────────────────────────────────────

function KindIcon({ kind }: { kind: ActivityStep['kind'] }) {
  const s = { color: 'var(--tb-text-dim)' };
  if (kind === 'edit') return <PencilIcon size={12} style={s} />;
  if (kind === 'read') return <FileIcon size={12} style={s} />;
  if (kind === 'test') return <ListChecksIcon size={12} style={s} />;
  if (kind === 'ask') return <QuestionIcon size={12} style={s} />;
  if (kind === 'search') return <svg width={12} height={12} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" style={{ ...s, display: 'block', flexShrink: 0 }}><circle cx="11" cy="11" r="6.5" /><path d="M20 20l-4.2-4.2" /></svg>;
  return <TerminalIcon size={12} style={s} />;
}

const STEPS_SHOWN = 8;

function Steps({ steps, live, selected, onPick }: { steps: ActivityStep[]; live: boolean; selected: number | null; onPick: (i: number) => void }) {
  const [all, setAll] = useState(false);
  const hidden = all || (selected !== null && selected < steps.length - STEPS_SHOWN) ? 0 : Math.max(0, steps.length - STEPS_SHOWN);
  return (
    <div>
      {hidden > 0 && <button className="tb-link" style={{ margin: '0 0 6px 30px' }} onClick={() => setAll(true)}>Show {hidden} earlier step{hidden === 1 ? '' : 's'}</button>}
      <ol className="tb-steps">
        {steps.map((s, k) => k < hidden ? null : (
          <li key={k} data-sel={JSON.stringify({ kind: 'step', index: k })} className={`${selected === k ? 'is-selected' : ''}${s.failed ? ' is-failed' : ''}`} onClick={() => onPick(k)}>
            <span className="tb-step-n">{k + 1}</span>
            <KindIcon kind={s.kind} />
            <span style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.text}</span>
            {s.failed && <span style={{ color: 'var(--tb-red)', fontSize: 12 }}>failed</span>}
            {s.running && live && <StatusGlyph kind="working" size={12} />}
          </li>
        ))}
      </ol>
    </div>
  );
}

// ─── inspector ───────────────────────────────────────────────────────────────

function Inspector({ sel, report, chapter, live, approvals, onResolve, open, onPickStep }: {
  sel: Sel; report: Report; chapter: PromptChapter; live: boolean; approvals: ApprovalUI[];
  onResolve?: TaskReportProps['onResolve']; open?: (j: Jump) => void; onPickStep: (i: number) => void;
}) {
  const key = JSON.stringify(sel);
  let body: ReactNode = null;
  if (sel?.kind === 'approval') {
    const a = approvals.find((x) => x.id === sel.id);
    body = a ? <ApprovalPane a={a} onResolve={onResolve} /> : <Empty text="Answered." />;
  } else if (sel?.kind === 'item') {
    const it = report.items.find((x) => x.key === sel.key);
    body = it ? <ItemPane it={it} report={report} chapter={chapter} open={open} onPickStep={onPickStep} /> : null;
  } else if (sel?.kind === 'file') {
    const f = report.files.find((x) => x.path === sel.path);
    body = f ? <FilePane f={f} open={open} /> : null;
  } else if (sel?.kind === 'step') {
    const s = report.activity[sel.index];
    const node = s && chapter.nodes.find((n) => n.id === s.id);
    body = node ? (
      <div>
        <PaneTitle kicker={`Step ${sel.index + 1} of ${report.activity.length}`} title={s.text} />
        <div style={{ marginTop: 14 }}>
          <TimelineCard node={node} expanded onToggle={() => {}} />
        </div>
      </div>
    ) : null;
  }
  return (
    <div key={key} className="tb-inspector-inner tb-pane-in">
      {body ?? <Empty text={report.files.length || report.items.length ? 'Pick anything on the left to see it here.'
        : live ? 'Changes will show here as the agent makes them.' : 'Nothing changed in this request, so there is no code to show.'} />}
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return <div style={{ color: 'var(--tb-text-dim)', fontSize: 13, padding: '40px 4px', textAlign: 'center' }}>{text}</div>;
}

function PaneTitle({ kicker, title, sub }: { kicker?: string; title: string; sub?: string }) {
  return (
    <div>
      {kicker && <div style={{ fontSize: 11.5, color: 'var(--tb-text-dim)', marginBottom: 4 }}>{kicker}</div>}
      <div style={{ fontSize: 15, fontWeight: 600, lineHeight: 1.4, color: 'var(--tb-text)' }}>{title}</div>
      {sub && <div style={{ fontSize: 13, lineHeight: 1.55, color: 'var(--tb-text-muted)', marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

function ApprovalPane({ a, onResolve }: { a: ApprovalUI; onResolve?: TaskReportProps['onResolve'] }) {
  const [note, setNote] = useState('');
  return (
    <div>
      <PaneTitle kicker={`${a.rule} · asked ${Math.max(1, Math.round((Date.now() - a.requestedAt) / 1000))}s ago`} title={`Wants to ${a.what}`}
        sub="The agent is paused at this step. Approve to let it run, or deny it with a note it will read." />
      {(a.command || a.file) && <pre className="tb-paste" style={{ marginTop: 14 }}>{a.command ?? a.file}</pre>}
      <textarea className="tb-input" placeholder="Note for the agent (optional), e.g. “use the built-in Buffer instead”"
        value={note} onChange={(e) => setNote(e.target.value)} rows={2} style={{ marginTop: 14 }} />
      <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
        <button className="tb-btn is-primary" style={{ height: 30, padding: '0 14px' }} disabled={!onResolve} onClick={() => onResolve?.(a.id, 'allow')}>Approve</button>
        <button className="tb-btn" style={{ height: 30, padding: '0 14px' }} disabled={!onResolve} onClick={() => onResolve?.(a.id, 'deny', note)}>Deny{note.trim() ? ' with note' : ''}</button>
      </div>
    </div>
  );
}

function ItemPane({ it, report, chapter, open, onPickStep }: { it: ReportItem; report: Report; chapter: PromptChapter; open?: (j: Jump) => void; onPickStep: (i: number) => void }) {
  // Grouped steps share an id: pick the one about this finding's file.
  const fileName = it.jump?.file?.split('/').pop();
  const stepIdx = [...new Set(it.actionIds)].map((id) => {
    const all = report.activity.map((s, i) => ({ s, i })).filter((x) => x.s.id === id);
    return (fileName ? all.find((x) => x.s.text.includes(fileName)) : undefined)?.i ?? all[0]?.i ?? -1;
  }).filter((i) => i >= 0);
  // No code to show (a loop, an error streak): show the step itself instead.
  const evidenceNode = !it.code && stepIdx.length ? chapter.nodes.find((n) => n.id === report.activity[stepIdx[0]].id) : undefined;
  return (
    <div>
      <PaneTitle kicker={it.level === 'fix' ? 'Needs fixing' : 'Worth a check'} title={it.title} sub={it.detail} />
      {it.code && <div style={{ marginTop: 16 }}><CodeLines code={it.code} /></div>}
      {evidenceNode && <div style={{ marginTop: 14 }}><TimelineCard node={evidenceNode} expanded onToggle={() => {}} /></div>}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 16 }}>
        {it.sendBack && <CopyMessage text={it.sendBack} />}
        {it.jump && open && <button className="tb-btn" onClick={() => open(it.jump!)}>Open in editor</button>}
      </div>
      {it.sendBack && (
        <div style={{ marginTop: 18 }}>
          <div style={{ fontSize: 11.5, color: 'var(--tb-text-dim)', marginBottom: 6 }}>Message for Claude</div>
          <div className="tb-message">{it.sendBack}</div>
        </div>
      )}
      {stepIdx.length > 0 && (
        <div style={{ marginTop: 18, fontSize: 12.5, color: 'var(--tb-text-dim)', display: 'flex', gap: 4, alignItems: 'center', flexWrap: 'wrap' }}>
          Where it happened:
          {stepIdx.map((i) => <button key={i} className="tb-btn" style={{ height: 22, padding: '0 6px', fontSize: 12 }} onClick={() => onPickStep(i)}>step {i + 1}</button>)}
        </div>
      )}
    </div>
  );
}

function FilePane({ f, open }: { f: FileRow; open?: (j: Jump) => void }) {
  return (
    <div>
      <PaneTitle kicker={f.dir} title={f.name}
        sub={`${f.created ? 'New file' : `${f.edits.length} edit${f.edits.length === 1 ? '' : 's'}`} · ${TEST_TEXT[f.test].toLowerCase()}${f.testNote ? `, ${f.testNote}` : ''}`} />
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16, marginTop: 16 }}>
        {f.edits.map((e, j) => (
          <div key={j}>
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, marginBottom: 6, fontSize: 12, color: 'var(--tb-text-dim)' }}>
              <span>{f.edits.length > 1 ? `Edit ${j + 1} of ${f.edits.length}` : e.created ? 'Whole file' : 'Edit'}</span>
              {open && <button className="tb-link" onClick={() => open({ file: f.path, find: firstLine(e.new) })}>Open at this line</button>}
            </div>
            <DiffViewer oldText={e.old} newText={e.new} maxHeight={420} />
          </div>
        ))}
      </div>
    </div>
  );
}

const firstLine = (s: string) => s.split('\n').map((l) => l.trim()).find((l) => l.length > 3);

function CopyMessage({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button className="tb-btn is-primary" onClick={async () => { if (await copyText(text)) { setCopied(true); window.setTimeout(() => setCopied(false), 1800); } }}>
      {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
      {copied ? 'Copied. Paste it to Claude' : 'Copy message for Claude'}
    </button>
  );
}

const MONO: CSSProperties = { fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)', fontSize: 12, lineHeight: 1.65 };

function CodeLines({ code }: { code: NonNullable<ReportItem['code']> }) {
  const indent = Math.min(...code.lines.filter((l) => l.text.trim()).map((l) => /^\s*/.exec(l.text)![0].length), 99);
  return (
    <div>
      {code.file && <div style={{ fontSize: 11.5, color: 'var(--tb-text-dim)', marginBottom: 5 }}>{code.file.split('/').slice(-2).join('/')}</div>}
      <div className="tb-code">
        {code.lines.map((l, k) => (
          <div key={k} className={l.sign === '-' ? 'is-del' : l.sign === '+' ? 'is-add' : undefined} style={{ ...MONO, whiteSpace: 'pre', padding: '0 12px' }}>
            <span className="tb-code-sign">{l.sign === ' ' ? '' : l.sign === '-' ? '−' : '+'}</span>
            {l.text.slice(Math.min(indent, /^\s*/.exec(l.text)![0].length))}
          </div>
        ))}
      </div>
    </div>
  );
}
