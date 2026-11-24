import { ReactNode, useMemo, useState } from 'react';
import Collapse from './Collapse';
import DiffViewer from './DiffViewer';
import { AlertIcon, ChevronIcon } from './Icons';
import { FileChange } from '../fileChanges';
import { AnomalyRecordUI, LedgerItemUI } from '../useSessionFeed';
import vscode from '../vscodeApi';
import type { Signal } from '../../../src/signals';
import { ActionLike, editedPath, flatCalls, summarizeVerify, Verification } from '../../../src/verify';

// ─── section shell ───────────────────────────────────────────────────────────

/** A titled, collapsible block of the review: Worth a look, Changes, Steps, Notes. */
export function Section({ title, count, open, onToggle, aside, children }: {
  title: string; count?: number | string; open: boolean; onToggle: () => void;
  aside?: ReactNode; children: ReactNode;
}) {
  return (
    <section style={{ marginTop: 18 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '0 10px', marginBottom: 4 }}>
        <button
          className="tb-btn"
          onClick={onToggle}
          aria-expanded={open}
          style={{ height: 26, marginLeft: -8, padding: '0 8px', color: 'var(--tb-text)', fontSize: 13, fontWeight: 600 }}
        >
          <span className="tb-chevron" style={{ transform: open ? 'none' : 'rotate(-90deg)', color: 'var(--tb-text-dim)' }}>
            <ChevronIcon size={11} />
          </span>
          {title}
          {count !== undefined && <span style={{ color: 'var(--tb-text-dim)', fontWeight: 500 }}>{count}</span>}
        </button>
        <span style={{ flex: 1 }} />
        {aside}
      </div>
      <Collapse open={open}>{children}</Collapse>
    </section>
  );
}

const SEVERITY_COLOR = { high: 'var(--tb-red)', medium: 'var(--tb-amber)', info: 'var(--tb-text-dim)' } as const;

// ─── Worth a look ────────────────────────────────────────────────────────────

export interface LookItem {
  key: string;
  severity: 'high' | 'medium' | 'info';
  title: string;
  detail?: string;
  /** Action ids that show it. */
  actionIds: string[];
}

/** Signals + recorded anomalies → one ranked list. */
export function lookItems(signals: Signal[], anomalies: AnomalyRecordUI[], nodeOfEvent: (id: string) => string | undefined): LookItem[] {
  const fromAnomalies: LookItem[] = anomalies.map((a, i) => ({
    key: `anomaly-${i}`,
    severity: a.severity === 'medium' ? 'medium' : 'high',
    title: a.title ?? a.type.replace(/_/g, ' '),
    detail: a.description ?? a.reason,
    actionIds: [...new Set(a.flaggedEventIds.map(nodeOfEvent).filter((x): x is string => !!x))].slice(0, 3),
  }));
  const fromSignals: LookItem[] = signals.map((s, i) => ({
    key: `signal-${i}`, severity: s.severity, title: s.title, detail: s.detail, actionIds: s.actionIds,
  }));
  const order = { high: 0, medium: 1, info: 2 };
  return [...fromSignals, ...fromAnomalies].sort((a, b) => order[a.severity] - order[b.severity]);
}

export function WorthALook({ items, stepOf, onJump }: {
  items: LookItem[];
  stepOf: (actionId: string) => number | undefined;
  onJump: (actionId: string) => void;
}) {
  return (
    <div style={{ padding: '0 4px' }}>
      {items.map((it) => (
        <div key={it.key} className="tb-row" style={{ display: 'flex', alignItems: 'flex-start', gap: 10, padding: '7px 10px', borderRadius: 6 }}>
          <span style={{ color: SEVERITY_COLOR[it.severity], display: 'flex', marginTop: 3, width: 13, justifyContent: 'center', flexShrink: 0 }}>
            {it.severity === 'info'
              ? <span style={{ width: 5, height: 5, borderRadius: '50%', background: 'currentColor', marginTop: 2 }} />
              : <AlertIcon size={13} />}
          </span>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontSize: 13, lineHeight: 1.45, color: 'var(--tb-text)' }}>{it.title}</div>
            {it.detail && (
              <div title={it.detail} style={{
                fontSize: 12, lineHeight: 1.45, marginTop: 1, color: 'var(--tb-text-muted)',
                fontFamily: it.detail.startsWith('“') ? undefined : 'var(--tb-mono-font)',
                overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
              }}>
                {it.detail}
              </div>
            )}
          </div>
          <span style={{ display: 'flex', gap: 2, flexShrink: 0 }}>
            {it.actionIds.map((id) => stepOf(id) && (
              <button key={id} className="tb-btn" onClick={() => onJump(id)} title="Show this step"
                style={{ height: 22, padding: '0 6px', fontSize: 11.5 }}>
                step {stepOf(id)}
              </button>
            ))}
          </span>
        </div>
      ))}
    </div>
  );
}

// ─── Changes ─────────────────────────────────────────────────────────────────

const VERIFY_COLOR: Record<Verification['status'], string> = {
  tested: 'var(--tb-green)', checked: 'var(--tb-text-muted)', failed: 'var(--tb-red)', unverified: 'var(--tb-amber)',
};

export function Changes({ changes, verification, actions, clickable }: {
  changes: FileChange[];
  verification: Map<string, Verification>;
  actions: ActionLike[];
  clickable: boolean;
}) {
  const [openPath, setOpenPath] = useState<string | null>(null);
  return (
    <div style={{ padding: '0 4px' }}>
      {changes.map((c) => {
        const name = c.path.split('/').pop() ?? c.path;
        const dir = c.path.slice(0, c.path.length - name.length - 1).replace(/^\/(?:Users|home)\/[^/]+/, '~');
        const v = verification.get(c.path) ?? { status: 'unverified' as const };
        const open = openPath === c.path;
        return (
          <div key={c.path}>
            <div
              className={`tb-row${open ? ' is-open' : ''}`}
              onClick={() => setOpenPath(open ? null : c.path)}
              style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '6px 10px', borderRadius: 6, cursor: 'pointer',
                background: open ? 'var(--tb-hover)' : undefined }}
            >
              <span className="tb-chevron" style={{ transform: open ? 'none' : 'rotate(-90deg)', color: 'var(--tb-text-dim)', width: 13, justifyContent: 'center' }}>
                <ChevronIcon size={10} />
              </span>
              <span style={{ minWidth: 0, flex: 1, display: 'flex', alignItems: 'baseline', gap: 8, overflow: 'hidden' }}>
                <span style={{ fontSize: 13, color: 'var(--tb-text)', whiteSpace: 'nowrap' }}>{name}</span>
                <span title={c.path} style={{ fontSize: 12, color: 'var(--tb-text-dim)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', direction: 'rtl', textAlign: 'left' }}>
                  {'‎' + dir + '‎'}
                </span>
              </span>
              <span title={v.by?.command} style={{ fontSize: 12, color: v.noTestImportsIt ? 'var(--tb-amber)' : VERIFY_COLOR[v.status], flexShrink: 0 }}>
                {summarizeVerify(v)}
              </span>
              <span style={{ fontSize: 12, fontVariantNumeric: 'tabular-nums', flexShrink: 0, minWidth: 54, textAlign: 'right' }}>
                {c.linesAdded > 0 && <span style={{ color: 'var(--tb-green)' }}>+{c.linesAdded}</span>}
                {c.linesRemoved > 0 && <span style={{ color: 'var(--tb-red)', marginLeft: 5 }}>−{c.linesRemoved}</span>}
              </span>
              <span title={c.kind === 'created' ? 'Added' : 'Modified'} style={{ width: 12, fontSize: 12, fontWeight: 600, color: c.kind === 'created' ? 'var(--tb-green)' : 'var(--tb-amber)' }}>
                {c.kind === 'created' ? 'A' : 'M'}
              </span>
            </div>
            <Collapse open={open}>
              <FileDiffs path={c.path} actions={actions} clickable={clickable} />
            </Collapse>
          </div>
        );
      })}
    </div>
  );
}

/** Every edit this prompt made to one file, in order. */
function FileDiffs({ path, actions, clickable }: { path: string; actions: ActionLike[]; clickable: boolean }) {
  const diffs = useMemo(() => {
    const out: { old: string; new: string }[] = [];
    for (const c of flatCalls(actions)) {
      if (editedPath(c) !== path) continue;
      const i = c.toolInput ?? {};
      if (Array.isArray(i.edits)) for (const e of i.edits as { old_string?: string; new_string?: string }[]) out.push({ old: e.old_string ?? '', new: e.new_string ?? '' });
      else if (typeof i.content === 'string') out.push({ old: '', new: i.content });
      else if (typeof i.new_string === 'string') out.push({ old: typeof i.old_string === 'string' ? i.old_string : '', new: i.new_string });
    }
    return out;
  }, [path, actions]);
  return (
    <div style={{ padding: '4px 10px 12px 33px', display: 'flex', flexDirection: 'column', gap: 6 }}>
      {diffs.map((d, i) => <DiffViewer key={i} oldText={d.old} newText={d.new} maxHeight={220} />)}
      {clickable && (
        <button className="tb-btn" style={{ alignSelf: 'flex-start', height: 24, padding: '0 8px', fontSize: 12, marginLeft: -8 }}
          onClick={() => vscode.postMessage({ type: 'open_file', filePath: path })}>
          Open file
        </button>
      )}
    </div>
  );
}

// ─── Notes (decisions & assumptions) ─────────────────────────────────────────

export function Notes({ items }: { items: LedgerItemUI[] }) {
  return (
    <div style={{ padding: '0 14px' }}>
      {items.map((it, i) => (
        <div key={i} style={{ display: 'flex', gap: 10, padding: '5px 0', fontSize: 12.5, lineHeight: 1.5 }}>
          <span style={{ width: 74, flexShrink: 0, color: 'var(--tb-text-dim)' }}>{it.kind === 'assumption' ? 'Assumed' : 'Decided'}</span>
          <span style={{ color: 'var(--tb-text-muted)' }}>{it.text}</span>
        </div>
      ))}
    </div>
  );
}
