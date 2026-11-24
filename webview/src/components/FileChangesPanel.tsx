import { useMemo, useState } from 'react';
import { TimelineNode } from './TimelineCard';
import {
  computeFileChanges, computeTouched, summarizeChanges, summarizeTouched,
  TouchedFile, verifyChanges, VerifyStatus,
} from '../fileChanges';
import { ChevronIcon } from './Icons';
import Collapse from './Collapse';
import vscode from '../vscodeApi';

interface Props {
  nodes: TimelineNode[];
  /** Archived sessions are read-only — file paths may no longer exist. */
  clickable?: boolean;
  /** Start expanded (panel) or collapsed (sidebar). */
  defaultOpen?: boolean;
}

/**
 * "What did the agent do to my codebase?" — the most concrete output of any
 * session, derived from Edit/Write nodes. Rows open the file in the editor.
 */
export default function FileChangesPanel({ nodes, clickable = true, defaultOpen = false }: Props) {
  const [open, setOpen] = useState(defaultOpen);
  const [pickedMode, setMode] = useState<'changes' | 'touched'>('changes');
  const changes  = useMemo(() => computeFileChanges(nodes), [nodes]);
  const verified = useMemo(() => verifyChanges(nodes), [nodes]);
  const touched  = useMemo(() => computeTouched(nodes), [nodes]);
  // A read-only session has no changes yet — show the touched map instead.
  const mode = changes.length === 0 ? 'touched' : pickedMode;

  if (changes.length === 0 && touched.length === 0) return null;

  const groups = groupByFolder(changes.map((c) => c.path));
  const statuses = changes.map((c) => verified.get(c.path) ?? 'unverified');
  const failed    = statuses.filter((v) => v === 'failed').length;
  const unchecked = statuses.filter((v) => v === 'unverified').length;
  // Mark only the exceptions: all-green says so once, not on every row.
  const verifyNote =
    failed > 0 ? { text: `${failed} failing a check`, color: 'var(--tb-red)' }
    : unchecked === changes.length ? { text: 'Not checked after the last edit', color: 'var(--tb-text-muted)' }
    : unchecked > 0 ? { text: `${unchecked} not checked after the last edit`, color: 'var(--tb-amber)' }
    : { text: 'All checked after the last edit', color: 'var(--tb-green)' };
  const markRow = (status: VerifyStatus) =>
    status === 'failed' || (status === 'unverified' && unchecked < changes.length);

  return (
    <div style={{ fontFamily: 'var(--tb-ui-font)', padding: '10px 0 16px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '0 16px 8px' }}>
        <button
          className="tb-btn"
          onClick={() => setOpen((v) => !v)}
          style={{ height: 26, marginLeft: -8, padding: '0 8px', color: 'var(--tb-text)', fontWeight: 600, fontSize: 12.5 }}
        >
          <span className="tb-chevron" style={{ transform: open ? 'none' : 'rotate(-90deg)', color: 'var(--tb-text-dim)' }}>
            <ChevronIcon size={11} />
          </span>
          {mode === 'changes' ? summarizeChanges(changes) : summarizeTouched(touched)}
        </button>
        <span style={{ flex: 1 }} />
        {changes.length > 0 && (['changes', 'touched'] as const).map((m) => (
          <button
            key={m}
            className="tb-btn"
            aria-pressed={mode === m}
            onClick={() => setMode(m)}
            style={{ height: 24, padding: '0 8px', fontSize: 12 }}
          >
            {m === 'changes' ? 'Changed' : 'All'}
          </button>
        ))}
      </div>

      <Collapse open={open}>
        {mode === 'touched' ? (
          <TouchedTree touched={touched} clickable={clickable} />
        ) : (
          <div>
            <div style={{ padding: '0 16px 10px', fontSize: 12, color: verifyNote.color }}>
              {verifyNote.text}
            </div>
            {groups.map((g) => (
              <div key={g.dir} style={{ marginBottom: 8 }}>
                <div
                  title={g.dir}
                  style={{
                    padding: '2px 16px', fontSize: 11.5, color: 'var(--tb-text-dim)',
                    overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                  }}
                >
                  {g.label}
                </div>
                {g.paths.map((path) => {
                  const c = changes.find((x) => x.path === path)!;
                  const status = verified.get(path) ?? 'unverified';
                  return (
                    <div
                      key={path}
                      className={clickable ? 'tb-row' : undefined}
                      onClick={() => clickable && vscode.postMessage({ type: 'open_file', filePath: path })}
                      title={clickable ? `Open ${path}` : path}
                      style={{
                        display: 'flex', alignItems: 'center', gap: 8,
                        margin: '0 8px', padding: '0 8px', height: 26, borderRadius: 5,
                        fontSize: 12.5,
                        cursor: clickable ? 'pointer' : 'default',
                      }}
                    >
                      <span style={{
                        flex: 1, minWidth: 0, color: 'var(--tb-text)',
                        overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                      }}>
                        {path.split('/').pop()}
                      </span>
                      {markRow(status) && (
                        <span title={VERIFY_STYLE[status].title} style={{ fontSize: 11.5, color: status === 'failed' ? 'var(--tb-red)' : 'var(--tb-amber)' }}>
                          {status === 'failed' ? 'failing' : 'unchecked'}
                        </span>
                      )}
                      <span style={{ fontSize: 11.5, fontVariantNumeric: 'tabular-nums', color: 'var(--tb-text-dim)' }}>
                        {c.linesAdded > 0 && <span style={{ color: 'var(--tb-green)' }}>+{c.linesAdded}</span>}
                        {c.linesRemoved > 0 && <span style={{ color: 'var(--tb-red)', marginLeft: 5 }}>−{c.linesRemoved}</span>}
                      </span>
                      <span
                        title={c.kind === 'created' ? 'Added' : 'Modified'}
                        style={{
                          width: 12, textAlign: 'center', fontSize: 11.5, fontWeight: 600,
                          color: c.kind === 'created' ? 'var(--tb-green)' : 'var(--tb-amber)',
                        }}
                      >
                        {c.kind === 'created' ? 'A' : 'M'}
                      </span>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        )}
      </Collapse>
    </div>
  );
}

/** Home → "~", for display only. */
export function tildify(path: string): string {
  return path.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, '~');
}

/** Group file paths by folder, labeled relative to their common root. */
function groupByFolder(paths: string[]): { dir: string; label: string; paths: string[] }[] {
  const dirOf = (p: string) => p.slice(0, p.lastIndexOf('/'));
  const dirs = paths.map(dirOf);
  let common = dirs[0] ?? '';
  for (const d of dirs) {
    while (common && !(d === common || d.startsWith(common + '/'))) common = common.slice(0, common.lastIndexOf('/'));
  }
  const map = new Map<string, string[]>();
  for (const p of paths) {
    const d = dirOf(p);
    if (!map.has(d)) map.set(d, []);
    map.get(d)!.push(p);
  }
  const root = tildify(common).split('/').pop() || tildify(common);
  return Array.from(map.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([dir, ps]) => ({
      dir,
      label: dir === common ? root : `${root}/${dir.slice(common.length + 1)}`,
      paths: ps.sort((a, b) => a.localeCompare(b)),
    }));
}

// ── Touched tree ──────────────────────────────────────────────────────────────

const TOUCH_COLOR: Record<TouchedFile['kind'], string> = {
  read:     '#58a6ff',
  modified: '#d29922',
  created:  '#3fb950',
};

interface TreeRow {
  depth:  number;
  name:   string;
  path?:  string;                   // set for files (clickable)
  kind?:  TouchedFile['kind'];
}

/** Flatten touched paths into indented rows under their common root, folding
 *  single-child directory chains ("src/components/…") GitHub-style. */
function buildTreeRows(touched: TouchedFile[]): TreeRow[] {
  if (touched.length === 0) return [];

  interface Dir { dirs: Map<string, Dir>; files: { name: string; t: TouchedFile }[] }
  const mkDir = (): Dir => ({ dirs: new Map(), files: [] });

  // Common root: shared leading segments across all paths.
  const split = touched.map((t) => t.path.split('/').filter(Boolean));
  let common = split[0].slice(0, -1);
  for (const segs of split) {
    let i = 0;
    while (i < common.length && i < segs.length - 1 && common[i] === segs[i]) i++;
    common = common.slice(0, i);
  }

  const root = mkDir();
  touched.forEach((t, idx) => {
    const segs = split[idx].slice(common.length);
    let dir = root;
    for (const seg of segs.slice(0, -1)) {
      if (!dir.dirs.has(seg)) dir.dirs.set(seg, mkDir());
      dir = dir.dirs.get(seg)!;
    }
    dir.files.push({ name: segs[segs.length - 1] ?? t.path, t });
  });

  const rows: TreeRow[] = [];
  function walk(dir: Dir, depth: number, prefix: string): void {
    for (const [name, sub] of Array.from(dir.dirs.entries()).sort(([a], [b]) => a.localeCompare(b))) {
      // Fold chains: dir with exactly one subdir and no files merges downward.
      let label = prefix + name;
      let cur = sub;
      while (cur.files.length === 0 && cur.dirs.size === 1) {
        const [childName, child] = cur.dirs.entries().next().value as [string, Dir];
        label += '/' + childName;
        cur = child;
      }
      rows.push({ depth, name: (depth === 0 ? tildify('/' + label).replace(/^\//, '') : label) + '/' });
      walk(cur, depth + 1, '');
    }
    for (const f of dir.files.sort((a, b) => a.name.localeCompare(b.name))) {
      rows.push({ depth, name: f.name, path: f.t.path, kind: f.t.kind });
    }
  }
  walk(root, 0, '');
  return rows;
}

function TouchedTree({ touched, clickable }: { touched: TouchedFile[]; clickable: boolean }) {
  const rows = useMemo(() => buildTreeRows(touched), [touched]);

  return (
    <div style={{ padding: '2px 0 6px' }}>
      {rows.map((row, i) => (
        <div
          key={i}
          onClick={() => clickable && row.path &&
            vscode.postMessage({ type: 'open_file', filePath: row.path })}
          title={row.path}
          className={clickable && row.path ? 'tb-row' : undefined}
          style={{
            display: 'flex', alignItems: 'center', gap: 7,
            margin: '0 8px', borderRadius: 5,
            padding: `3px 8px 3px ${8 + row.depth * 14}px`,
            cursor: clickable && row.path ? 'pointer' : 'default',
          }}
        >
          {row.kind ? (
            <span style={{
              width: 7, height: 7, borderRadius: '50%', flexShrink: 0,
              background: TOUCH_COLOR[row.kind],
              opacity: row.kind === 'read' ? 0.55 : 1,
            }} />
          ) : (
            <span style={{ width: 7, flexShrink: 0 }} />
          )}
          <span style={{
            fontSize: 12,
            fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
            color: row.kind ? 'var(--tb-text)' : 'var(--tb-text-dim)',
            overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
          }}>
            {row.name}
          </span>
          {row.kind && row.kind !== 'read' && (
            <span style={{
              fontSize: 11, fontWeight: 500,
              color: TOUCH_COLOR[row.kind], flexShrink: 0, marginLeft: 'auto',
            }}>
              {row.kind}
            </span>
          )}
        </div>
      ))}
    </div>
  );
}

const VERIFY_STYLE: Record<VerifyStatus, { label: string; color: string; title: string }> = {
  verified: {
    label: '✓ verified', color: 'var(--tb-green)',
    title: 'A check command ran after the last edit to this file and succeeded',
  },
  failed: {
    label: '✗ check failed', color: 'var(--tb-red)',
    title: 'The latest check after this file\'s last edit failed',
  },
  unverified: {
    label: 'not checked', color: 'var(--tb-text-dim)',
    title: 'No test/build/lint command ran after the last edit to this file',
  },
};

