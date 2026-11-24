import * as fs from 'fs';
import * as path from 'path';
import type { TraceSession } from './traceStore';
import { sessionTitle } from './promptText';

/**
 * Disk persistence for finished (and in-flight) sessions. One JSON file per
 * session in <globalStorage>/sessions/, capped at MAX_ARCHIVED — history must
 * survive window reloads, but never grow unbounded.
 */

export const MAX_ARCHIVED = 50;

export interface ArchivedSessionMeta {
  id:           string;
  label:        string;
  startedAt:    number;
  endedAt:      number;
  nodeCount:    number;
  /** First user prompt — the session's title (derived, so old archives get one too). */
  title?:       string;
  errorCount:   number;
  anomalyCount: number;
  tokens?:      number;
}

/** The serialized shape mirrors what postSessionUpdate sends to the webview —
 *  raw events are dropped to keep files small; nodes are enough to render. */
export interface ArchivedSession extends ArchivedSessionMeta {
  stopped:         boolean;
  nodes:           TraceSession['nodes'];
  anomalyHistory:  TraceSession['anomalyHistory'];
  aiSummary?:      string;
  cwd?:            string;
  plan?:           TraceSession['plan'];
  ledger?:         TraceSession['ledger'];
  turnEnds?:       TraceSession['turnEnds'];
}

/** Mirror of the webview's isExpectedStumble (payloadParser.ts): Read on a
 *  directory is a probe the agent recovers from itself, not a counted error —
 *  the history-rail badge must agree with the counts inside the session. */
function isExpectedStumble(n: {
  toolName: string; detail?: string; toolInput?: Record<string, unknown>;
}): boolean {
  if (n.toolName !== 'Read') return false;
  if (n.detail && /EISDIR|is a directory|illegal operation on a directory/i.test(n.detail)) return true;
  const p = (n.toolInput?.file_path ?? n.toolInput?.path) as string | undefined;
  const last = p?.split('/').filter(Boolean).pop() ?? '';
  return !!p && last !== '' && !last.includes('.') && !n.detail?.trim();
}

function fileFor(dir: string, id: string): string {
  // Session ids come from Claude Code (uuid-ish) but sanitize defensively.
  return path.join(dir, `${id.replace(/[^\w.-]/g, '_')}.json`);
}

export function serializeSession(session: TraceSession): ArchivedSession {
  const realNodes = session.nodes.filter((n) => !n.toolName.startsWith('__'));
  return {
    id:           session.id,
    label:        session.label,
    startedAt:    session.startedAt,
    endedAt:      Date.now(),
    nodeCount:    realNodes.length,
    errorCount:   realNodes.filter((n) => n.status === 'error' && !isExpectedStumble(n)).length,
    anomalyCount: session.anomalyHistory.length,
    tokens:       session.contextTokens,
    stopped:      session.stopped,
    nodes:        session.nodes,
    anomalyHistory: session.anomalyHistory,
    aiSummary:    session.aiSummary,
    cwd:          session.cwd,
    plan:         session.plan,
    ledger:       session.ledger,
    turnEnds:     session.turnEnds,
  };
}

export function saveSession(dir: string, session: TraceSession): void {
  const realNodes = session.nodes.filter((n) => !n.toolName.startsWith('__'));
  if (realNodes.length === 0) return; // never archive empty sessions
  fs.mkdirSync(dir, { recursive: true });
  const data = serializeSession(session);
  fs.writeFileSync(fileFor(dir, session.id), JSON.stringify(data), 'utf8');
  pruneOldest(dir, MAX_ARCHIVED);
}

export function listSessions(dir: string): ArchivedSessionMeta[] {
  let files: string[];
  try {
    files = fs.readdirSync(dir).filter((f) => f.endsWith('.json'));
  } catch {
    return [];
  }
  const metas: ArchivedSessionMeta[] = [];
  for (const f of files) {
    try {
      const raw = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')) as ArchivedSession;
      metas.push({
        id:           raw.id,
        label:        raw.label,
        startedAt:    raw.startedAt,
        endedAt:      raw.endedAt,
        nodeCount:    raw.nodeCount,
        title:        sessionTitle(raw.nodes ?? []) ?? undefined,
        errorCount:   raw.errorCount,
        anomalyCount: raw.anomalyCount,
        tokens:       raw.tokens,
      });
    } catch {
      // corrupt file — skip, don't crash the extension
    }
  }
  return metas.sort((a, b) => b.startedAt - a.startedAt);
}

export function loadSession(dir: string, id: string): ArchivedSession | null {
  try {
    return JSON.parse(fs.readFileSync(fileFor(dir, id), 'utf8')) as ArchivedSession;
  } catch {
    return null;
  }
}

export function pruneOldest(dir: string, keep: number): void {
  const metas = listSessions(dir); // newest first
  for (const meta of metas.slice(keep)) {
    try {
      fs.unlinkSync(fileFor(dir, meta.id));
    } catch {
      // already gone — fine
    }
    try { fs.unlinkSync(reviewFileFor(dir, meta.id)); } catch { /* none saved */ }
  }
}

// ─── Saved review (net change) ───────────────────────────────────────────────

export interface ReviewFileData { path: string; baseline: string | null; current: string | null }

const REVIEW_FILE_MAX  = 512 * 1024;
const REVIEW_TOTAL_MAX = 4 * 1024 * 1024;

function reviewFileFor(dir: string, id: string): string {
  return path.join(dir, `${id.replace(/[^\w.-]/g, '_')}.review`);
}

/**
 * Pair every baselined file's pre-edit snapshot with its content NOW, and
 * save it next to the archive. Called at the end of each turn, so History
 * can show a past session's exact net change even after the files moved on.
 * Bounded per file and per session; files over the cap are listed without
 * content.
 */
export function saveReview(dir: string, session: TraceSession): void {
  const baselines = session.baselines ?? {};
  const entries = Object.entries(baselines);
  if (!entries.length) return;
  let total = 0;
  const files: ReviewFileData[] = [];
  for (const [p, b] of entries) {
    let current: string | null = null;
    try {
      const st = fs.statSync(p);
      if (st.isFile() && st.size <= REVIEW_FILE_MAX) current = fs.readFileSync(p, 'utf8');
    } catch { current = null; }
    const size = (b.content?.length ?? 0) + (current?.length ?? 0);
    if (total + size > REVIEW_TOTAL_MAX) { files.push({ path: p, baseline: null, current: null }); continue; }
    total += size;
    files.push({ path: p, baseline: b.content, current });
  }
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(reviewFileFor(dir, session.id), JSON.stringify({ savedAt: Date.now(), files }), 'utf8');
}

export function loadReview(dir: string, id: string): ReviewFileData[] | null {
  try {
    return (JSON.parse(fs.readFileSync(reviewFileFor(dir, id), 'utf8')) as { files: ReviewFileData[] }).files;
  } catch {
    return null;
  }
}
