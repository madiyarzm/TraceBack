/**
 * Real-session eval: every archived TraceBack session whose Claude Code
 * transcript still exists on this machine is
 *   1. replayed through the CURRENT traceStore (what this branch would show), and
 *   2. compared with what the installed build actually recorded live (archive),
 * both graded against ground truth derived from the transcript.
 *
 * Output: a table in the console and eval/results/latest.md (gitignored —
 * it quotes your own prompts and agent text). See eval/README.md.
 */
import { describe, expect, it, vi } from 'vitest';

vi.mock('vscode', () => ({
  EventEmitter: class {
    private l: Array<(v: unknown) => void> = [];
    event = (cb: (v: unknown) => void) => { this.l.push(cb); return { dispose: () => {} }; };
    fire = (v: unknown) => this.l.forEach((cb) => cb(v));
    dispose = () => { this.l = []; };
  },
}));

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
  buildReference, readTranscript, replay, score, summarize, RefCall, ReplayOutput, Scored,
} from './harness';

const ARCHIVE = process.env.TB_ARCHIVE_DIR ??
  path.join(os.homedir(), 'Library/Application Support/Code/User/globalStorage/madiyarzhunussov.traceback-ai/sessions');
const PROJECTS = path.join(os.homedir(), '.claude', 'projects');
const OUT = path.join(__dirname, 'results');

function findTranscript(sessionId: string): string | null {
  if (!fs.existsSync(PROJECTS)) return null;
  for (const dir of fs.readdirSync(PROJECTS)) {
    const p = path.join(PROJECTS, dir, `${sessionId}.jsonl`);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

const canon = (v: unknown): string =>
  JSON.stringify(v, (_k, x) => (x && typeof x === 'object' && !Array.isArray(x)
    ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => a.localeCompare(b))) : x));

/** What the installed build recorded live, aligned to reference calls by
 *  tool name + identical input, in order. */
function shownFromArchive(nodes: any[], calls: RefCall[]): ReplayOutput['shown'] {
  const shown: ReplayOutput['shown'] = new Map();
  let ptr = 0;
  const take = (name: string, input: unknown, intent: string | null, task: string | null) => {
    const key = canon(input ?? {});
    for (let j = ptr; j < calls.length && j < ptr + 40; j++) {
      if (calls[j].name === name && canon(calls[j].input) === key) {
        shown.set(calls[j].id, { intent, task });
        ptr = j + 1;
        return;
      }
    }
  };
  for (const n of nodes) {
    if (typeof n.toolName !== 'string' || n.toolName.startsWith('__')) continue;
    if (n.isBatch && Array.isArray(n.batchItems)) {
      for (const b of n.batchItems) take(n.toolName, b.toolInput, b.intent ?? null, n.objective ?? null);
    } else {
      take(n.toolName, n.toolInput, n.intent ?? null, n.objective ?? null);
    }
  }
  return shown;
}

interface Row { id: string; label: string; current: Scored; live: Scored | null; refCalls: number; skippedTasks: number }

/** Plan items the agent completed without ever marking in_progress — their
 *  actions are unattributable by construction (agent behavior, not a bug). */
function skippedTasks(calls: RefCall[]): number {
  const seen = new Map<string, Set<string>>();
  for (const c of calls) {
    if (c.name === 'TodoWrite' && Array.isArray((c.input as any).todos)) {
      for (const t of (c.input as any).todos) {
        if (!seen.has(t.content)) seen.set(t.content, new Set());
        seen.get(t.content)!.add(t.status);
      }
    }
    if (c.name === 'TaskUpdate') {
      const k = String((c.input as any).taskId);
      if (!seen.has(k)) seen.set(k, new Set());
      seen.get(k)!.add((c.input as any).status);
    }
  }
  return [...seen.values()].filter((s) => s.has('completed') && !s.has('in_progress')).length;
}

describe('real sessions', () => {
  it('replays every archived session that still has a transcript', async () => {
    if (!fs.existsSync(ARCHIVE)) {
      console.log(`No archive at ${ARCHIVE} — nothing to evaluate.`);
      return;
    }
    const rows: Row[] = [];
    for (const f of fs.readdirSync(ARCHIVE).filter((x) => x.endsWith('.json'))) {
      const archived = JSON.parse(fs.readFileSync(path.join(ARCHIVE, f), 'utf-8'));
      const tpath = findTranscript(archived.id);
      if (!tpath) continue;
      const lines = readTranscript(tpath);
      const calls = buildReference(lines);
      if (calls.length === 0) continue;
      const replayed = await replay(lines, calls, `eval-${archived.id.slice(0, 6)}`);
      const live = shownFromArchive(archived.nodes ?? [], calls);
      rows.push({
        id: archived.id,
        label: archived.label ?? '',
        refCalls: calls.length,
        current: score(calls, replayed.shown),
        live: live.size ? score(calls, live) : null,
        skippedTasks: skippedTasks(calls),
      });
    }

    const total = (pick: (r: Row) => Scored | null): Scored | null => {
      const parts = rows.map(pick).filter((x): x is Scored => !!x);
      if (!parts.length) return null;
      const t: Scored = JSON.parse(JSON.stringify(parts[0]));
      t.examples = parts.flatMap((p) => p.examples);
      for (const p of parts.slice(1)) {
        for (const k of Object.keys(t.intent) as (keyof Scored['intent'])[]) t.intent[k] += p.intent[k];
        for (const k of Object.keys(t.task) as (keyof Scored['task'])[]) t.task[k] += p.task[k];
        t.siblingGap += p.siblingGap; t.calls += p.calls; t.planCalls += p.planCalls;
      }
      return t;
    };
    const cur = total((r) => r.current);
    const liv = total((r) => r.live);

    const md: string[] = [
      `# TraceBack eval — ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`,
      '',
      `${rows.length} sessions with transcripts · ${cur?.calls ?? 0} actions graded (plan-tool calls excluded)`,
      '',
      '| | intent recall | intent precision | task accuracy |',
      '|---|---|---|---|',
    ];
    if (cur) { const s = summarize(cur); md.push(`| **current code (replay)** | ${s.intentRecall} | ${s.intentPrecision} | ${s.taskAccuracy} |`); }
    if (liv) { const s = summarize(liv); md.push(`| installed build (recorded live) | ${s.intentRecall} | ${s.intentPrecision} | ${s.taskAccuracy} |`); }
    md.push('', '## Breakdown (current code)', '', '```', JSON.stringify({ intent: cur?.intent, task: cur?.task, siblingGap: cur?.siblingGap }, null, 2), '```');
    if (liv) md.push('', '## Breakdown (installed build, live)', '', '```', JSON.stringify({ intent: liv.intent, task: liv.task }, null, 2), '```');
    md.push('', '## Per session', '', '| session | project | actions | intent recall | intent precision | task acc. | tasks never marked in_progress |', '|---|---|---|---|---|---|---|');
    for (const r of rows) {
      const s = summarize(r.current);
      md.push(`| ${r.id.slice(0, 8)} | ${r.label} | ${r.current.calls} | ${s.intentRecall} | ${s.intentPrecision} | ${s.taskAccuracy} | ${r.skippedTasks} |`);
    }
    md.push('', '## Failure examples (current code)', '');
    for (const e of cur?.examples ?? []) {
      md.push(`- **${e.kind}** \`${e.tool}\` — expected: ${JSON.stringify(e.expected)} · shown: ${JSON.stringify(e.got)}`);
    }
    fs.mkdirSync(OUT, { recursive: true });
    fs.writeFileSync(path.join(OUT, 'latest.md'), md.join('\n') + '\n');
    console.log('\n' + md.slice(0, 12).join('\n') + `\n\nFull report: ${path.join(OUT, 'latest.md')}\n`);

    expect(rows.length).toBeGreaterThanOrEqual(0);
  });
});
