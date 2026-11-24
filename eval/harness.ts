/**
 * Eval harness for TraceBack's two inference features:
 *
 *   • INTENT — the "why" line under an action card: the assistant text the
 *     agent wrote right before the tool call (src/tokenReader.ts).
 *   • TASK   — which plan task an action is filed under: the task that was
 *     in_progress when it ran (src/traceStore.ts, `objective`).
 *
 * Ground truth comes from a Claude Code transcript (JSONL), which records the
 * exact text and plan-tool calls in order — independent of TraceBack's hook
 * stream. The harness REPLAYS the transcript through the real traceStore as
 * hook events, growing the transcript file step by step exactly like a live
 * session, then scores what TraceBack produced against the ground truth.
 *
 * Callers must mock 'vscode' (see eval/*.eval.ts and test/*.golden.test.ts).
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { traceStore, TraceEvent, TraceNode } from '../src/traceStore';
import { meaningfulIntent } from '../src/tokenReader';

// ─── transcript model ────────────────────────────────────────────────────────

export interface TranscriptLine {
  raw: string;
  json: Record<string, any>;
}

export interface RefCall {
  /** tool_use id from the transcript. */
  id: string;
  name: string;
  input: Record<string, unknown>;
  /** Assistant message this call belongs to (parallel calls share one). */
  messageId: string;
  /** Index of the LAST transcript line of that message — the transcript is
   *  at least this long when the call's PostToolUse fires. */
  lastLineOfMessage: number;
  /** Tool result text + error flag, if the transcript has them. */
  result?: string;
  isError?: boolean;
  /** Ground-truth intent under TraceBack's own rule: the directly preceding
   *  text block, run through meaningfulIntent; null when another tool_use sits
   *  between (the sibling already carries it). */
  refIntent: string | null;
  /** Nearest preceding text in the same turn, ignoring the sibling rule —
   *  used to measure how many calls show no reason by design. */
  turnText: string | null;
  /** Ground-truth task: the in_progress plan item (activeForm ?? content)
   *  when this call ran; null when nothing was in progress. */
  refTask: string | null;
  isPlanTool: boolean;
}

export const PLAN_TOOLS = new Set(['TodoWrite', 'TaskCreate', 'TaskUpdate']);

export function readTranscript(file: string): TranscriptLine[] {
  const out: TranscriptLine[] = [];
  for (const raw of fs.readFileSync(file, 'utf-8').split('\n')) {
    if (!raw.trim()) continue;
    try { out.push({ raw, json: JSON.parse(raw) }); } catch { /* partial line */ }
  }
  return out;
}

function resultText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content.map((c) => (typeof c?.text === 'string' ? c.text : '')).join('\n');
  }
  return '';
}

interface PlanItem { id?: string; content: string; activeForm?: string; status: string }

/** Ground truth for every main-chain tool call in a transcript. */
export function buildReference(lines: TranscriptLine[]): RefCall[] {
  // Tool results (from user lines) by tool_use id.
  const results = new Map<string, { text: string; isError: boolean }>();
  for (const { json } of lines) {
    if (json.type !== 'user' || json.isSidechain) continue;
    const content = json.message?.content;
    if (!Array.isArray(content)) continue;
    for (const b of content) {
      if (b?.type === 'tool_result' && typeof b.tool_use_id === 'string') {
        results.set(b.tool_use_id, { text: resultText(b.content), isError: b.is_error === true });
      }
    }
  }

  // Last line index of each assistant message.
  const lastLine = new Map<string, number>();
  lines.forEach(({ json }, i) => {
    if (json.type === 'assistant' && !json.isSidechain && json.message?.id) lastLine.set(json.message.id, i);
  });

  const calls: RefCall[] = [];
  let prev: { kind: 'text'; text: string } | { kind: 'tool' } | null = null;
  let turnText: string | null = null;
  let plan: PlanItem[] = [];

  const activeTask = (): string | null => {
    const cur = plan.find((p) => p.status === 'in_progress');
    return cur ? (cur.activeForm ?? cur.content) : null;
  };

  lines.forEach(({ json }, lineIdx) => {
    if (json.isSidechain) return;
    // A real user prompt starts a new turn: no text carries across it.
    if (json.type === 'user') {
      const c = json.message?.content;
      const isPrompt = !json.isMeta && (typeof c === 'string' || (Array.isArray(c) && !c.some((b: any) => b?.type === 'tool_result')));
      if (isPrompt) { prev = null; turnText = null; }
      return;
    }
    if (json.type !== 'assistant') return;
    const content = json.message?.content;
    if (!Array.isArray(content)) return;
    for (const b of content) {
      if (b?.type === 'text' && typeof b.text === 'string') {
        prev = { kind: 'text', text: b.text };
        turnText = b.text;
      } else if (b?.type === 'tool_use') {
        const name: string = b.name ?? 'Unknown';
        const input = (b.input ?? {}) as Record<string, unknown>;
        const res = results.get(b.id);
        const isPlanTool = PLAN_TOOLS.has(name);
        calls.push({
          id: b.id,
          name,
          input,
          messageId: json.message?.id ?? `line-${lineIdx}`,
          lastLineOfMessage: lastLine.get(json.message?.id) ?? lineIdx,
          result: res?.text,
          isError: res?.isError,
          refIntent: prev?.kind === 'text' ? meaningfulIntent(prev.text) : null,
          turnText: turnText ? meaningfulIntent(turnText) : null,
          // The task in progress BEFORE this call's own plan update applies.
          refTask: activeTask(),
          isPlanTool,
        });
        prev = { kind: 'tool' };
        if (isPlanTool) plan = applyPlan(plan, name, input, res?.text);
      }
    }
  });
  return calls;
}

function applyPlan(plan: PlanItem[], name: string, input: any, result?: string): PlanItem[] {
  if (name === 'TodoWrite' && Array.isArray(input?.todos)) {
    return input.todos
      .filter((t: any) => typeof t?.content === 'string')
      .map((t: any) => ({ content: t.content, activeForm: t.activeForm, status: t.status ?? 'pending' }));
  }
  if (name === 'TaskCreate' && typeof input?.subject === 'string') {
    const id = /#(\d+)/.exec(result ?? '')?.[1];
    return [...plan, { id, content: input.subject, activeForm: input.activeForm, status: 'pending' }];
  }
  if (name === 'TaskUpdate') {
    const id = String(input?.taskId ?? '').replace(/^#/, '');
    if (input?.status === 'deleted') return plan.filter((p) => p.id !== id);
    return plan.map((p) => p.id !== id ? p : {
      ...p,
      status: input?.status ?? p.status,
      activeForm: input?.activeForm ?? p.activeForm,
      content: input?.subject ?? p.content,
    });
  }
  return plan;
}

// ─── replay through the real store ───────────────────────────────────────────

export interface ReplayOutput {
  /** Per reference call: what TraceBack showed. */
  shown: Map<string, { intent: string | null; task: string | null }>;
  nodes: TraceNode[];
}

const settle = () => new Promise((r) => setTimeout(r, 4));

/**
 * Feed the transcript to traceStore as Claude Code's hooks would: for each
 * assistant message, PreToolUse for its calls in order, then PostToolUse in
 * the order their results arrive. Before each message the replay transcript
 * is extended to the end of that message, which is what the live transcript
 * holds when the message's PostToolUse hooks fire.
 */
export async function replay(lines: TranscriptLine[], calls: RefCall[], label = 'eval'): Promise<ReplayOutput> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tb-eval-'));
  const file = path.join(dir, 'transcript.jsonl');
  fs.writeFileSync(file, '');
  const sid = `${label}-${Math.random().toString(36).slice(2, 8)}`;
  let seq = 0;
  let written = -1;
  const preIdOf = new Map<string, string>();

  const emit = (e: Omit<TraceEvent, 'id' | 'sessionId' | 'timestamp' | 'transcriptPath'>) => {
    const id = `${sid}-e${++seq}`;
    traceStore.addEvent({ ...e, id, sessionId: sid, timestamp: 1_700_000_000_000 + seq * 1000, transcriptPath: file });
    return id;
  };
  const writeUpTo = (lineIdx: number) => {
    if (lineIdx <= written) return;
    fs.appendFileSync(file, lines.slice(written + 1, lineIdx + 1).map((l) => l.raw).join('\n') + '\n');
    written = lineIdx;
  };

  // Group calls by message, keeping transcript order.
  const groups: RefCall[][] = [];
  for (const c of calls) {
    const g = groups[groups.length - 1];
    if (g && g[0].messageId === c.messageId) g.push(c); else groups.push([c]);
  }

  // Prompts that precede each group (so chapters exist, like a real session).
  const promptLines = lines
    .map((l, i) => ({ l, i }))
    .filter(({ l }) => l.json.type === 'user' && !l.json.isSidechain && !l.json.isMeta &&
      (typeof l.json.message?.content === 'string' ||
       (Array.isArray(l.json.message?.content) && !l.json.message.content.some((b: any) => b?.type === 'tool_result'))));
  let promptPtr = 0;

  for (const group of groups) {
    const firstLine = lines.findIndex((l) => l.json.message?.id === group[0].messageId);
    while (promptPtr < promptLines.length && promptLines[promptPtr].i < firstLine) {
      const c = promptLines[promptPtr].l.json.message?.content;
      const text = typeof c === 'string' ? c : (c ?? []).map((b: any) => b?.text ?? '').join('\n');
      if (text.trim()) emit({ kind: 'user_prompt', toolResponse: text });
      promptPtr++;
    }

    writeUpTo(group[0].lastLineOfMessage);
    for (const c of group) {
      preIdOf.set(c.id, emit({ kind: 'pre_tool_use', toolName: c.name, toolInput: c.input }));
    }
    // Results arrive in completion order; the transcript records that order.
    const byResult = [...group].sort((a, b) => resultLine(lines, a.id) - resultLine(lines, b.id));
    for (const c of byResult) {
      emit({ kind: 'post_tool_use', toolName: c.name, toolInput: c.input, toolResponse: c.result ?? 'ok', isError: c.isError });
      await settle(); await settle(); // let the async transcript read land
    }
  }
  await settle(); await settle();

  const session = traceStore.getSession(sid)!;
  const shown = new Map<string, { intent: string | null; task: string | null }>();
  const eventById = new Map(session.events.map((e) => [e.id, e]));
  const nodeOfEvent = new Map<string, TraceNode>();
  for (const n of session.nodes) for (const id of n.eventIds) nodeOfEvent.set(id, n);
  for (const c of calls) {
    const pre = preIdOf.get(c.id);
    if (!pre) continue;
    shown.set(c.id, {
      intent: eventById.get(pre)?.intent ?? null,
      task: nodeOfEvent.get(pre)?.objective ?? null,
    });
  }
  fs.rmSync(dir, { recursive: true, force: true });
  return { shown, nodes: session.nodes };
}

function resultLine(lines: TranscriptLine[], toolUseId: string): number {
  const i = lines.findIndex((l) => l.json.type === 'user' && Array.isArray(l.json.message?.content) &&
    l.json.message.content.some((b: any) => b?.type === 'tool_result' && b.tool_use_id === toolUseId));
  return i === -1 ? Number.MAX_SAFE_INTEGER : i;
}

// ─── scoring ─────────────────────────────────────────────────────────────────

export type IntentVerdict = 'correct' | 'correct_none' | 'missed' | 'shifted' | 'wrong' | 'spurious';
export type TaskVerdict   = 'correct' | 'correct_none' | 'missed' | 'stale' | 'wrong';

export interface Scored {
  intent: Record<IntentVerdict, number>;
  task: Record<TaskVerdict, number>;
  /** Calls with no reason shown although the agent wrote text earlier in
   *  the same turn (the sibling rule) — a design gap, not a bug. */
  siblingGap: number;
  calls: number;
  planCalls: number;
  examples: { kind: string; tool: string; expected: string | null; got: string | null }[];
}

export function score(calls: RefCall[], shown: ReplayOutput['shown'], maxExamples = 6): Scored {
  const s: Scored = {
    intent: { correct: 0, correct_none: 0, missed: 0, shifted: 0, wrong: 0, spurious: 0 },
    task: { correct: 0, correct_none: 0, missed: 0, stale: 0, wrong: 0 },
    siblingGap: 0, calls: 0, planCalls: 0, examples: [],
  };
  const example = (kind: string, c: RefCall, expected: string | null, got: string | null) => {
    if (s.examples.filter((e) => e.kind === kind).length < maxExamples) {
      s.examples.push({ kind, tool: c.name, expected, got });
    }
  };

  calls.forEach((c, idx) => {
    const got = shown.get(c.id);
    if (!got) return;
    if (c.isPlanTool) { s.planCalls++; return; } // plan tools render as dividers, no intent/task
    s.calls++;

    // Intent
    let iv: IntentVerdict;
    if (c.refIntent && got.intent === c.refIntent) iv = 'correct';
    else if (!c.refIntent && !got.intent) iv = 'correct_none';
    else if (c.refIntent && !got.intent) iv = 'missed';
    else if (!c.refIntent && got.intent) {
      iv = neighbors(calls, idx).some((n) => n.refIntent === got.intent) ? 'shifted' : 'spurious';
    } else {
      iv = neighbors(calls, idx).some((n) => n.refIntent === got.intent) ? 'shifted' : 'wrong';
    }
    s.intent[iv]++;
    if (iv !== 'correct' && iv !== 'correct_none') example(`intent:${iv}`, c, c.refIntent, got.intent);
    if (!c.refIntent && !got.intent && c.turnText) s.siblingGap++;

    // Task
    let tv: TaskVerdict;
    if (c.refTask && got.task === c.refTask) tv = 'correct';
    else if (!c.refTask && !got.task) tv = 'correct_none';
    else if (c.refTask && !got.task) tv = 'missed';
    else if (!c.refTask && got.task) tv = 'stale';
    else tv = 'wrong';
    s.task[tv]++;
    if (tv !== 'correct' && tv !== 'correct_none') example(`task:${tv}`, c, c.refTask, got.task);
  });
  return s;
}

function neighbors(calls: RefCall[], idx: number): RefCall[] {
  return calls.slice(Math.max(0, idx - 5), idx).concat(calls.slice(idx + 1, idx + 6));
}

export function rate(n: number, d: number): string {
  return d === 0 ? '—' : `${((100 * n) / d).toFixed(1)}%`;
}

export function summarize(s: Scored) {
  const withRef = s.intent.correct + s.intent.missed + s.intent.wrong + s.intent.shifted;
  const shownIntents = s.intent.correct + s.intent.wrong + s.intent.shifted + s.intent.spurious;
  const taskOk = s.task.correct + s.task.correct_none;
  return {
    intentRecall: rate(s.intent.correct, withRef),
    intentPrecision: rate(s.intent.correct, shownIntents),
    taskAccuracy: rate(taskOk, s.calls),
  };
}
