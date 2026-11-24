/**
 * Golden cases for intent extraction and task attribution, run through the
 * same replay harness as the real-session eval (eval/harness.ts). Each case
 * is a tiny synthetic Claude Code transcript with a hand-labeled expectation.
 * See eval/README.md for how these relate to `npm run eval`.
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

import { buildReference, replay, TranscriptLine } from '../eval/harness';

// ─── tiny transcript builder ─────────────────────────────────────────────────

let n = 0;
type Block = { text: string } | { tool: string; input?: Record<string, unknown>; result?: string; error?: boolean };

function transcript(...turns: ({ prompt: string } | { msg: Block[]; sidechain?: boolean })[]): TranscriptLine[] {
  const lines: Record<string, unknown>[] = [];
  for (const t of turns) {
    if ('prompt' in t) { lines.push({ type: 'user', message: { role: 'user', content: t.prompt } }); continue; }
    const id = `msg_${++n}`;
    const results: Record<string, unknown>[] = [];
    for (const b of t.msg) {
      // Claude Code writes one JSONL line per content block, sharing message.id.
      if ('text' in b) {
        lines.push({ type: 'assistant', isSidechain: !!t.sidechain, message: { id, content: [{ type: 'text', text: b.text }] } });
      } else {
        const tid = `toolu_${++n}`;
        lines.push({ type: 'assistant', isSidechain: !!t.sidechain, message: { id, content: [{ type: 'tool_use', id: tid, name: b.tool, input: b.input ?? { n: tid } }] } });
        results.push({ type: 'tool_result', tool_use_id: tid, content: b.result ?? 'ok', is_error: !!b.error });
      }
    }
    for (const r of results) lines.push({ type: 'user', isSidechain: !!t.sidechain, message: { role: 'user', content: [r] } });
  }
  return lines.map((json) => ({ raw: JSON.stringify(json), json: json as Record<string, any> }));
}

async function run(lines: TranscriptLine[]) {
  const calls = buildReference(lines);
  const out = await replay(lines, calls, 'golden');
  return calls.filter((c) => !c.isPlanTool).map((c) => ({
    tool: c.name, refIntent: c.refIntent, refTask: c.refTask, ...out.shown.get(c.id)!,
  }));
}

const todo = (...items: [string, 'pending' | 'in_progress' | 'completed'][]) =>
  ({ tool: 'TodoWrite', input: { todos: items.map(([content, status]) => ({ content, status })) } });

// ─── intent ──────────────────────────────────────────────────────────────────

describe('golden: intent', () => {
  it('each call gets the sentence written right before it', async () => {
    const r = await run(transcript(
      { prompt: 'fix it' },
      { msg: [{ text: 'Let me read the generator before changing anything.' }, { tool: 'Read' }] },
      { msg: [{ text: 'The code uses Math.random, so I will switch to a counter.' }, { tool: 'Edit' }] },
    ));
    expect(r.map((x) => x.intent)).toEqual([
      'Let me read the generator before changing anything.',
      'The code uses Math.random, so I will switch to a counter.',
    ]);
  });

  it('parallel calls: the FIRST call of the group carries the sentence, even if results arrive out of order', async () => {
    const r = await run(transcript(
      { prompt: 'look around' },
      { msg: [{ text: 'Meanwhile, reading the files I will touch.' }, { tool: 'Read', input: { f: 'a' } }, { tool: 'Read', input: { f: 'b' } }, { tool: 'Read', input: { f: 'c' } }] },
    ));
    expect(r.map((x) => x.intent)).toEqual(['Meanwhile, reading the files I will touch.', null, null]);
  });

  it('does not carry the previous answer into the next prompt', async () => {
    const r = await run(transcript(
      { prompt: 'first task' },
      { msg: [{ text: 'Checking the tests first to see what fails.' }, { tool: 'Bash', input: { command: 'npm test' } }] },
      { msg: [{ text: 'All your points are done and pushed.' }] },
      { prompt: 'now the next thing' },
      { msg: [{ tool: 'Bash', input: { command: 'git status' } }] },
    ));
    expect(r[1].intent).toBeNull();
  });

  it('finds the sentence even when large image results push it out of the 256 KB tail', async () => {
    const big = 'x'.repeat(300 * 1024); // a screenshot's base64 result
    const r = await run(transcript(
      { prompt: 'check the frames' },
      { msg: [{ text: 'I will look at a few frames to see the shipped UI.' },
        { tool: 'Read', input: { f: 'f1.png' }, result: big },
        { tool: 'Read', input: { f: 'f2.png' }, result: big },
        { tool: 'Read', input: { f: 'f3.png' }, result: big }] },
    ));
    expect(r.map((x) => x.intent)).toEqual(['I will look at a few frames to see the shipped UI.', null, null]);
  });

  it('strips reaction openers and keeps the substance', async () => {
    const r = await run(transcript(
      { prompt: 'go' },
      { msg: [{ text: 'Perfect! Now let me run the full suite to verify.' }, { tool: 'Bash', input: { command: 'npm test' } }] },
    ));
    expect(r[0].intent).toBe('Now let me run the full suite to verify.');
  });

  it('ignores subagent (sidechain) chatter in between', async () => {
    const r = await run(transcript(
      { prompt: 'go' },
      { msg: [{ text: 'Searching the codebase for the loader.' }, { tool: 'Grep', input: { pattern: 'loader' } }] },
      { msg: [{ text: 'Subagent text that is not ours.' }, { tool: 'Read', input: { f: 'x' } }], sidechain: true },
      { msg: [{ text: 'Found it, reading the loader now.' }, { tool: 'Read', input: { f: 'loader.ts' } }] },
    ));
    expect(r.map((x) => x.intent)).toEqual(['Searching the codebase for the loader.', 'Found it, reading the loader now.']);
  });
});

// ─── task attribution ────────────────────────────────────────────────────────

describe('golden: task attribution', () => {
  it('files actions under the task that is in progress', async () => {
    const r = await run(transcript(
      { prompt: 'do both' },
      { msg: [todo(['Fix the bug', 'in_progress'], ['Add a test', 'pending'])] },
      { msg: [{ tool: 'Edit', input: { f: 1 } }] },
      { msg: [todo(['Fix the bug', 'completed'], ['Add a test', 'in_progress'])] },
      { msg: [{ tool: 'Write', input: { f: 2 } }] },
    ));
    expect(r.map((x) => x.task)).toEqual(['Fix the bug', 'Add a test']);
  });

  it('does not keep a finished task as the current one (gap before the next task starts)', async () => {
    const r = await run(transcript(
      { prompt: 'do both' },
      { msg: [todo(['Fix the bug', 'in_progress'], ['Add a test', 'pending'])] },
      { msg: [{ tool: 'Edit', input: { f: 1 } }] },
      { msg: [todo(['Fix the bug', 'completed'], ['Add a test', 'pending'])] },
      { msg: [{ tool: 'Bash', input: { command: 'git diff' } }] },
    ));
    expect(r[1].task).toBeNull();
  });

  it('does not file work after the whole plan is done under the last task', async () => {
    const r = await run(transcript(
      { prompt: 'go' },
      { msg: [todo(['Only task', 'in_progress'])] },
      { msg: [{ tool: 'Edit', input: { f: 1 } }] },
      { msg: [todo(['Only task', 'completed'])] },
      { msg: [{ tool: 'Bash', input: { command: 'git status' } }] },
    ));
    expect(r.map((x) => x.task)).toEqual(['Only task', null]);
  });

  it('supports TaskCreate/TaskUpdate with conversation-wide ids', async () => {
    const r = await run(transcript(
      { prompt: 'go' },
      { msg: [{ tool: 'TaskCreate', input: { subject: 'Wire the loader' }, result: 'Task #18 created successfully: Wire the loader' }] },
      { msg: [{ tool: 'TaskUpdate', input: { taskId: '18', status: 'in_progress' }, result: 'Updated task #18 status' }] },
      { msg: [{ tool: 'Edit', input: { f: 'loader' } }] },
    ));
    expect(r[0].task).toBe('Wire the loader');
  });

  it('replay agrees with the transcript-derived reference on every golden call', async () => {
    const r = await run(transcript(
      { prompt: 'mix' },
      { msg: [todo(['A', 'in_progress'], ['B', 'pending'])] },
      { msg: [{ text: 'Reading both inputs for task A.' }, { tool: 'Read', input: { f: 1 } }, { tool: 'Read', input: { f: 2 } }] },
      { msg: [todo(['A', 'completed'], ['B', 'pending'])] },
      { msg: [{ text: 'Quick check before starting B.' }, { tool: 'Bash', input: { command: 'ls' } }] },
      { msg: [todo(['A', 'completed'], ['B', 'in_progress'])] },
      { msg: [{ text: 'Writing the B module now.' }, { tool: 'Write', input: { f: 'b' } }] },
    ));
    for (const x of r) {
      expect(x.intent ?? null).toBe(x.refIntent);
      expect(x.task ?? null).toBe(x.refTask);
    }
  });
});
