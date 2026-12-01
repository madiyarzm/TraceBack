/**
 * `npm run demo:capture` — plays the demo team (startup + two parallel
 * agents in their own worktrees) into the REAL traceStore (no VS Code, no
 * HTTP) and writes:
 *
 *   webview/preview/startup.json  the main session, for `npm run preview`
 *   webview/preview/film.json     all three agents, for the scripted film
 *   media/demo/orbit-demo.json    the replay pack behind "Try it with a demo"
 *
 * Same code path as the extension: hook payload → payloadToEvent →
 * traceStore (snapshots, test evidence, coverage, transcript intents, turn ends).
 */
import { vi, test } from 'vitest';

vi.mock('vscode', () => ({
  EventEmitter: class {
    private l: Array<(v: unknown) => void> = [];
    event = (cb: (v: unknown) => void) => { this.l.push(cb); return { dispose: () => {} }; };
    fire = (v: unknown) => this.l.forEach((cb) => cb(v));
    dispose = () => { this.l = []; };
  },
}));

import * as fs from 'fs';
import { randomUUID } from 'crypto';
import * as path from 'path';
import { traceStore } from '../src/traceStore';
import { payloadToEvent } from '../src/hookPayload';
// @ts-expect-error — plain ESM demo modules, no types
import { createDriver, prepareWorkCopy } from './lib.mjs';
// @ts-expect-error — plain ESM demo modules, no types
import { startup } from './scenarios/startup.mjs';
// @ts-expect-error — plain ESM demo modules, no types
import { rateLimit, docs } from './scenarios/parallel.mjs';

const HERE = __dirname;
const BASELINE = path.join(HERE, 'orbit');
const WORK = path.join(HERE, '.work');
const TRANSCRIPTS = path.join(HERE, '.transcripts');
const PREVIEW = path.join(HERE, '..', 'webview', 'preview');
const PACK = path.join(HERE, '..', 'media', 'demo', 'orbit-demo.json');
const SPEED = Number(process.env.SPEED ?? 0.35);

type Entry = { at: number; type: string; [k: string]: unknown };

/** The baseline project as {relative path: content}, skipping generated dirs. */
function filesOf(dir: string, base = dir): Record<string, string> {
  const out: Record<string, string> = {};
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (['coverage', 'node_modules', '.git'].includes(e.name)) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) Object.assign(out, filesOf(p, base));
    else out[path.relative(base, p)] = fs.readFileSync(p, 'utf-8');
  }
  return out;
}

test('capture the demo team', async () => {
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const t0 = Date.now();
  const agents = [
    { name: 'orbit-api', run: startup, delay: 0 },
    { name: 'orbit-api-ratelimit', run: rateLimit, delay: 2500 },
    { name: 'orbit-api-docs', run: docs, delay: 9000 },
  ].map((a) => {
    const workDir = path.join(WORK, a.name);
    const sessionId = randomUUID(); // Claude Code session ids are UUIDs
    const transcriptPath = path.join(TRANSCRIPTS, `${sessionId}.jsonl`);
    const timeline: Entry[] = [];
    return { ...a, workDir, sessionId, transcriptPath, timeline };
  });

  await Promise.all(agents.map(async (a) => {
    prepareWorkCopy(BASELINE, a.workDir);
    await sleep(a.delay * SPEED);
    const d = createDriver({
      workDir: a.workDir, sessionId: a.sessionId, transcriptPath: a.transcriptPath, speed: SPEED, sleep,
      record: (e: Record<string, unknown>) => a.timeline.push({ at: Date.now() - t0, ...e } as Entry),
      post: async (payload: Record<string, unknown>) => {
        const event = payloadToEvent(payload);
        if (event) traceStore.addEvent(event);
      },
    });
    await a.run(d);
  }));
  await sleep(1500); // transcript readers (intents, turn ends, decisions) are async

  const anonymize = (json: string) => agents.reduce(
    (j, a) => j.split(a.workDir).join(`/Users/dev/${a.name}`).split(a.transcriptPath).join(`/Users/dev/.claude/projects/${a.name}/${a.sessionId}.jsonl`),
    json,
  );
  const sessions = agents.map((a) => {
    const s = traceStore.getAllSessions().find((x) => x.id === a.sessionId);
    if (!s) throw new Error(`session ${a.name} not recorded`);
    return {
      id: s.id, label: a.name, startedAt: s.startedAt,
      nodeCount: s.nodes.filter((n) => !n.toolName.startsWith('__')).length,
      stopped: true, nodes: s.nodes, anomaly: s.anomaly, anomalyHistory: s.anomalyHistory,
      contextTokens: s.contextTokens, cwd: s.cwd, paused: false, plan: s.plan,
      ledger: s.ledger, turnEnds: s.turnEnds,
    };
  });

  fs.writeFileSync(path.join(PREVIEW, 'startup.json'), anonymize(JSON.stringify(sessions[0], null, 1)));
  fs.writeFileSync(path.join(PREVIEW, 'film.json'), anonymize(JSON.stringify({ t0, sessions })));

  // Replay pack: paths become placeholders the player fills in on the user's machine.
  const pack = {
    version: 1,
    baseline: filesOf(BASELINE),
    agents: agents.map((a) => ({
      name: a.name,
      timeline: JSON.parse(JSON.stringify(a.timeline)
        .split(a.workDir).join('${WORK}')
        .split(a.transcriptPath).join('${TRANSCRIPT}')
        .split(a.sessionId).join('${SESSION}')),
    })),
  };
  fs.mkdirSync(path.dirname(PACK), { recursive: true });
  fs.writeFileSync(PACK, JSON.stringify(pack));
  const kb = (p: string) => `${Math.round(fs.statSync(p).size / 1024)} KB`;
  console.log(`\n✓ ${sessions.map((s) => `${s.label}: ${s.nodeCount} actions`).join(', ')}`);
  console.log(`  preview ${kb(path.join(PREVIEW, 'startup.json'))} · film ${kb(path.join(PREVIEW, 'film.json'))} · pack ${kb(PACK)}`);
}, 300_000);
