/**
 * "Try it with a demo": three agents working on a small startup API, replayed
 * into TraceBack's real pipeline — no terminal, no Node setup, no network.
 *
 * The pack (media/demo/orbit-demo.json, made by `npm run demo:capture`) is a
 * timeline of real hook payloads, transcript lines, file writes and coverage
 * reports. Playing it writes a real copy of the project into extension
 * storage and mutates it in step, so snapshots, test evidence, coverage,
 * Open in editor and Revert all work on real files. The install step is
 * genuinely held for your approval; deny it and the agent takes the other path.
 */
import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';
import { traceStore } from './traceStore';
import { payloadToEvent } from './hookPayload';
import { requestApproval } from './askFirst';

interface Entry { at: number; type: 'post' | 'transcript' | 'file' | 'mark'; [k: string]: unknown }
interface Pack { version: number; baseline: Record<string, string>; agents: { name: string; timeline: Entry[] }[] }

/** Slower than the recording, so a person can follow along. */
const PACE = 2.2;
let playing = false;

export function isDemoSession(id: string): boolean {
  return id.startsWith('demo-');
}

export async function playDemo(extensionUri: vscode.Uri, storageDir: string, log: (s: string) => void, pace = PACE): Promise<void> {
  if (playing) {
    void vscode.window.showInformationMessage('TraceBack: the demo is already playing.');
    return;
  }
  playing = true;
  try {
    const pack = JSON.parse(fs.readFileSync(vscode.Uri.joinPath(extensionUri, 'media', 'demo', 'orbit-demo.json').fsPath, 'utf-8')) as Pack;
    const root = path.join(storageDir, 'demo');
    fs.rmSync(root, { recursive: true, force: true });
    const runId = Date.now().toString(36);
    log(`[TraceBack] demo: playing ${pack.agents.length} agents in ${root}`);
    await Promise.all(pack.agents.map((a) => playAgent(a, pack.baseline, root, runId, pace)));
    log('[TraceBack] demo: finished');
  } catch (err) {
    void vscode.window.showErrorMessage(`TraceBack: the demo couldn't play (${err instanceof Error ? err.message : err}).`);
  } finally {
    playing = false;
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, Math.max(0, ms)));

async function playAgent(agent: Pack['agents'][number], baseline: Record<string, string>, root: string, runId: string, pace: number): Promise<void> {
  const work = path.join(root, agent.name);
  for (const [rel, content] of Object.entries(baseline)) {
    fs.mkdirSync(path.dirname(path.join(work, rel)), { recursive: true });
    fs.writeFileSync(path.join(work, rel), content);
  }
  const transcript = path.join(root, `${agent.name}-${runId}.jsonl`);
  fs.writeFileSync(transcript, '');
  const session = `demo-${agent.name}-${runId}`;
  // JSON-escaped so Windows backslashes survive the substitution.
  const esc = (s: string) => JSON.stringify(s).slice(1, -1);
  const fill = <T>(v: T): T => JSON.parse(JSON.stringify(v)
    .split('${WORK}').join(esc(work))
    .split('${TRANSCRIPT}').join(esc(transcript))
    .split('${SESSION}').join(esc(session)));
  const say = (text: string) => fs.appendFileSync(transcript, JSON.stringify({
    type: 'assistant', isSidechain: false, timestamp: new Date().toISOString(),
    message: { content: [{ type: 'text', text }], usage: { input_tokens: 200, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, output_tokens: 60 } },
  }) + '\n');

  const start = Date.now();
  let shift = 0;                       // time spent waiting on you
  let ask: Entry | null = null;        // the next call is held for approval
  let denied = false;
  let skipping = false;                // inside "if you approved" while denied
  let dropNextPost = false;            // the recorded result of a denied call

  for (const e of agent.timeline) {
    await sleep(start + e.at * pace + shift - Date.now());
    // Pause works here too: hold before the next step, like the real hook does.
    while (traceStore.getSession(session)?.paused) { const t = Date.now(); await sleep(250); shift += Date.now() - t; }

    if (e.type === 'mark') {
      if (e.name === 'ask-next') ask = e;
      else if (e.name === 'approved-start' && denied) skipping = true;
      else if (e.name === 'approved-end') skipping = false;
      continue;
    }
    if (skipping) continue;

    if (e.type === 'transcript') {
      const line = fill(e.line as Record<string, unknown>);
      line.timestamp = new Date().toISOString();
      fs.appendFileSync(transcript, JSON.stringify(line) + '\n');
    } else if (e.type === 'file') {
      const p = path.join(work, String(e.rel));
      if (e.content === null) fs.rmSync(p, { force: true });
      else { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, String(e.content)); }
    } else if (e.type === 'post') {
      const payload = fill(e.payload as Record<string, unknown>);
      if (dropNextPost && payload.hook_event_name !== 'PreToolUse') { dropNextPost = false; continue; }
      const event = payloadToEvent(payload);
      if (!event) continue;
      traceStore.addEvent(event);
      if (ask && payload.hook_event_name === 'PreToolUse') {
        const held = ask;
        ask = null;
        const waitStart = Date.now();
        const decision = await new Promise<{ d: 'allow' | 'deny'; note?: string }>((resolve) =>
          requestApproval(event, String(held.what), String(held.rule), (d, note) => resolve({ d, note })));
        shift += Date.now() - waitStart;
        if (decision.d === 'deny') {
          denied = true;
          dropNextPost = true;
          traceStore.addEvent({
            id: `evt-deny-${Date.now()}`, sessionId: session, kind: 'post_tool_use', toolName: event.toolName,
            toolInput: event.toolInput, toolResponse: `⛔ Denied by you${decision.note?.trim() ? `: ${decision.note.trim()}` : ''}`,
            isError: true, timestamp: Date.now(), cwd: work,
          });
          say(decision.note?.trim() ? `Got it: ${decision.note.trim()}. ${String(held.denySay)}` : String(held.denySay));
        }
      }
    }
  }
}
