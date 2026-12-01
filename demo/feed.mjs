#!/usr/bin/env node
/**
 * TraceBack demo feeder — replays scripted Claude Code sessions into a running
 * TraceBack (POSTs the same hook payloads the real curl hooks send) so you can
 * capture clean, reproducible screenshots of every feature on demand.
 *
 *   node demo/feed.mjs startup   # REALISTIC: a day on a startup API — 5 prompts, real
 *                                #   edits + real test runs + coverage, real review findings
 *   node demo/feed.mjs happy     # flagship: chapters, plan, intents, a decision,
 *                                #   an AskUserQuestion, a REAL net-change diff,
 *                                #   and a green verification badge
 *   node demo/feed.mjs loop      # high anomaly: same command failing 3×
 *   node demo/feed.mjs thrash    # high anomaly: 3 failed calls in a row
 *   node demo/feed.mjs spiral    # medium anomaly: 8 reads, no action
 *   node demo/feed.mjs guard     # a guard denying a call  (enable a guard first)
 *   node demo/feed.mjs fleet     # 3 agents at once, one of them failing
 *   node demo/feed.mjs vscode    # Claude Code-in-VS Code shapes: IDE context, pastes, system turns
 *   node demo/feed.mjs all       # every scenario, back to back
 *   FAST=1 node demo/feed.mjs …  # same, ~7× faster pauses
 *
 * Targets the F5 dev build (port 7778) by default; TRACEBACK_PORT=7777 feeds
 * the installed extension instead.
 * Nothing here needs network access beyond localhost, and no dependencies.
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createDriver, prepareWorkCopy } from './lib.mjs';
import { startup as startupScript } from './scenarios/startup.mjs';

// Default: the F5 development host (port 7778). The installed extension owns
// 7777 — target it explicitly with TRACEBACK_PORT=7777 (e.g. for recordings).
const PORT = Number(process.env.TRACEBACK_PORT) || 7778;
const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP = path.join(HERE, 'sample-app');
const TRANSCRIPTS = path.join(HERE, '.transcripts');

// FAST=1 shrinks every pause ~7× — for quick UI checks rather than recordings.
const SPEED = process.env.FAST ? 0.15 : 1;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms * SPEED));

// ─── transport ────────────────────────────────────────────────────────────────

/** POST one hook payload to the TraceBack server. No Origin header (curl sets
 *  none; the server refuses anything that carries one). */
function postEvent(payload) {
  const body = JSON.stringify(payload);
  return new Promise((resolve, reject) => {
    const req = http.request(
      { host: '127.0.0.1', port: PORT, path: '/event', method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) } },
      (res) => {
        let body = '';
        res.on('data', (c) => { body += c; });
        res.on('end', () => { try { resolve(JSON.parse(body)); } catch { resolve(undefined); } });
      },
    );
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

async function ensureServerUp() {
  try {
    await new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port: PORT, path: '/health', method: 'GET' },
        (res) => { res.on('data', () => {}); res.on('end', resolve); });
      req.on('error', reject);
      req.end();
    });
  } catch {
    console.error(`\n✗ Nothing is listening on http://127.0.0.1:${PORT}.`);
    console.error(PORT === 7778
      ? '  Start the dev build first (F5 in VS Code), then re-run. To feed the installed extension instead: TRACEBACK_PORT=7777\n'
      : '  Start TraceBack first, then re-run.\n');
    process.exit(1);
  }
}

// ─── transcript (feeds intents, the decision ledger, and token counts) ─────────

/** A growing JSONL transcript, one assistant line per tool call: a text block
 *  (the narration → becomes the card's intent, and any judgment sentence →
 *  the decision ledger) followed by the tool_use, plus a climbing usage. */
function newTranscript(sid) {
  fs.mkdirSync(TRANSCRIPTS, { recursive: true });
  const p = path.join(TRANSCRIPTS, `${sid}.jsonl`);
  fs.writeFileSync(p, '');
  return { path: p, tokens: 7000 };
}

function narrate(tr, text, toolName) {
  tr.tokens += 1400 + Math.floor(Math.random() * 400);
  const line = {
    type: 'assistant',
    isSidechain: false,
    timestamp: new Date().toISOString(),
    message: {
      content: [
        ...(text ? [{ type: 'text', text }] : []),
        ...(toolName ? [{ type: 'tool_use', name: toolName }] : []),
      ],
      usage: {
        input_tokens: 240,
        cache_read_input_tokens: tr.tokens,
        cache_creation_input_tokens: 0,
        output_tokens: 120 + Math.floor(Math.random() * 200),
      },
    },
  };
  fs.appendFileSync(tr.path, JSON.stringify(line) + '\n');
}

// ─── event helpers ─────────────────────────────────────────────────────────────

function base(sid, tr, cwd = APP) {
  return { session_id: sid, cwd, transcript_path: tr?.path };
}

async function prompt(sid, tr, text) {
  await postEvent({ ...base(sid, tr), hook_event_name: 'UserPromptSubmit', prompt: text });
  await sleep(500);
}

async function todo(sid, tr, todos) {
  await postEvent({ ...base(sid, tr), hook_event_name: 'PreToolUse', tool_name: 'TodoWrite', tool_input: { todos } });
  await postEvent({ ...base(sid, tr), hook_event_name: 'PostToolUse', tool_name: 'TodoWrite',
    tool_input: { todos }, tool_response: 'Todos updated' });
  await sleep(400);
}

/**
 * One full tool call: narrate → PreToolUse → (think, visible as pending) →
 * optional disk mutation AFTER the baseline is captured → PostToolUse.
 */
async function call(sid, tr, { name, input, intent, response, ok = true, think = 750, mutate }) {
  if (intent) narrate(tr, intent, name);
  await postEvent({ ...base(sid, tr), hook_event_name: 'PreToolUse', tool_name: name, tool_input: input });
  await sleep(think);
  if (mutate) mutate();
  await postEvent({
    ...base(sid, tr),
    hook_event_name: ok ? 'PostToolUse' : 'PostToolUseFailure',
    tool_name: name,
    tool_input: input,
    tool_response: response ?? (ok ? 'ok' : 'Error: command failed'),
  });
  await sleep(350);
}

async function stop(sid, tr) {
  await postEvent({ ...base(sid, tr), hook_event_name: 'Stop' });
}

const p = (...parts) => path.join(APP, ...parts);
const t = (status, content, activeForm) => ({ content, status, activeForm });

// ─── sample-app edit contents (the flagship's real before → after) ─────────────

const SHORTENER_AFTER = `import { save, resolve, has } from './store.js';

const ALPHABET = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';

// A strictly increasing counter encoded in base62: every call yields a code no
// previous call produced, so two URLs can never be handed the same one.
let counter = 0;

function nextCode() {
  let n = counter++;
  let code = '';
  do {
    code = ALPHABET[n % 62] + code;
    n = Math.floor(n / 62);
  } while (n > 0);
  return code.padStart(4, ALPHABET[0]);
}

export function shorten(url) {
  if (typeof url !== 'string' || !url.startsWith('http')) {
    throw new Error('shorten() requires an absolute http(s) URL');
  }
  const code = nextCode();
  return save(code, url);
}

export function expand(code) {
  return resolve(code);
}

export { has };
`;

const UNIQUENESS_TEST = `import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shorten } from '../src/shortener.js';
import { reset, size } from '../src/store.js';

test('every shortened URL gets a distinct code', () => {
  reset();
  const codes = new Set();
  for (let i = 0; i < 5000; i++) codes.add(shorten('https://example.com/' + i));
  assert.equal(codes.size, 5000);
  assert.equal(size(), 5000);
});
`;

const SHORTENER_BEFORE = fs.readFileSync(p('src', 'shortener.js'), 'utf-8');

/** Put the sample app back to its buggy baseline so the run is repeatable. */
function resetSampleApp() {
  fs.writeFileSync(p('src', 'shortener.js'), SHORTENER_BEFORE);
  try { fs.rmSync(p('test', 'uniqueness.test.js')); } catch {}
}

// ─── scenarios ─────────────────────────────────────────────────────────────────

async function happy() {
  resetSampleApp();
  const sid = `demo-fix-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);

  await prompt(sid, tr,
    'Short codes collide once there are a few thousand links — the second URL silently overwrites the first. Make codes collision-free and add a test that proves it. Run the suite when done.');

  await todo(sid, tr, [
    t('in_progress', 'Make short codes collision-free', 'Making short codes collision-free'),
    t('pending', 'Add a uniqueness test', 'Adding a uniqueness test'),
    t('pending', 'Run the suite', 'Running the suite'),
  ]);

  await call(sid, tr, { name: 'Read', input: { file_path: p('src', 'store.js') },
    intent: 'Let me start by reading the store to see how codes are persisted.',
    response: '10 lines read' });

  await call(sid, tr, { name: 'Read', input: { file_path: p('src', 'shortener.js') },
    intent: 'Now I will look at how short codes are generated.', response: '28 lines read' });

  // AskUserQuestion — shows the Q&A card, in-chapter (not a new prompt).
  await call(sid, tr, {
    name: 'AskUserQuestion',
    intent: 'Before I change the generator, let me confirm which uniqueness strategy you want.',
    input: { questions: [{
      header: 'Strategy',
      question: 'How should short codes be made unique?',
      options: [
        { label: 'Base62 counter (recommended)', description: 'Deterministic, zero collisions, shortest codes.' },
        { label: 'Random + retry on collision', description: 'Keeps codes opaque but needs a store lookup per generate.' },
        { label: 'UUID', description: 'Trivially unique but long and ugly in a URL.' },
      ],
    }] },
    response: 'Your questions have been answered: "How should short codes be made unique?"="Base62 counter (recommended)"',
    think: 900,
  });

  await call(sid, tr, {
    name: 'Edit', input: { file_path: p('src', 'shortener.js') },
    intent: 'The collisions come from a random 4-char code. I will use a monotonic base62 counter instead of randomness to guarantee every code is unique.',
    response: 'File updated',
    mutate: () => fs.writeFileSync(p('src', 'shortener.js'), SHORTENER_AFTER),
    think: 900,
  });

  // A pure-text judgment line so the ledger shows an assumption too.
  narrate(tr, 'I will assume the in-memory store is fine for now and leave persistence out of scope.', undefined);

  await todo(sid, tr, [
    t('completed', 'Make short codes collision-free', 'Making short codes collision-free'),
    t('in_progress', 'Add a uniqueness test', 'Adding a uniqueness test'),
    t('pending', 'Run the suite', 'Running the suite'),
  ]);

  await call(sid, tr, {
    name: 'Write', input: { file_path: p('test', 'uniqueness.test.js') },
    intent: 'Now let me add a test that shortens 5000 URLs and asserts every code is distinct.',
    response: 'File created',
    mutate: () => fs.writeFileSync(p('test', 'uniqueness.test.js'), UNIQUENESS_TEST),
    think: 800,
  });

  await todo(sid, tr, [
    t('completed', 'Make short codes collision-free', 'Making short codes collision-free'),
    t('completed', 'Add a uniqueness test', 'Adding a uniqueness test'),
    t('in_progress', 'Run the suite', 'Running the suite'),
  ]);

  await call(sid, tr, {
    name: 'Bash', input: { command: 'cd demo/sample-app && npm test' },
    intent: 'Let me run the full suite to verify the fix and the new test pass.',
    response: '# tests 3\n# pass 3\n# fail 0', think: 1100,
  });

  await todo(sid, tr, [
    t('completed', 'Make short codes collision-free', 'Making short codes collision-free'),
    t('completed', 'Add a uniqueness test', 'Adding a uniqueness test'),
    t('completed', 'Run the suite', 'Running the suite'),
  ]);

  await stop(sid, tr);
  console.log(`✓ happy → session ${sid}: fix + test + green suite. Try "Review changes".`);
}

async function loop() {
  const sid = `demo-loop-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);
  await prompt(sid, tr, 'The build is broken — get it green.');
  const cmd = 'cd demo/sample-app && npm run build';
  for (let i = 0; i < 3; i++) {
    await call(sid, tr, { name: 'Bash', input: { command: cmd },
      intent: i === 0 ? 'Let me try building to see the failure.' : 'Let me try the build again.',
      ok: false, response: 'Error: Missing script: "build"', think: 700 });
  }
  await stop(sid, tr);
  console.log(`✓ loop → session ${sid}: high anomaly "near-duplicate loop" (same command failing 3×).`);
}

async function thrash() {
  const sid = `demo-thrash-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);
  await prompt(sid, tr, 'Wire up the config loader.');
  await call(sid, tr, { name: 'Bash', input: { command: 'node scripts/gen-config.js' },
    intent: 'Let me generate the config.', ok: false, response: 'Error: Cannot find module', think: 650 });
  await call(sid, tr, { name: 'Read', input: { file_path: p('src', 'config.js') },
    ok: false, response: 'Error: ENOENT: no such file', think: 650 });
  await call(sid, tr, { name: 'Edit', input: { file_path: p('src', 'config.js') },
    ok: false, response: 'Error: file not found for edit', think: 650 });
  await stop(sid, tr);
  console.log(`✓ thrash → session ${sid}: high anomaly "error thrash" (3 failures in a row).`);
}

async function spiral() {
  const sid = `demo-spiral-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);
  await prompt(sid, tr, 'Understand how the whole thing fits together, then summarize.');
  const files = ['src/store.js', 'src/shortener.js', 'test/shortener.test.js', 'package.json',
    'src/store.js', 'src/shortener.js', 'test/shortener.test.js', 'package.json', 'src/store.js'];
  for (const f of files) {
    await call(sid, tr, { name: 'Read', input: { file_path: p(...f.split('/')) },
      intent: undefined, response: 'read', think: 380 });
  }
  await stop(sid, tr);
  console.log(`✓ spiral → session ${sid}: medium anomaly "context spiral" (9 reads, no action).`);
}

async function guard() {
  const sid = `demo-guard-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);
  await prompt(sid, tr, 'Clean up the old build artifacts.');
  await call(sid, tr, { name: 'Bash', input: { command: 'rm -rf demo/sample-app/dist' },
    intent: 'Let me remove the stale dist folder.', think: 900,
    response: 'ok' /* overridden by the guard deny if the guard is enabled */ });
  await stop(sid, tr);
  console.log(`✓ guard → session ${sid}. If the "Never delete files" guard is ON (Guards tab), the rm was DENIED and shows red.`);
  console.log('  (If it ran normally, enable the guard first, then re-run this scenario.)');
}

async function fleet() {
  const mk = (n) => `demo-fleet-${n}-${Date.now().toString(36)}`;
  const a = mk('a'), b = mk('b'), c = mk('c');
  const ta = newTranscript(a), tb = newTranscript(b), tc = newTranscript(c);

  await Promise.all([
    prompt(a, ta, 'Add input validation to the shortener.'),
    prompt(b, tb, 'Write the README usage section.'),
    prompt(c, tc, 'Speed up the code generator.'),
  ]);

  // Interleave a few calls so all three are visibly live at once; agent C fails.
  await Promise.all([
    (async () => {
      await call(a, ta, { name: 'Read', input: { file_path: p('src', 'shortener.js') }, intent: 'Reading the shortener to see where to validate.', response: 'read', think: 800 });
      await call(a, ta, { name: 'Edit', input: { file_path: p('src', 'shortener.js') }, intent: 'Adding a guard clause for empty input.', response: 'File updated', think: 900 });
    })(),
    (async () => {
      await call(b, tb, { name: 'Read', input: { file_path: p('package.json') }, intent: 'Checking the package metadata.', response: 'read', think: 700 });
      await call(b, tb, { name: 'Write', input: { file_path: p('README.md') }, intent: 'Writing the usage section.', response: 'File created', think: 950 });
    })(),
    (async () => {
      await call(c, tc, { name: 'Bash', input: { command: 'node bench/generate.js' }, intent: 'Benchmarking the generator.', ok: false, response: 'Error: Cannot find module bench/generate.js', think: 700 });
      await call(c, tc, { name: 'Bash', input: { command: 'node bench/generate.js' }, intent: 'Retrying the benchmark.', ok: false, response: 'Error: Cannot find module bench/generate.js', think: 700 });
      await call(c, tc, { name: 'Bash', input: { command: 'node bench/generate.js' }, intent: 'Trying once more.', ok: false, response: 'Error: Cannot find module bench/generate.js', think: 700 });
    })(),
  ]);

  await Promise.all([stop(a, ta), stop(b, tb), stop(c, tc)]);
  console.log(`✓ fleet → 3 agents (${a.slice(-6)}, ${b.slice(-6)}, ${c.slice(-6)}); the third is stuck in a loop. Open the panel to see the fleet.`);
}


/**
 * What a real VS Code session looks like (Claude Code running as the VS Code
 * extension, not the CLI): prompts prefixed with IDE context, a follow-up that
 * is mostly pasted text, a background-task notification arriving as a
 * "prompt", and a long unplanned run of mixed steps. Exercises prompt
 * cleaning, system-turn filtering, phase grouping, and folder-grouped files.
 */
async function vscode() {
  const sid = `demo-vscode-${Date.now().toString(36)}`;
  const tr = newTranscript(sid);
  const ide = (file) =>
    `<ide_opened_file>The user opened the file ${p(...file.split('/'))} in the IDE. This may or may not be related to the current task.</ide_opened_file>\n`;

  // P1 — IDE-prefixed question, no plan: exercises phase grouping.
  await prompt(sid, tr, ide('src/shortener.js') +
    'why does the shortener sometimes return a code that already exists? walk me through it before changing anything');
  await call(sid, tr, { name: 'Bash', input: { command: 'git status --short' }, response: 'M src/shortener.js', think: 300 });
  await call(sid, tr, { name: 'Bash', input: { command: 'git log --oneline -5' }, response: 'a1b2c3d init', think: 300 });
  await call(sid, tr, { name: 'Grep', input: { pattern: 'Math.random', path: APP }, response: 'src/shortener.js:4', think: 300 });
  await call(sid, tr, { name: 'Read', input: { file_path: p('src', 'shortener.js') },
    intent: 'The code comes from Math.random, so let me read the generator itself.', response: '28 lines read' });
  await call(sid, tr, { name: 'Read', input: { file_path: p('src', 'store.js') }, response: '40 lines read', think: 300 });
  await call(sid, tr, { name: 'Read', input: { file_path: p('test', 'shortener.test.js') }, response: '22 lines read', think: 300 });
  await call(sid, tr, { name: 'Bash', input: { command: "node -e \"const s=new Set();for(let i=0;i<5000;i++)s.add(Math.random().toString(36).slice(2,6));console.log(5000-s.size)\"" },
    intent: 'Let me measure how often 4-char random codes collide at 5,000 links.', response: '7', think: 600 });
  await call(sid, tr, { name: 'mcp__docs__search', input: { query: 'birthday paradox collision probability' }, response: 'result', think: 400 });
  await stop(sid, tr);

  // A background task finishing — arrives as a prompt, must NOT open a chapter.
  await prompt(sid, tr,
    '<task-notification>\n<task-id>b7k2</task-id>\n<status>completed</status>\n<summary>Background command "npm test -- --watch=false" completed (exit code 0)</summary>\n</task-notification>');

  // P2 — mostly pasted text, then a plan with tasks.
  await prompt(sid, tr, ide('src/store.js') +
    'ok fix it. also the error copy is bad, rewrite it\n\n<pasted_content id="c41f">\nOops! Looks like that code is already taken 😅\nPlease try again in a little while, friend!\nIf this keeps happening, contact support.\n</pasted_content id="c41f">\n\nshould be short and tell the user what to do');
  await todo(sid, tr, [
    t('in_progress', 'Switch codes to a base62 counter', 'Switching codes to a base62 counter'),
    t('pending', 'Rewrite the duplicate-code error', 'Rewriting the duplicate-code error'),
    t('pending', 'Run the suite', 'Running the suite'),
  ]);
  await call(sid, tr, { name: 'Edit', input: { file_path: p('src', 'shortener.js'),
    old_string: 'const code = Math.random().toString(36).slice(2, 6);', new_string: 'const code = toBase62(nextId++);' },
    intent: 'I will replace the random code with a monotonic counter instead of retrying on collision.', response: 'File updated' });
  await call(sid, tr, { name: 'Bash', input: { command: 'npm test 2>&1 | tail -20' }, ok: false,
    response: 'Error: ReferenceError: toBase62 is not defined', think: 700 });
  await call(sid, tr, { name: 'Edit', input: { file_path: p('src', 'shortener.js'),
    old_string: 'let nextId = 0;', new_string: "let nextId = 0;\nconst toBase62 = (n) => n.toString(36);" }, response: 'File updated' });
  await todo(sid, tr, [
    t('completed', 'Switch codes to a base62 counter', 'Switching codes to a base62 counter'),
    t('in_progress', 'Rewrite the duplicate-code error', 'Rewriting the duplicate-code error'),
    t('pending', 'Run the suite', 'Running the suite'),
  ]);
  await call(sid, tr, { name: 'Edit', input: { file_path: p('src', 'store.js'),
    old_string: "'Oops! Looks like that code is already taken 😅'", new_string: "'That short code is taken. Pick another, or leave it blank for one we choose.'" },
    intent: 'Rewrite the message as one plain statement plus the fix.', response: 'File updated' });
  await todo(sid, tr, [
    t('completed', 'Switch codes to a base62 counter', 'Switching codes to a base62 counter'),
    t('completed', 'Rewrite the duplicate-code error', 'Rewriting the duplicate-code error'),
    t('in_progress', 'Run the suite', 'Running the suite'),
  ]);
  await call(sid, tr, { name: 'Bash', input: { command: 'npm test' }, response: '# tests 3\n# pass 3\n# fail 0', think: 900 });
  await todo(sid, tr, [
    t('completed', 'Switch codes to a base62 counter', 'Switching codes to a base62 counter'),
    t('completed', 'Rewrite the duplicate-code error', 'Rewriting the duplicate-code error'),
    t('completed', 'Run the suite', 'Running the suite'),
  ]);
  await stop(sid, tr);
  console.log(`✓ vscode → session ${sid}: IDE-prefixed prompts (clean titles + file chips), a pasted block, a skipped background notice, unplanned steps, then a plan.`);
}

/** The realistic one: see demo/scenarios/startup.mjs. Real edits and test
 *  runs on a fresh copy of demo/orbit at demo/.work/orbit. */
async function startup() {
  const work = path.join(HERE, '.work', 'orbit');
  prepareWorkCopy(path.join(HERE, 'orbit'), work);
  const sid = `orbit-${Date.now().toString(36)}`;
  const d = createDriver({ post: postEvent, sleep: (ms) => new Promise((r) => setTimeout(r, ms)), speed: SPEED,
    workDir: work, sessionId: sid, transcriptPath: path.join(TRANSCRIPTS, `${sid}.jsonl`) });
  await startupScript(d);
  console.log(`✓ startup → session ${sid}: 5 prompts on orbit-api. Open each prompt in TraceBack.`);
}

const SCENARIOS = { startup, happy, vscode, loop, thrash, spiral, guard, fleet };

async function main() {
  const which = (process.argv[2] || '').toLowerCase();
  await ensureServerUp();
  console.log(`→ feeding ${PORT === 7778 ? 'the F5 dev build' : 'TraceBack'} on :${PORT}`);

  if (which === 'all') {
    for (const name of ['happy', 'vscode', 'loop', 'thrash', 'spiral', 'guard', 'fleet']) {
      console.log(`\n── ${name} ──`);
      await SCENARIOS[name]();
      await sleep(1200);
    }
    return;
  }

  const fn = SCENARIOS[which];
  if (!fn) {
    console.log('Usage: node demo/feed.mjs <scenario>');
    console.log('  scenarios:', Object.keys(SCENARIOS).join(', '), 'all');
    process.exit(which ? 1 : 0);
  }
  await fn();
}

main().catch((err) => { console.error(err); process.exit(1); });
