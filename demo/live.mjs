#!/usr/bin/env node
/**
 * TraceBack live check — runs a REAL, headless Claude Code session (`claude -p`)
 * on a throwaway copy of demo/sample-app, so TraceBack receives genuine hook
 * events without you opening a second interactive Claude Code session.
 *
 *   node demo/live.mjs              # Haiku, the collision-bug task, $0.50 cap
 *   node demo/live.mjs --sonnet     # Sonnet instead (more realistic plans, ~20× the cost)
 *   node demo/live.mjs --task copy  # a different preset task (see TASKS below)
 *   node demo/live.mjs --budget 0.2 # change the hard spending cap (USD)
 *
 * Use the deterministic feeder (demo/feed.mjs) for day-to-day UI checks — it is
 * free and repeatable. Use this occasionally to catch payload shapes the
 * feeder doesn't know about yet (new tools, new hook fields).
 *
 * Requirements: the F5 dev build running (port 7778), and `claude` on your PATH.
 * The run brings its own hooks (--settings) and ignores your user settings
 * (--setting-sources project,local), so the installed TraceBack never sees it.
 * Safety: runs in a temp copy, Bash limited to npm/node/git-read commands, and
 * a hard --max-budget-usd cap.
 */

import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE = path.join(HERE, 'sample-app');
// Default: the F5 dev build (7778). TRACEBACK_PORT=7777 targets the installed one.
const PORT = Number(process.env.TRACEBACK_PORT) || 7778;

/** Hooks for THIS run only, pointed at PORT — same shape TraceBack installs. */
function hookSettings(port) {
  const entry = [{ matcher: '', hooks: [{ type: 'command', timeout: 600,
    command: `curl -s -X POST http://127.0.0.1:${port}/event -H 'Content-Type: application/json' -d @-` }] }];
  const hooks = {};
  for (const ev of ['PreToolUse', 'PostToolUse', 'PostToolUseFailure', 'Stop', 'Notification', 'UserPromptSubmit']) hooks[ev] = entry;
  return JSON.stringify({ hooks });
}

const TASKS = {
  collision:
    'Short codes collide once there are a few thousand links: the second URL silently overwrites the first. ' +
    'Find the cause, make codes collision-free, add a test that proves it, and run the test suite. ' +
    'Make a short todo list first.',
  copy:
    'The error messages in src/ read like a chatbot. Rewrite them to be short, plain, and say what the user should do. ' +
    'Run the tests afterwards.',
  explore:
    'Explain how this project stores and resolves links. Read what you need; do not change any files.',
};

const args = process.argv.slice(2);
const flag = (name) => args.includes(`--${name}`);
const value = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const model = flag('sonnet') ? 'sonnet' : 'haiku';
const taskName = value('task', 'collision');
const budget = value('budget', model === 'haiku' ? '0.50' : '2.00');
const task = TASKS[taskName];
if (!task) {
  console.error(`Unknown --task "${taskName}". Options: ${Object.keys(TASKS).join(', ')}`);
  process.exit(1);
}

async function serverUp() {
  return new Promise((resolve) => {
    const req = http.request({ host: '127.0.0.1', port: PORT, path: '/health', method: 'GET' },
      (res) => { res.resume(); res.on('end', () => resolve(true)); });
    req.on('error', () => resolve(false));
    req.end();
  });
}

if (!(await serverUp())) {
  console.error(`✗ Nothing is listening on :${PORT}. Press F5 in VS Code to start the dev build first` +
    (PORT === 7778 ? ' (or TRACEBACK_PORT=7777 to use the installed extension).' : '.'));
  process.exit(1);
}
if (spawnSync('claude', ['--version'], { stdio: 'ignore' }).status !== 0) {
  console.error('✗ `claude` is not on your PATH.');
  process.exit(1);
}

// Fresh copy every run: the agent edits it, the repo copy stays clean.
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'traceback-live-'));
fs.cpSync(SAMPLE, work, { recursive: true, filter: (src) => !src.includes('node_modules') });

console.log(`▶ ${model} · task "${taskName}" · cap $${budget} · hooks → :${PORT}`);
console.log(`  workdir ${work}`);
console.log('  watch the TraceBack panel; this takes ~1–3 minutes.\n');

const child = spawn('claude', [
  '-p', task,
  '--model', model,
  '--permission-mode', 'acceptEdits',
  '--allowedTools', 'Read', 'Edit', 'Write', 'Glob', 'Grep', 'TodoWrite', 'TaskCreate', 'TaskUpdate',
  'Bash(npm test:*)', 'Bash(npm run:*)', 'Bash(node:*)', 'Bash(git status:*)', 'Bash(git diff:*)', 'Bash(ls:*)',
  '--max-budget-usd', String(budget),
  // Isolation: skip ~/.claude/settings.json (where the INSTALLED TraceBack's
  // hooks live) and supply hooks pointed at PORT for this run only.
  '--setting-sources', 'project,local',
  '--settings', hookSettings(PORT),
  '--output-format', 'json',
], { cwd: work, stdio: ['ignore', 'pipe', 'inherit'] });

let out = '';
child.stdout.on('data', (d) => { out += d; });
child.on('close', (code) => {
  try {
    const r = JSON.parse(out);
    const cost = typeof r.total_cost_usd === 'number' ? `$${r.total_cost_usd.toFixed(3)}` : 'n/a';
    console.log(`${r.is_error ? '✗' : '✓'} done · ${r.num_turns ?? '?'} turns · ${cost} · session ${r.session_id ?? '?'}`);
    if (r.result) console.log(`\n${String(r.result).slice(0, 600)}`);
  } catch {
    console.log(out.slice(0, 1200));
  }
  console.log(`\nWorkdir left for inspection: ${work}`);
  process.exit(code ?? 0);
});
