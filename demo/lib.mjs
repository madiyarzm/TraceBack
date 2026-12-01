/**
 * Demo driver: plays the agent's side of a Claude Code session against a real
 * working copy. Every tool call does the real thing — Read returns the file,
 * Edit applies old → new on disk (and fails loudly if `old` is not there),
 * Bash runs the command — and emits the same hook payloads Claude Code's
 * curl hooks send. Only the agent's choices are scripted.
 *
 * Transport-agnostic: `post` is an HTTP POST for the F5 dev build
 * (demo/feed.mjs) or a direct traceStore call for the preview capture
 * (demo/capture.run.ts).
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

/** Fresh copy of `baseline` at `workDir`, committed so `git status/diff` are real. */
export function prepareWorkCopy(baseline, workDir) {
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(path.dirname(workDir), { recursive: true });
  fs.cpSync(baseline, workDir, {
    recursive: true,
    filter: (src) => !/(?:^|\/)(?:coverage|node_modules)(?:\/|$)/.test(path.relative(baseline, src)),
  });
  const git = (...args) => spawnSync('git', args, {
    cwd: workDir, encoding: 'utf-8',
    env: { ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_SYSTEM: '/dev/null' },
  });
  git('init', '-q', '-b', 'main');
  git('add', '-A');
  git('-c', 'user.name=Orbit Dev', '-c', 'user.email=dev@orbit.test', 'commit', '-qm', 'orbit-api 0.9.0');
}

/**
 * `record(entry)` (optional) receives a replayable timeline: every hook
 * payload, transcript line, file write and coverage report, in order — what
 * the extension's built-in demo plays back (src/demoPlayer.ts).
 */
export function createDriver({ post: rawPost, sleep, workDir, sessionId, transcriptPath, speed = 1, record }) {
  fs.mkdirSync(path.dirname(transcriptPath), { recursive: true });
  fs.writeFileSync(transcriptPath, '');
  const post = (payload) => { record?.({ type: 'post', payload }); return rawPost(payload); };
  const recordFile = (rel) => {
    if (!record) return;
    const p = path.join(workDir, rel);
    record({ type: 'file', rel, content: fs.existsSync(p) ? fs.readFileSync(p, 'utf-8') : null });
  };
  let tokens = 11000;
  const nap = (ms) => sleep(ms * speed);
  const abs = (rel) => path.join(workDir, rel);
  const base = () => ({ session_id: sessionId, cwd: workDir, transcript_path: transcriptPath });

  /** One assistant transcript line: narration (→ intent / decisions) + the tool_use. */
  function narrate(text, toolName) {
    tokens += 1300 + Math.floor(Math.random() * 500);
    const line = {
      type: 'assistant', isSidechain: false, timestamp: new Date().toISOString(),
      message: {
        content: [
          ...(text ? [{ type: 'text', text }] : []),
          ...(toolName ? [{ type: 'tool_use', name: toolName }] : []),
        ],
        usage: { input_tokens: 260, cache_read_input_tokens: tokens, cache_creation_input_tokens: 0, output_tokens: 140 + Math.floor(Math.random() * 260) },
      },
    };
    fs.appendFileSync(transcriptPath, JSON.stringify(line) + '\n');
    record?.({ type: 'transcript', line });
  }

  async function tool(name, input, { intent, think = 600, run }) {
    if (intent !== undefined) narrate(intent, name);
    else narrate('', name);
    // TraceBack may hold this call (Ask me first) or refuse it (a guard, or you
    // denied it). Claude Code sends no PostToolUse for a refused call.
    const pre = await post({ ...base(), hook_event_name: 'PreToolUse', tool_name: name, tool_input: input });
    const out = pre?.hookSpecificOutput;
    if (pre?.decision === 'block' || out?.permissionDecision === 'deny') {
      await nap(250);
      return { ok: false, denied: true, reason: out?.permissionDecisionReason ?? pre?.reason };
    }
    await nap(think);
    const { ok = true, response } = run();
    await post({ ...base(), hook_event_name: ok ? 'PostToolUse' : 'PostToolUseFailure', tool_name: name, tool_input: input, tool_response: response });
    await nap(250);
    return { ok, response };
  }

  const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    if (e.name === '.git' || e.name === 'coverage' || e.name === 'node_modules') return [];
    const p = path.join(dir, e.name);
    return e.isDirectory() ? walk(p) : [p];
  });

  return {
    abs,

    async prompt(text) {
      await post({ ...base(), hook_event_name: 'UserPromptSubmit', prompt: text });
      await nap(700);
    },

    async read(rel, intent) {
      return tool('Read', { file_path: abs(rel) }, {
        intent, think: 250,
        run: () => {
          const content = fs.readFileSync(abs(rel), 'utf-8');
          const numLines = content.split('\n').length;
          return { response: { type: 'text', file: { filePath: abs(rel), content, numLines, startLine: 1, totalLines: numLines } } };
        },
      });
    },

    async grep(pattern, { glob, intent } = {}) {
      const input = { pattern, path: workDir, ...(glob ? { glob } : {}), output_mode: 'files_with_matches' };
      return tool('Grep', input, {
        intent, think: 200,
        run: () => {
          const re = new RegExp(pattern);
          const files = walk(workDir).filter((f) => (!glob || f.endsWith(glob.replace('*', ''))) && re.test(fs.readFileSync(f, 'utf-8')));
          return { response: { mode: 'files_with_matches', filenames: files, numFiles: files.length } };
        },
      });
    },

    async glob(pattern, intent) {
      return tool('Glob', { pattern }, {
        intent, think: 150,
        run: () => {
          const ext = pattern.split('.').pop();
          const files = walk(workDir).filter((f) => f.endsWith(`.${ext}`));
          return { response: { filenames: files, numFiles: files.length, truncated: false } };
        },
      });
    },

    async edit(rel, oldString, newString, intent) {
      return tool('Edit', { file_path: abs(rel), old_string: oldString, new_string: newString }, {
        intent, think: 900,
        run: () => {
          const before = fs.readFileSync(abs(rel), 'utf-8');
          const hits = before.split(oldString).length - 1;
          if (hits !== 1) throw new Error(`demo script bug: old_string found ${hits}× in ${rel}:\n${oldString}`);
          fs.writeFileSync(abs(rel), before.replace(oldString, newString));
          recordFile(rel);
          return { response: { filePath: abs(rel), oldString, newString, userModified: false, replaceAll: false } };
        },
      });
    },

    async write(rel, content, intent) {
      return tool('Write', { file_path: abs(rel), content }, {
        intent, think: 900,
        run: () => {
          fs.mkdirSync(path.dirname(abs(rel)), { recursive: true });
          fs.writeFileSync(abs(rel), content);
          recordFile(rel);
          return { response: { type: 'create', filePath: abs(rel), content } };
        },
      });
    },

    /** Runs for real in the work copy. Failures arrive the way Claude Code
     *  sends them: PostToolUseFailure with an "Error: Exit code N" string. */
    /** `simulate`: answer with this output instead of running (keeps the demo offline). */
    async bash(command, description, intent, { simulate } = {}) {
      return tool('Bash', { command, description }, {
        intent, think: 400,
        run: () => {
          if (simulate !== undefined) return { response: { stdout: simulate, stderr: '', interrupted: false, isImage: false } };
          const startedAt = Date.now() - 1000;
          const r = spawnSync('/bin/sh', ['-c', command], {
            cwd: workDir, encoding: 'utf-8', timeout: 60_000,
            env: { ...process.env, NO_COLOR: '1', FORCE_COLOR: '0', GIT_CONFIG_GLOBAL: '/dev/null', npm_config_loglevel: 'warn' },
          });
          // A test run that wrote a coverage report: keep it, so a replay can
          // put the same report on disk before the result arrives.
          const lcov = path.join(workDir, 'coverage', 'lcov.info');
          if (record && fs.existsSync(lcov) && fs.statSync(lcov).mtimeMs >= startedAt) recordFile('coverage/lcov.info');
          const out = `${r.stdout ?? ''}${r.stderr ?? ''}`.trimEnd();
          return r.status === 0
            ? { response: { stdout: (r.stdout ?? '').trimEnd(), stderr: (r.stderr ?? '').trimEnd(), interrupted: false, isImage: false } }
            : { ok: false, response: `Error: Exit code ${r.status ?? 1}\n${out}` };
        },
      });
    },

    async ask(question, header, options, answer, intent) {
      return tool('AskUserQuestion', { questions: [{ question, header, options, multiSelect: false }] }, {
        intent, think: 1400,
        run: () => ({ response: `User has answered your questions: "${question}"="${answer}". You can now continue with the user's answers in mind.` }),
      });
    },

    async todo(todos) {
      const input = { todos: todos.map(([status, content, activeForm]) => ({ content, status, activeForm })) };
      narrate('', 'TodoWrite');
      await post({ ...base(), hook_event_name: 'PreToolUse', tool_name: 'TodoWrite', tool_input: input });
      await post({ ...base(), hook_event_name: 'PostToolUse', tool_name: 'TodoWrite', tool_input: input,
        tool_response: { oldTodos: [], newTodos: input.todos } });
      await nap(250);
    },

    /** A note for the replay (e.g. which steps belong to "if you approve"). */
    mark(name, data) { record?.({ type: 'mark', name, ...(data ?? {}) }); },

    /** Working text with no tool call (thinking out loud between steps). */
    say(text) { narrate(text); },

    /** The agent's closing message for the turn, then Stop. */
    async finish(text) {
      narrate(text);
      await nap(300);
      await post({ ...base(), hook_event_name: 'Stop', stop_hook_active: false });
      await nap(900);
    },
  };
}
