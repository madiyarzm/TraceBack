/**
 * Plain-language step text: any tool call → a verb and the thing it acted on,
 * the way a person would say it ("Searched “invoice.paid”", "Ran the test
 * suite", "Searched docs “birthday paradox”"). Never a raw tool id.
 *
 * Pure (no vscode/fs): shared by the extension and the webview.
 */
import { classifyCheck, normalizeStage, shellStages } from './verify';

export interface StepText {
  verb: string;
  /** What it acted on; may be empty. */
  object: string;
  /** Object is code-like (a command or pattern) and reads best in mono. */
  mono?: boolean;
}

const base = (p: unknown) => (typeof p === 'string' && p ? p.split('/').filter(Boolean).pop() ?? p : '');
const clip = (s: string, n = 60) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const str = (v: unknown) => (typeof v === 'string' ? v : '');

/** Imperative description ("Run the test suite") → past tense ("Ran", "the test suite"). */
const PAST: Record<string, string> = {
  run: 'Ran', show: 'Showed', list: 'Listed', check: 'Checked', install: 'Installed', build: 'Built',
  create: 'Created', delete: 'Deleted', remove: 'Removed', start: 'Started', stop: 'Stopped',
  find: 'Found', search: 'Searched', get: 'Got', fetch: 'Fetched', count: 'Counted', print: 'Printed',
  compile: 'Compiled', test: 'Tested', lint: 'Linted', format: 'Formatted', update: 'Updated',
  commit: 'Committed', push: 'Pushed', pull: 'Pulled', clone: 'Cloned', open: 'Opened', kill: 'Stopped',
  move: 'Moved', copy: 'Copied', read: 'Read', view: 'Viewed', verify: 'Verified', measure: 'Measured',
  generate: 'Generated', make: 'Made', apply: 'Applied', add: 'Added', set: 'Set', reset: 'Reset',
  restore: 'Restored', stage: 'Staged', inspect: 'Inspected', look: 'Looked', query: 'Queried',
  send: 'Sent', write: 'Wrote', edit: 'Edited', download: 'Downloaded', upload: 'Uploaded',
  deploy: 'Deployed', type: 'Type-checked', benchmark: 'Benchmarked', profile: 'Profiled',
  rename: 'Renamed', merge: 'Merged', rebase: 'Rebased', switch: 'Switched', checkout: 'Checked out',
  compare: 'Compared', diff: 'Diffed', extract: 'Extracted', parse: 'Parsed', validate: 'Validated',
  confirm: 'Confirmed', reproduce: 'Reproduced', try: 'Tried', retry: 'Retried', preview: 'Previewed',
};

function fromDescription(description: string): StepText {
  const d = description.trim().replace(/\.$/, '');
  const [first, ...rest] = d.split(/\s+/);
  const past = PAST[first.toLowerCase()];
  if (past) return { verb: past, object: clip(rest.join(' '), 70) };
  return { verb: 'Ran', object: clip(d.charAt(0).toLowerCase() + d.slice(1), 70) };
}

const CHECK_TEXT = { test: 'the tests', typecheck: 'the type checker', lint: 'the linter', build: 'the build', run: 'it' } as const;

/** One shell stage → what it does, without a description to go on. */
function fromStage(stage: string): StepText {
  const s = normalizeStage(stage);
  const kind = classifyCheck(s);
  if (kind) return kind === 'build' ? { verb: 'Built', object: 'the project' } : { verb: 'Ran', object: CHECK_TEXT[kind] };
  const [cmd, sub, ...args] = s.split(/\s+/);
  const firstArg = args.find((a) => !a.startsWith('-')) ?? '';
  if (cmd === 'git') {
    const git: Record<string, StepText> = {
      status: { verb: 'Checked', object: 'git status' },
      log: { verb: 'Read', object: 'git history' },
      diff: { verb: 'Reviewed', object: 'the diff' },
      show: { verb: 'Viewed', object: firstArg ? `commit ${clip(firstArg, 12)}` : 'a commit' },
      add: { verb: 'Staged', object: 'changes' },
      commit: { verb: 'Committed', object: 'changes' },
      push: { verb: 'Pushed', object: firstArg || 'the branch' },
      pull: { verb: 'Pulled', object: 'changes' },
      checkout: { verb: 'Switched to', object: firstArg },
      switch: { verb: 'Switched to', object: firstArg },
      stash: { verb: 'Stashed', object: 'changes' },
      branch: { verb: 'Listed', object: 'branches' },
      blame: { verb: 'Read', object: `blame for ${base(firstArg)}` },
    };
    return git[sub] ?? { verb: 'Ran', object: clip(s, 60), mono: true };
  }
  if (/^(?:npm|pnpm|yarn|bun)$/.test(cmd) && /^(?:i|install|add)$/.test(sub ?? '')) {
    const pkgs = [firstArg, ...args.slice(args.indexOf(firstArg) + 1)].filter((a) => a && !a.startsWith('-'));
    return pkgs.length ? { verb: 'Installed', object: clip(pkgs.join(', '), 60) } : { verb: 'Installed', object: 'dependencies' };
  }
  if (/^pip3?$/.test(cmd) && sub === 'install') return { verb: 'Installed', object: clip(args.filter((a) => !a.startsWith('-')).join(', ') || 'dependencies', 60) };
  if (/^(?:node|deno|bun)$/.test(cmd) && sub === '-e') return { verb: 'Ran', object: 'a Node snippet' };
  if (/^python3?$/.test(cmd) && (sub === '-c' || sub === '-')) return { verb: 'Ran', object: 'a Python snippet' };
  if (/^(?:node|python3?|tsx|ts-node|bash|sh|ruby|go)$/.test(cmd) && sub) return { verb: 'Ran', object: base(sub) };
  if (cmd === 'ls' || cmd === 'tree') return { verb: 'Listed', object: firstArg || base(sub) || 'files' };
  if (/^(?:cat|head|tail|less|bat|wc)$/.test(cmd) && sub) return { verb: 'Read', object: base(sub.startsWith('-') ? firstArg : sub) };
  if (/^(?:grep|rg|ag|ack)$/.test(cmd)) return { verb: 'Searched', object: clip(s.split(/\s+/).slice(1).filter((a) => !a.startsWith('-'))[0]?.replace(/^['"]|['"]$/g, '') ?? '', 50), mono: true };
  if (cmd === 'find') return { verb: 'Found', object: 'files' };
  if (cmd === 'rm') return { verb: 'Deleted', object: [sub, ...args].filter((a) => a && !a.startsWith('-')).map(base).join(', ') };
  if (cmd === 'mkdir') return { verb: 'Created', object: `folder ${base([sub, ...args].find((a) => a && !a.startsWith('-')))}` };
  if (cmd === 'mv' || cmd === 'cp') return { verb: cmd === 'mv' ? 'Moved' : 'Copied', object: base(sub) };
  if (cmd === 'curl' || cmd === 'wget') {
    const url = [sub, ...args].find((a) => /^https?:/.test(a ?? '')) ?? '';
    try { return { verb: 'Called', object: new URL(url).host }; } catch { return { verb: 'Called', object: 'a URL' }; }
  }
  if (cmd === 'cd') return { verb: 'Changed', object: 'directory' };
  return { verb: 'Ran', object: clip(s, 60), mono: true };
}

function fromCommand(command: string): StepText {
  // Skip setup stages (cd, export) — the work is what follows them.
  const stages = shellStages(command).map((s) => s.trim()).filter(Boolean);
  const real = stages.filter((s) => !/^(?:cd|export|set|source|\.)\s/.test(normalizeStage(s)) && !/^(?:tail|head|grep|sort|uniq|wc|cat|tee|less|jq)\b/.test(normalizeStage(s)) || stages.length === 1);
  const pick = real.length ? real : stages;
  const first = fromStage(pick[0] ?? command);
  const more = pick.length - 1;
  return more > 0 && first.mono ? { ...first, object: `${first.object} +${more}` } : first;
}

/** Words of an MCP tool name ("search_issues" → ["search", "issues"]). */
const words = (name: string) => name.replace(/([a-z])([A-Z])/g, '$1 $2').split(/[_\-\s]+/).filter(Boolean).map((w) => w.toLowerCase());

function fromMcp(toolName: string, input: Record<string, unknown>): StepText {
  const parts = toolName.split('__');
  const server = (parts[1] ?? '').replace(/^claude_ai_/, '').replace(/[_-]+/g, ' ');
  const tool = words(parts.slice(2).join('_'));
  if (tool.length > 1 && tool[0] === server.toLowerCase()) tool.shift(); // notion-create-pages → create pages
  const [verbWord, ...rest] = tool;
  const past = PAST[verbWord ?? ''];
  const arg = ['query', 'q', 'title', 'name', 'url', 'path', 'id', 'text'].map((k) => str(input[k])).find(Boolean)
    ?? Object.values(input).map(str).find(Boolean) ?? '';
  const what = rest.length ? `${server} ${rest.join(' ')}` : server;
  const object = arg ? `${what} “${clip(arg, 50)}”` : what;
  return past ? { verb: past, object } : { verb: 'Used', object: `${server} ${tool.join(' ')}${arg ? ` “${clip(arg, 50)}”` : ''}` };
}

export function describeStep(toolName: string, input: Record<string, unknown> = {}): StepText {
  const file = base(input.file_path ?? input.notebook_path ?? input.path);
  switch (toolName) {
    case 'Read': {
      const offset = Number(input.offset);
      const limit = Number(input.limit);
      const range = Number.isFinite(offset) && offset > 0 ? ` lines ${offset}–${offset + (Number.isFinite(limit) ? limit : 0)}` : '';
      return { verb: 'Read', object: `${file}${range}` };
    }
    case 'Edit': case 'MultiEdit': return { verb: 'Edited', object: file };
    case 'Write': case 'FileWrite': return { verb: 'Wrote', object: file };
    case 'NotebookEdit': return { verb: 'Edited', object: file };
    case 'Grep': {
      const pattern = str(input.pattern);
      const where = str(input.glob) || (str(input.path) && /\.[\w]+$/.test(str(input.path)) ? base(input.path) : '');
      return { verb: 'Searched', object: `“${clip(pattern, 50)}”${where ? ` in ${where}` : ''}` };
    }
    case 'Glob': return { verb: 'Found files', object: clip(str(input.pattern), 50), mono: true };
    case 'Bash': {
      const description = str(input.description);
      if (description) return fromDescription(description);
      return fromCommand(str(input.command));
    }
    case 'WebSearch': return { verb: 'Searched the web', object: `“${clip(str(input.query), 60)}”` };
    case 'WebFetch': {
      try { const u = new URL(str(input.url)); return { verb: 'Opened', object: clip(u.host + (u.pathname === '/' ? '' : u.pathname), 60) }; } catch { return { verb: 'Opened', object: 'a page' }; }
    }
    case 'Agent': case 'Task': return { verb: 'Delegated', object: clip(str(input.description) || str(input.subagent_type) || 'a subtask', 60) };
    case 'AskUserQuestion': {
      const q = Array.isArray(input.questions) ? (input.questions as { question?: string }[])[0]?.question : undefined;
      return { verb: 'Asked you', object: clip(q ?? '', 70) };
    }
    case 'TodoWrite': case 'TaskCreate': case 'TaskUpdate': return { verb: 'Updated', object: 'the plan' };
    case 'Skill': return { verb: 'Used skill', object: str(input.skill) || str(input.name) };
    case 'ExitPlanMode': return { verb: 'Proposed', object: 'a plan' };
    case 'BashOutput': return { verb: 'Checked', object: 'background output' };
    case 'KillShell': case 'KillBash': return { verb: 'Stopped', object: 'a background command' };
    case 'ToolSearch': return { verb: 'Loaded', object: 'tools' };
    case 'LS': return { verb: 'Listed', object: file || 'files' };
    default:
      if (toolName.startsWith('mcp__')) return fromMcp(toolName, input);
      return { verb: toolName, object: '' };
  }
}

/** Several steps as one line: "Read webhooks.js, plans.js +2" or "Checked git status, read git history". */
export function describeSteps(steps: StepText[]): { verb: string; object: string } {
  const uniq: StepText[] = [];
  for (const s of steps) if (!uniq.some((u) => u.verb === s.verb && u.object === s.object)) uniq.push(s);
  if (!uniq.length) return { verb: '', object: '' };
  const sameVerb = uniq.every((s) => s.verb === uniq[0].verb);
  if (sameVerb) {
    const objs = uniq.map((s) => s.object).filter(Boolean);
    return { verb: uniq[0].verb, object: objs.slice(0, 3).join(', ') + (objs.length > 3 ? ` +${objs.length - 3}` : '') };
  }
  const phrases = uniq.map((s, i) => `${i === 0 ? s.verb : s.verb.charAt(0).toLowerCase() + s.verb.slice(1)}${s.object ? ` ${s.object}` : ''}`);
  return { verb: '', object: phrases.slice(0, 3).join(', ') + (phrases.length > 3 ? ` +${phrases.length - 3}` : '') };
}
