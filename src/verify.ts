/**
 * Deterministic verification: was each changed file exercised after its last
 * edit, by what, and did it pass? No AI — classification of the commands the
 * agent ran, their exit status, and their printed test summaries.
 *
 * Pure (no vscode/fs) so the extension (verify-before-done gate) and the
 * webview (Changes section) share one source of truth.
 */

export type CheckKind = 'test' | 'typecheck' | 'lint' | 'build' | 'run';

/** The minimal action shape both TraceNode (extension) and TimelineNode (webview) satisfy. */
export interface ActionLike {
  id: string;
  toolName: string;
  status: string;
  toolInput?: Record<string, unknown>;
  detail?: string;
  timestamp?: number;
  isBatch?: boolean;
  batchItems?: { status: string; toolInput?: Record<string, unknown>; detail?: string;
    testsRan?: ActionLike['testsRan']; coverage?: ActionLike['coverage'] }[];
  /** Test files a test run executed, with the module paths each imports
   *  (resolved, extensionless). Attached by the extension; see testEvidence.ts. */
  testsRan?: { file: string; imports: string[] }[];
  /** Test runs that wrote a coverage report: edited lines that executed, per file. */
  coverage?: Record<string, EditedLines>;
}

/** Edited, executable lines of one file that a test run executed; `missed` holds the text of the rest. */
export interface EditedLines { covered: number; total: number; missed?: string[] }

export const EDIT_TOOLS  = new Set(['Edit', 'MultiEdit', 'NotebookEdit']);
export const WRITE_TOOLS = new Set(['Write', 'FileWrite']);

/** Every individual call in order (batches flattened), with its owning action id. */
export function flatCalls(actions: ActionLike[]): (ActionLike & { ownerId: string; idx: number })[] {
  const out: (ActionLike & { ownerId: string; idx: number })[] = [];
  for (const a of actions) {
    if (a.toolName.startsWith('__')) continue;
    if (a.isBatch && a.batchItems) {
      for (const b of a.batchItems) out.push({ ...a, ...b, isBatch: false, batchItems: undefined, ownerId: a.id, idx: out.length });
    } else {
      out.push({ ...a, ownerId: a.id, idx: out.length });
    }
  }
  return out;
}

export function editedPath(a: Pick<ActionLike, 'toolName' | 'toolInput'>): string | null {
  if (!EDIT_TOOLS.has(a.toolName) && !WRITE_TOOLS.has(a.toolName)) return null;
  const p = a.toolInput?.file_path ?? a.toolInput?.path ?? a.toolInput?.notebook_path;
  return typeof p === 'string' ? p : null;
}

// ─── command classification ──────────────────────────────────────────────────

const RUNNER_PREFIX = /^(?:(?:\w+=\S*\s+)*)(?:time\s+|sudo\s+|npx\s+(?:-y\s+)?|bunx\s+|pnpm\s+(?:exec|dlx)\s+|yarn\s+(?:exec|dlx)\s+|uv\s+run\s+|poetry\s+run\s+|pipenv\s+run\s+|python3?\s+-m\s+|dotenv\s+(?:--\s+)?)*/;

const KIND_PATTERNS: [CheckKind, RegExp][] = [
  ['test', /^(?:vitest|jest|mocha|ava|tap|pytest|py\.test|unittest|nosetests|rspec|phpunit|playwright\s+test|cypress\s+run|deno\s+test|bun\s+test|go\s+test|cargo\s+(?:test|nextest)|dotnet\s+test|mvn\s+(?:test|verify)|gradle(?:w)?\s+test|\.\/gradlew\s+test|make\s+(?:test|check)|pio\s+test|node\s+--test|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test(?::[\w-]+)?)\b/],
  ['typecheck', /^(?:tsc|vue-tsc|mypy|pyright|flow|cargo\s+check|go\s+vet|(?:npm|pnpm|yarn|bun)\s+run\s+(?:typecheck|type-check|check-types|tsc|compile))\b/],
  ['lint', /^(?:eslint|ruff|flake8|pylint|biome|stylelint|golangci-lint|rubocop|prettier\s+(?:--check|-c)|cargo\s+clippy|(?:npm|pnpm|yarn|bun)\s+run\s+lint(?::[\w-]+)?)\b/],
  ['build', /^(?:(?:npm|pnpm|yarn|bun)\s+run\s+build(?::[\w-]+)?|vite\s+build|webpack|rollup|esbuild|next\s+build|cargo\s+build|go\s+build|make\b|cmake\s+--build|gradle(?:w)?\s+build|mvn\s+(?:package|compile)|pio\s+run|xcodebuild|swift\s+build)\b/],
];

/** Drop heredoc bodies (`cat > f <<'EOF' … EOF`, `python3 - <<PY … PY`): their
 *  text is data — notes, scripts — not commands this shell runs. */
export function stripHeredocs(command: string): string {
  const lines = command.split('\n');
  const out: string[] = [];
  let end: string | null = null;
  for (const line of lines) {
    if (end !== null) { if (line.trim() === end) end = null; continue; }
    out.push(line);
    const m = /<<-?\s*['"]?([A-Za-z_][\w-]*)['"]?/.exec(line);
    if (m) end = m[1];
  }
  return out.join('\n');
}

/** Split a shell one-liner into its command stages (outside quotes). */
export function shellStages(command: string): string[] {
  command = stripHeredocs(command);
  const stages: string[] = [];
  let cur = '', q: string | null = null;
  for (let i = 0; i < command.length; i++) {
    const c = command[i];
    if (q) { cur += c; if (c === q) q = null; continue; }
    if (c === '"' || c === "'") { q = c; cur += c; continue; }
    const two = command.slice(i, i + 2);
    if (two === '&&' || two === '||') { stages.push(cur); cur = ''; i++; continue; }
    if (c === ';' || c === '|' || c === '\n') { stages.push(cur); cur = ''; continue; }
    cur += c;
  }
  stages.push(cur);
  return stages.map((s) => s.trim()).filter(Boolean);
}

/**
 * Reduce a stage to "tool args": strip env/runner prefixes and resolve direct
 * script invocations — `node node_modules/typescript/bin/tsc` → `tsc`,
 * `$NODE node_modules/vitest/vitest.mjs run` → `vitest run`,
 * `./node_modules/.bin/eslint .` → `eslint .`.
 */
const KNOWN_TOOL = /^(?:npm|pnpm|yarn|bun|bunx|npx|node|deno|tsx|ts-node|vitest|jest|mocha|ava|tap|pytest|py\.test|python3?|uv|poetry|pipenv|rspec|phpunit|playwright|cypress|go|cargo|dotnet|mvn|gradlew?|make|cmake|pio|tsc|vue-tsc|mypy|pyright|flow|eslint|ruff|flake8|pylint|biome|stylelint|golangci-lint|rubocop|prettier|vite|webpack|rollup|esbuild|next|xcodebuild|swift|git|rm|pip3?|gem|ruby|bash|sh)$/;
const DATA_CMD = /^(?:echo|printf|cat|grep|egrep|rg|sed|awk|head|tail|less|more|ls|find|wc|sort|uniq|tee|which|type|man|jq|cut|tr|diff)$/;
const toolName = (t: string) => (t.split('/').pop() ?? t).replace(/\.[cm]?js$/, '');

export function normalizeStage(stage: string): string {
  let s = stage.replace(/^\(+/, '').trim().replace(RUNNER_PREFIX, '');
  let tokens = s.split(/[ \t]+/);
  // Skip wrappers before the real tool: `env -i A=1 npm test`, `timeout 60 pytest`,
  // a helper function (`run $N/npm run lint`), `nice -n 10 make`.
  // Never skip past a command that only prints or searches text (`echo npm test`).
  if (!DATA_CMD.test(tokens[0] ?? '')) {
    const k = tokens.findIndex((t, i) => KNOWN_TOOL.test(toolName(t)) || (i === 0 && /^\$\{?\w+\}?$/.test(t)));
    if (k > 0) tokens = tokens.slice(k);
  }
  if (tokens.length > 1 && /(?:^|\/)(?:node|bun|deno)$|^\$\{?\w+\}?$/.test(tokens[0]) && /[/.]/.test(tokens[1])) tokens.shift();
  if (tokens[0]?.includes('/')) {
    tokens[0] = tokens[0].split('/').pop()!.replace(/\.[cm]?js$/, '');
  }
  s = tokens.join(' ');
  return s;
}

/** The strongest kind of check a command performs, or null. `cd x && npm test | tail` → 'test'. */
export function classifyCheck(command: string): CheckKind | null {
  const rank: CheckKind[] = ['test', 'typecheck', 'lint', 'build'];
  let best: CheckKind | null = null;
  for (const stage of shellStages(command)) {
    const s = normalizeStage(stage);
    for (const [kind, re] of KIND_PATTERNS) {
      if (re.test(s) && (best === null || rank.indexOf(kind) < rank.indexOf(best))) best = kind;
    }
  }
  return best;
}

/** The normalized stage that makes a command a check (for display), or null. */
export function checkStage(command: string): string | null {
  for (const stage of shellStages(command)) {
    const s = normalizeStage(stage);
    // Display only: drop redirections (`2>&1`, `> out.log`) — noise to a reader.
    if (KIND_PATTERNS.some(([, re]) => re.test(s))) return s.replace(/\s+\d?>>?&?\s*\S+/g, '').trim();
  }
  return null;
}

/** Running the edited file directly (`node src/x.js`, `python tool.py`) exercises it. */
function runsFile(command: string, path: string): boolean {
  const base = path.split('/').pop() ?? '';
  if (base.length < 4 || !/\.(?:[cm]?[jt]sx?|py|rb|go|sh|php|pl)$/.test(base)) return false;
  return shellStages(command).some((s) => /^(?:node|tsx|ts-node|deno\s+run|bun|python3?|ruby|go\s+run|bash|sh|php|perl)\s/.test(s.trim().replace(RUNNER_PREFIX, '')) && s.includes(base));
}

// ─── test output ─────────────────────────────────────────────────────────────

/**
 * Pass/fail from the printed summary of common runners — catches failures a
 * pipe hides (`npm test | tail` exits 0 even when tests fail).
 */
export function testOutcome(output: string | undefined): 'passed' | 'failed' | null {
  if (!output) return null;
  const o = output.replace(/\\n/g, '\n');
  const failed =
    /\bTests?:?\s+\d+\s+failed\b/i.test(o) ||                     // vitest / jest
    /\b\d+\s+failed\b.*\b(?:passed|in\s+[\d.]+s)\b/i.test(o) ||   // pytest summary line
    /=+ .*\b\d+ (?:failed|errors?)\b.* =+/i.test(o) ||
    /\b\d+\s+failing\b/i.test(o) ||                                // mocha
    /^# fail\s+[1-9]/m.test(o) ||                                  // node --test / tap
    /^ℹ fail\s+[1-9]/m.test(o) ||                                  // node --test spec reporter
    /\btest result: FAILED\b/.test(o) ||                           // cargo
    /^(?:--- )?FAIL\b/m.test(o) ||                                 // go test
    /\bTest Files\s+\d+\s+failed\b/i.test(o);
  if (failed) return 'failed';
  const passed =
    /\bTests?:?\s+\d+\s+passed\b/i.test(o) ||
    /=+ \d+ passed\b/i.test(o) ||
    /\b\d+\s+passing\b/i.test(o) ||
    /^# pass\s+\d+/m.test(o) ||
    /^ℹ pass\s+\d+/m.test(o) ||
    /\btest result: ok\b/.test(o) ||
    /^ok\s+\S+/m.test(o);
  return passed ? 'passed' : null;
}

/**
 * Names of the tests a run reports as failed (TAP, node spec, vitest/jest,
 * pytest, go). Used as evidence: "failed: “refund is idempotent”".
 */
export function failingTests(output: string | undefined): string[] {
  if (!output) return [];
  const o = output.replace(/\\n/g, '\n');
  const found: string[] = [];
  const add = (name: string | undefined) => {
    const n = name?.trim().replace(/\s+#.*$/, '');
    if (n && !found.includes(n) && found.length < 8) found.push(n);
  };
  for (const m of o.matchAll(/^\s*not ok \d+ - (.+)$/gm)) add(m[1]);                       // TAP
  for (const m of o.matchAll(/^\s*✖ (.+?)(?: \([\d.]+m?s\))?$/gm)) if (!/^failing tests:?$/i.test(m[1])) add(m[1]); // node spec
  for (const m of o.matchAll(/^\s*(?:×|✕|✗) (.+?)(?: \d+m?s)?$/gm)) add(m[1].replace(/^\S+\.(?:test|spec)\.[cm]?[jt]sx? > /, '')); // vitest / jest
  for (const m of o.matchAll(/^FAILED (\S+?)(?: - .*)?$/gm)) add(m[1].split('::').slice(1).join('::') || m[1]); // pytest
  for (const m of o.matchAll(/^--- FAIL: (\S+)/gm)) add(m[1]);                             // go
  return found;
}

/** A check call's outcome: printed summary wins over exit status. */
export function checkFailed(call: Pick<ActionLike, 'status' | 'detail'>, kind: CheckKind): boolean {
  if (kind === 'test') {
    const o = testOutcome(call.detail);
    if (o) return o === 'failed';
  }
  return call.status === 'error';
}

// ─── per-file verification ───────────────────────────────────────────────────

export type VerifyStatus = 'tested' | 'checked' | 'failed' | 'unverified';

export interface Verification {
  status: VerifyStatus;
  /** The check that decided it. */
  by?: { kind: CheckKind; command: string; actionId: string };
  /** Test files that ran after the edit AND import this file. */
  coveredBy?: string[];
  /** A test run happened after the edit, listed its files, and none import this one. */
  noTestImportsIt?: boolean;
  /** From a coverage report written by that run: edited lines that executed. */
  lines?: EditedLines;
}

const stripExt = (p: string) => p.replace(/\.(?:[cm]?[jt]sx?|py|go|rs|rb|vue|svelte)$/, '').replace(/\/index$/, '');

export function verifyFiles(actions: ActionLike[]): Map<string, Verification> {
  const calls = flatCalls(actions);
  const lastEdit = new Map<string, number>();
  calls.forEach((c, i) => { const p = editedPath(c); if (p) lastEdit.set(p, i); });

  const out = new Map<string, Verification>();
  for (const [path, editIdx] of lastEdit) {
    let test: { c: typeof calls[number]; failed: boolean } | null = null;
    let other: { c: typeof calls[number]; kind: CheckKind; failed: boolean } | null = null;
    for (const c of calls.slice(editIdx + 1)) {
      if (c.toolName !== 'Bash' || c.status === 'pending') continue;
      const command = typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
      const kind = classifyCheck(command) ?? (runsFile(command, path) ? 'run' : null);
      if (!kind) continue;
      if (kind === 'test') test = { c, failed: checkFailed(c, 'test') };
      else other = { c, kind, failed: checkFailed(c, kind) };
    }

    if (test) {
      const command = String(test.c.toolInput?.command ?? '');
      const ran = test.c.testsRan ?? [];
      const target = stripExt(path);
      const stem = `stem:${(path.split('/').pop() ?? '').replace(/\.[^.]+$/, '')}`;
      const coveredBy = ran
        .filter((t) => t.imports.some((m) => m === stem || stripExt(m) === target))
        .map((t) => t.file);
      const lines = test.c.coverage?.[path];
      out.set(path, {
        status: test.failed ? 'failed' : 'tested',
        by: { kind: 'test', command, actionId: test.c.ownerId },
        coveredBy: coveredBy.length ? coveredBy : undefined,
        // Coverage is the stronger evidence: when it exists, it decides.
        noTestImportsIt: lines
          ? (!test.failed && lines.covered === 0 ? true : undefined)
          : (!test.failed && ran.length > 0 && coveredBy.length === 0 && !isTestFile(path) ? true : undefined),
        lines,
      });
    } else if (other) {
      out.set(path, {
        status: other.failed ? 'failed' : 'checked',
        by: { kind: other.kind, command: String(other.c.toolInput?.command ?? ''), actionId: other.c.ownerId },
      });
    } else {
      out.set(path, { status: 'unverified' });
    }
  }
  return out;
}

export function isTestFile(path: string): boolean {
  return /(?:^|\/)(?:__tests__|tests?)\/|\.(?:test|spec)\.[cm]?[jt]sx?$|(?:^|\/)test_[^/]+\.py$|_test\.(?:py|go)$/.test(path);
}

/** Files whose verification is meaningful (code, not docs or assets). */
export function isCodeFile(path: string): boolean {
  return /\.(?:[cm]?[jt]sx?|py|go|rs|rb|java|kt|swift|c|cc|cpp|h|hpp|cs|php|vue|svelte|ino|scala|ex|exs|sql|sh)$/.test(path);
}

export function summarizeVerify(v: Verification): string {
  switch (v.status) {
    case 'tested':
      if (v.lines) {
        return v.lines.covered === 0
          ? 'tests ran, edited lines never executed'
          : `tested · ${v.lines.covered}/${v.lines.total} edited lines ran`;
      }
      if (v.coveredBy?.length) return `tested by ${v.coveredBy.map((f) => f.split('/').pop()).join(', ')}`;
      return v.noTestImportsIt ? 'tests ran, none import it' : 'tested';
    case 'checked': return v.by?.kind === 'run' ? 'ran it' : `${v.by?.kind ?? 'checked'} only`;
    case 'failed': return `${v.by?.kind === 'test' ? 'tests' : v.by?.kind ?? 'check'} failing`;
    default: return 'not checked since edit';
  }
}
