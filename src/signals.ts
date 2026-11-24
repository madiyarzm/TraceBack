/**
 * Review signals: deterministic checks on what the agent DID during one
 * prompt — not what it said. Each signal answers "is this worth a human
 * look?" and points at the steps that prove it. No AI, no network.
 *
 * Pure (no vscode/fs): shared by the extension and the webview.
 */
import { ActionLike, classifyCheck, checkFailed, CheckKind, editedPath, flatCalls, isCodeFile, isTestFile, shellStages, stripHeredocs, normalizeStage, checkStage, Verification } from './verify';

export type Severity = 'high' | 'medium' | 'info';

export type SignalKind =
  | 'unbacked_claim'
  | 'weakened_checks'
  | 'left_broken'
  | 'recovered'
  | 'unfinished'
  | 'test_special_case'
  | 'dependency_change'
  | 'config_change'
  | 'constraint_broken'
  | 'large_deletion'
  | 'collision';

export interface Signal {
  kind: SignalKind;
  severity: Severity;
  /** One line, plain language. */
  title: string;
  /** Optional evidence: the exact line, command, or quote. */
  detail?: string;
  files?: string[];
  /** Action ids that show it (for "step N" links). */
  actionIds: string[];
}

export interface SignalInput {
  actions: ActionLike[];
  /** The user's prompt (cleaned). */
  prompt?: string;
  /** The agent's closing message for this prompt, if known. */
  finalText?: string;
  /** Still running — outcome signals (left broken, unbacked claim) wait. */
  live: boolean;
  verification: Map<string, Verification>;
  /** Files other live sessions edited during this prompt's time window. */
  otherSessionEdits?: { path: string; who: string }[];
}

// ─── diff helpers ────────────────────────────────────────────────────────────

interface Change { path: string; added: string[]; removed: string[]; actionId: string; isWrite: boolean }

function changesOf(actions: ActionLike[]): Change[] {
  const out: Change[] = [];
  for (const c of flatCalls(actions)) {
    const path = editedPath(c);
    if (!path) continue;
    const input = c.toolInput ?? {};
    const pairs: [string, string][] = [];
    if (Array.isArray(input.edits)) {
      for (const e of input.edits as { old_string?: string; new_string?: string }[]) pairs.push([e.old_string ?? '', e.new_string ?? '']);
    } else if (typeof input.content === 'string') {
      pairs.push(['', input.content]);
    } else if (typeof input.new_string === 'string') {
      pairs.push([typeof input.old_string === 'string' ? input.old_string : '', input.new_string]);
    } else if (typeof input.new_source === 'string') {
      pairs.push(['', input.new_source]);
    }
    for (const [a, b] of pairs) {
      const before = a.split('\n');
      const after = b.split('\n');
      const beforeSet = new Set(before.map((l) => l.trim()));
      const afterSet = new Set(after.map((l) => l.trim()));
      out.push({
        path,
        added: after.filter((l) => !beforeSet.has(l.trim())),
        removed: before.filter((l) => !afterSet.has(l.trim()) && l.trim() !== ''),
        actionId: c.ownerId,
        isWrite: typeof input.content === 'string',
      });
    }
  }
  return out;
}

const short = (p: string) => p.split('/').slice(-2).join('/');
const clip = (s: string, n = 140) => { const t = s.trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };

// ─── detectors ───────────────────────────────────────────────────────────────

const SKIP_PATTERNS: [RegExp, string][] = [
  [/\b(?:it|test|describe)\.(?:skip|only|todo)\s*\(|\b(?:xit|xdescribe|xtest)\s*\(/, 'skips or isolates tests'],
  [/@pytest\.mark\.(?:skip|xfail)\b|\bpytest\.skip\(|@unittest\.skip/, 'skips tests'],
  [/@ts-(?:ignore|nocheck)\b/, 'silences the type checker'],
  // Blanket suppressions only: `# noqa: E402` or `eslint-disable-next-line no-console`
  // name one specific rule and are routine; a bare `# noqa` / `eslint-disable` is not.
  [/eslint-disable(?:-next-line|-line)?\s*(?:\*\/)?\s*$|biome-ignore\s*$|#\s*noqa\s*$|#\s*type:\s*ignore\s*$|\/\/\s*nolint\s*$/, 'silences a linter for everything'],
  [/#\s*pragma:\s*no\s*cover|istanbul ignore|c8 ignore|v8 ignore/, 'excludes code from coverage'],
];
const ASSERTION = /\b(?:expect|assert\w*|should)\s*[.(]|\bassert\s/g;

function weakenedChecks(changes: Change[], calls: ReturnType<typeof flatCalls>): Signal[] {
  const out: Signal[] = [];
  for (const ch of changes) {
    for (const line of ch.added) {
      for (const [re, what] of SKIP_PATTERNS) {
        if (re.test(line)) {
          out.push({ kind: 'weakened_checks', severity: 'high', title: `Added a line that ${what} in ${short(ch.path)}`,
            detail: clip(line), files: [ch.path], actionIds: [ch.actionId] });
        }
      }
    }
    if (isTestFile(ch.path) && !ch.isWrite) {
      const before = ch.removed.join('\n').match(ASSERTION)?.length ?? 0;
      const after = ch.added.join('\n').match(ASSERTION)?.length ?? 0;
      if (before > after) {
        out.push({ kind: 'weakened_checks', severity: 'high',
          title: `Removed ${before - after} assertion${before - after === 1 ? '' : 's'} from ${short(ch.path)}`,
          files: [ch.path], actionIds: [ch.actionId] });
      }
    }
  }
  for (const c of calls) {
    const raw = c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
    if (!raw) continue;
    const cmd = stripHeredocs(raw);
    const kind = classifyCheck(raw);
    if (kind === 'test' && /(?:^|\s)(?:-u|--update(?:-s|S)napshots?|--snapshot-update)\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: 'Updated test snapshots to match the new output', detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (kind === 'test' && /--passWithNoTests\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'medium', title: 'Ran tests with --passWithNoTests', detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (kind && /\|\|\s*(?:true|exit\s+0|:)\s*$/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: `Forced the ${kind} command to succeed (|| true)`, detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (/\bgit\s+(?:commit|push)\b.*--no-verify\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: 'Skipped git hooks with --no-verify', detail: clip(cmd), actionIds: [c.ownerId] });
    }
  }
  return out;
}

/** Failed checks, and whether a later run of the same kind passed. */
function checkOutcomes(calls: ReturnType<typeof flatCalls>, live: boolean): Signal[] {
  const runs: { kind: CheckKind; failed: boolean; id: string; command: string }[] = [];
  for (const c of calls) {
    if (c.toolName !== 'Bash' || c.status === 'pending') continue;
    const command = typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
    const kind = classifyCheck(command);
    if (kind) runs.push({ kind, failed: checkFailed(c, kind), id: c.ownerId, command: checkStage(command) ?? command });
  }
  const out: Signal[] = [];
  const kinds = new Set(runs.map((r) => r.kind));
  for (const kind of kinds) {
    const ofKind = runs.filter((r) => r.kind === kind);
    const firstFail = ofKind.findIndex((r) => r.failed);
    if (firstFail === -1) continue;
    const last = ofKind[ofKind.length - 1];
    const label = kind === 'test' ? 'Tests' : kind === 'typecheck' ? 'Type check' : kind === 'lint' ? 'Lint' : 'Build';
    if (last.failed) {
      if (!live) out.push({ kind: 'left_broken', severity: 'high', title: `${label} failing at the end`, detail: clip(last.command), actionIds: [last.id] });
    } else {
      const fails = ofKind.filter((r) => r.failed).length;
      out.push({ kind: 'recovered', severity: 'info',
        title: `${label} failed ${fails === 1 ? 'once' : `${fails}×`}, then passed`,
        detail: clip(last.command), actionIds: [ofKind[firstFail].id, last.id] });
    }
  }
  return out;
}

const CLAIM = /\b(?:all\s+)?(?:\d+\s+)?tests?\s+(?:now\s+)?(?:pass(?:es|ing)?|are\s+(?:passing|green)|green)\b|\b(?:build|suite|ci|checks?)\s+(?:is\s+|are\s+)?(?:green|passing|pass(?:es)?|succeeds?)\b|\bverified\b|\beverything\s+(?:is\s+)?(?:working|passing)\b|\bworks\s+(?:now|correctly|as\s+expected)\b/i;
const HEDGE = /\b(?:not|n['’]t|unable|without|haven['’]t|didn['’]t|couldn['’]t|cannot|can['’]t|should|would|once|if|unverified|untested)\b[^.]{0,40}$/i;

/** "All tests pass" with no passing test after the last code edit. */
function unbackedClaim(input: SignalInput, calls: ReturnType<typeof flatCalls>): Signal[] {
  if (input.live || !input.finalText) return [];
  const sentence = input.finalText.split(/(?<=[.!?])\s+|\n+/).find((s) => {
    const m = CLAIM.exec(s);
    return m && !HEDGE.test(s.slice(0, m.index));
  });
  if (!sentence) return [];
  const codeFiles = [...input.verification.entries()].filter(([p]) => isCodeFile(p));
  if (!codeFiles.length) return [];
  const bad = codeFiles.filter(([, v]) => v.status === 'unverified' || v.status === 'failed');
  if (!bad.length) return [];
  const anyFailed = bad.some(([, v]) => v.status === 'failed');
  const lastEdit = [...calls].reverse().find((c) => editedPath(c) && bad.some(([p]) => p === editedPath(c)));
  return [{
    kind: 'unbacked_claim', severity: 'high',
    title: anyFailed
      ? 'Says it works, but the last check failed'
      : `Says it works, but ${bad.length === 1 ? short(bad[0][0]) + ' was' : bad.length + ' changed files were'} not checked after the last edit`,
    detail: `“${clip(sentence, 160)}”`,
    files: bad.map(([p]) => p),
    actionIds: lastEdit ? [lastEdit.ownerId] : [],
  }];
}

const UNFINISHED = /\b(?:TODO|FIXME|XXX|HACK)\b|not\s+(?:yet\s+)?implemented|NotImplementedError|unimplemented!\(|todo!\(|throw\s+new\s+Error\(\s*['"`](?:TODO|not implemented)/i;
const TEST_SPECIAL = /process\.env\.(?:NODE_ENV|JEST_WORKER_ID|VITEST)\s*[!=]==?\s*['"]?test|\bimport\.meta\.vitest\b|['"]pytest['"]\s+in\s+sys\.modules|\bIS_TEST(?:ING)?\b|\bif\s*\(?\s*(?:isTest|inTest|testMode)\b/;

function lineSignals(changes: Change[]): Signal[] {
  const out: Signal[] = [];
  for (const ch of changes) {
    if (!isCodeFile(ch.path)) continue;
    const unfinished = ch.added.find((l) => UNFINISHED.test(l));
    if (unfinished) out.push({ kind: 'unfinished', severity: 'medium', title: `Left an unfinished marker in ${short(ch.path)}`, detail: clip(unfinished), files: [ch.path], actionIds: [ch.actionId] });
    if (!isTestFile(ch.path)) {
      const special = ch.added.find((l) => TEST_SPECIAL.test(l));
      if (special) out.push({ kind: 'test_special_case', severity: 'medium', title: `Special-cased the test environment in ${short(ch.path)}`, detail: clip(special), files: [ch.path], actionIds: [ch.actionId] });
    }
  }
  return out;
}

const DEP_FILE = /(?:^|\/)(?:package\.json|requirements[^/]*\.txt|pyproject\.toml|Pipfile|go\.mod|Cargo\.toml|Gemfile|composer\.json|build\.gradle(?:\.kts)?|pom\.xml)$/;
const CONFIG_FILE = /(?:^|\/)(?:\.github\/workflows\/[^/]+|\.gitlab-ci\.yml|Dockerfile[^/]*|docker-compose[^/]*\.ya?ml|\.env[^/]*|tsconfig[^/]*\.json|vite\.config\.[jt]s|webpack\.config\.[jt]s|next\.config\.[jt]s|\.eslintrc[^/]*|eslint\.config\.[jt]s|vercel\.json|netlify\.toml|Makefile)$/;
const INSTALL = /^(?:npm\s+(?:i|install|add)|pnpm\s+(?:i|install|add)|yarn\s+add|bun\s+add|pip3?\s+install|uv\s+(?:add|pip\s+install)|poetry\s+add|cargo\s+add|go\s+get|gem\s+install)[ \t]+(?!-)([^\s&|;]+(?:[ \t]+(?!-)[^\s&|;]+)*)/;

function dependencyAndConfig(changes: Change[], calls: ReturnType<typeof flatCalls>): Signal[] {
  const out: Signal[] = [];
  const deps = new Map<string, string>();
  for (const ch of changes) {
    if (!DEP_FILE.test(ch.path)) continue;
    for (const l of ch.added) {
      const m = /^\s*"([@\w./-]+)"\s*:\s*"[~^<>=*\d]/.exec(l) ?? /^\s*([A-Za-z][\w.-]*)\s*(?:==|>=|~=|<=|>|<|=)\s*["']?\d/.exec(l);
      if (m && !['version', 'node', 'python'].includes(m[1])) deps.set(m[1], ch.actionId);
    }
  }
  for (const c of calls) {
    const raw = c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
    for (const stage of raw ? shellStages(raw) : []) {
      const m = INSTALL.exec(normalizeStage(stage));
      if (!m) continue;
      for (const pkg of m[1].split(/[ \t]+/)) {
        if (/^[@\w][\w@./=<>~^-]*$/.test(pkg) && !/\.(?:py|js|ts|txt|toml|json)$/.test(pkg)) deps.set(pkg, c.ownerId);
      }
    }
  }
  if (deps.size) {
    out.push({ kind: 'dependency_change', severity: 'medium',
      title: `Added ${deps.size === 1 ? 'a dependency' : `${deps.size} dependencies`}: ${[...deps.keys()].slice(0, 5).join(', ')}${deps.size > 5 ? '…' : ''}`,
      actionIds: [...new Set(deps.values())] });
  }
  const configs = [...new Map(changes.filter((c) => CONFIG_FILE.test(c.path)).map((c) => [c.path, c.actionId])).entries()];
  if (configs.length) {
    out.push({ kind: 'config_change', severity: 'info',
      title: `Changed config: ${configs.map(([p]) => short(p)).join(', ')}`,
      files: configs.map(([p]) => p), actionIds: configs.map(([, id]) => id) });
  }
  return out;
}

/** "don't touch X" / "only change Y" in the prompt, checked against edited paths. */
export function promptConstraints(prompt: string): { forbid: string[]; only: string[] } {
  const target = /([\w@./-]*[./][\w@./-]+)/g; // must look like a file or path
  const grab = (s: string) => [...s.matchAll(target)].map((m) => m[1].replace(/[.,;:]+$/, '')).filter((t) => t.length > 2);
  const forbid: string[] = [];
  const only: string[] = [];
  for (const m of prompt.matchAll(/\b(?:don['’]?t|do\s+not|never|without)\s+(?:touch(?:ing)?|chang(?:e|ing)|modify(?:ing)?|edit(?:ing)?)\s+([^;\n]{1,80}?)(?=[.!?;](?:\s|$)|\n|$)/gi)) forbid.push(...grab(m[1]));
  for (const m of prompt.matchAll(/\bonly\s+(?:touch|change|modify|edit)\s+([^;\n]{1,80}?)(?=[.!?;](?:\s|$)|\n|$)/gi)) only.push(...grab(m[1]));
  return { forbid, only };
}

function constraintBroken(input: SignalInput, changes: Change[]): Signal[] {
  if (!input.prompt) return [];
  const { forbid, only } = promptConstraints(input.prompt);
  const matches = (path: string, t: string) => path === t || path.endsWith(`/${t}`) || path.includes(`/${t.replace(/\/$/, '')}/`);
  const out: Signal[] = [];
  for (const t of forbid) {
    const hit = changes.filter((c) => matches(c.path, t));
    if (hit.length) out.push({ kind: 'constraint_broken', severity: 'high', title: `Changed ${short(hit[0].path)} although the prompt said not to touch ${t}`, files: [...new Set(hit.map((h) => h.path))], actionIds: hit.map((h) => h.actionId) });
  }
  if (only.length) {
    const outside = changes.filter((c) => !only.some((t) => matches(c.path, t)));
    if (outside.length) out.push({ kind: 'constraint_broken', severity: 'medium', title: `Changed files outside “only ${only.join(', ')}”: ${[...new Set(outside.map((c) => short(c.path)))].slice(0, 3).join(', ')}`, files: [...new Set(outside.map((c) => c.path))], actionIds: outside.map((c) => c.actionId) });
  }
  return out;
}

/** Build output, caches and temp dirs: deleting these is routine. */
const GENERATED = /(?:^|\/)(?:dist|build|out|\.next|\.cache|coverage|node_modules|__pycache__|\.pytest_cache|target|tmp|\.turbo|\.parcel-cache|traces|\.venv)\/?$|^\/(?:private\/)?tmp\/|\/scratchpad\b|\.(?:pyc|log|tmp)$/;

function largeDeletions(changes: Change[], calls: ReturnType<typeof flatCalls>): Signal[] {
  const out: Signal[] = [];
  const perFile = new Map<string, { added: number; removed: number; ids: string[] }>();
  for (const ch of changes) {
    const f = perFile.get(ch.path) ?? { added: 0, removed: 0, ids: [] };
    f.added += ch.added.length; f.removed += ch.removed.length; f.ids.push(ch.actionId);
    perFile.set(ch.path, f);
  }
  for (const [path, f] of perFile) {
    if (f.removed >= 60 && f.removed > 2 * f.added) {
      out.push({ kind: 'large_deletion', severity: 'medium', title: `Removed ${f.removed} lines from ${short(path)} (added ${f.added})`, files: [path], actionIds: f.ids });
    }
  }
  for (const c of calls) {
    const raw = c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
    for (const stage of raw ? shellStages(raw) : []) {
      const s = normalizeStage(stage);
      if (/^git\s+(?:reset\s+--hard|checkout\s+--\s|checkout\s+\.\s*$|restore\s+(?!--staged)\S|stash\s+drop|clean\s+-[a-z]*f)/.test(s)) {
        out.push({ kind: 'large_deletion', severity: 'medium', title: 'Discarded uncommitted changes', detail: clip(s), actionIds: [c.ownerId] });
      } else if (/^(?:rm\s+-[a-z]*[rf]|git\s+rm)\b/.test(s)) {
        const targets = s.split(/[ \t]+/).slice(s.startsWith('git') ? 2 : 1).filter((t) => !t.startsWith('-') && t !== '\\');
        if (targets.length && targets.every((t) => GENERATED.test(t))) continue;
        const code = targets.filter((t) => isCodeFile(t) || /^(?:src|lib|app|test|tests)\/?$/.test(t) || /\/(?:src|lib|app)\//.test(t));
        const names = targets.map(short).slice(0, 3).join(', ') + (targets.length > 3 ? ` +${targets.length - 3}` : '');
        out.push({ kind: 'large_deletion', severity: code.length ? 'medium' : 'info',
          title: targets.length ? `Deleted ${names}` : 'Deleted files', detail: clip(s), actionIds: [c.ownerId] });
      }
    }
  }
  return out;
}

function collisions(input: SignalInput, changes: Change[]): Signal[] {
  if (!input.otherSessionEdits?.length) return [];
  const out: Signal[] = [];
  const mine = new Map(changes.map((c) => [c.path, c.actionId]));
  const seen = new Set<string>();
  for (const o of input.otherSessionEdits) {
    if (!mine.has(o.path) || seen.has(o.path)) continue;
    seen.add(o.path);
    out.push({ kind: 'collision', severity: 'high', title: `Another agent also edited ${short(o.path)} (${o.who})`, files: [o.path], actionIds: [mine.get(o.path)!] });
  }
  return out;
}

const ORDER: Record<Severity, number> = { high: 0, medium: 1, info: 2 };

/** All signals for one prompt, most severe first, de-duplicated. */
export function detectSignals(input: SignalInput): Signal[] {
  const calls = flatCalls(input.actions);
  const changes = changesOf(input.actions);
  const all = [
    ...unbackedClaim(input, calls),
    ...checkOutcomes(calls, input.live),
    ...weakenedChecks(changes, calls),
    ...constraintBroken(input, changes),
    ...collisions(input, changes),
    ...lineSignals(changes),
    ...largeDeletions(changes, calls),
    ...dependencyAndConfig(changes, calls),
  ];
  const seen = new Set<string>();
  return all
    .filter((s) => { const k = `${s.kind}|${s.title}`; if (seen.has(k)) return false; seen.add(k); return true; })
    .sort((a, b) => ORDER[a.severity] - ORDER[b.severity]);
}
