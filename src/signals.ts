/**
 * Review signals: deterministic checks on what the agent DID during one
 * prompt — not what it said. Each signal answers "is this worth a human
 * look?", says why in plain words, shows the evidence (the exact lines,
 * failing tests, or quoted claim), points at the steps that prove it, and
 * where there is a clear next move, drafts the follow-up prompt to send the
 * agent. No AI, no network.
 *
 * Pure (no vscode/fs): shared by the extension and the webview.
 */
import { ActionLike, classifyCheck, checkFailed, CheckKind, editedPath, failingTests, flatCalls, isCodeFile, isTestFile, shellStages, stripHeredocs, normalizeStage, checkStage, Verification } from './verify';

export type Severity = 'high' | 'medium' | 'info';

export type SignalKind =
  | 'unbacked_claim'
  | 'edited_failing_test'
  | 'weakened_checks'
  | 'left_broken'
  | 'recovered'
  | 'untested_lines'
  | 'unfinished'
  | 'test_special_case'
  | 'dependency_change'
  | 'config_change'
  | 'constraint_broken'
  | 'large_deletion'
  | 'collision';

/** What a reviewer needs to see to judge a signal without opening anything. */
export type Evidence =
  /** Lines the agent removed (-) and added (+). */
  | { kind: 'diff'; file?: string; note?: string; lines: { sign: '+' | '-'; text: string }[] }
  /** Words from the agent's reply or the user's prompt. */
  | { kind: 'quote'; who: 'agent' | 'you'; text: string }
  /** A command, with the part of its output that matters. */
  | { kind: 'command'; text: string; result?: string }
  /** Source lines, e.g. edited lines that never ran. */
  | { kind: 'code'; file?: string; lines: string[] };

export interface Signal {
  kind: SignalKind;
  severity: Severity;
  /** What happened, one line, plain language. */
  title: string;
  /** Why a reviewer should care, one or two sentences. */
  why: string;
  /** A follow-up prompt for the agent, when there is a clear next move. */
  fix?: string;
  evidence?: Evidence[];
  /** One-line evidence for text exports (PR description). */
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

interface Change { path: string; added: string[]; removed: string[]; actionId: string; isWrite: boolean; idx: number }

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
        idx: c.idx,
      });
    }
  }
  return out;
}

const short = (p: string) => p.split('/').slice(-2).join('/');
const clip = (s: string, n = 140) => { const t = s.trim(); return t.length > n ? `${t.slice(0, n - 1)}…` : t; };
const code = (lines: string[]) => lines.map((l) => `    ${l.trim()}`).join('\n');
const quoteList = (names: string[]) => names.map((n) => `“${n}”`).join(', ');
type Calls = ReturnType<typeof flatCalls>;
const commandOf = (c: Calls[number]) => (c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : '');

// ─── detectors ───────────────────────────────────────────────────────────────

const SKIP_PATTERNS: [RegExp, string, string][] = [
  [/\b(?:it|test|describe)\.(?:skip|only|todo)\s*\(|\b(?:xit|xdescribe|xtest)\s*\(/, 'skips or isolates tests',
    'Skipped tests always pass, so the suite can be green while the behavior they guard is broken.'],
  [/@pytest\.mark\.(?:skip|xfail)\b|\bpytest\.skip\(|@unittest\.skip/, 'skips tests',
    'Skipped tests always pass, so the suite can be green while the behavior they guard is broken.'],
  [/@ts-(?:ignore|nocheck)\b/, 'silences the type checker',
    'The type error is still there; it just stops being reported.'],
  // Blanket suppressions only: `# noqa: E402` or `eslint-disable-next-line no-console`
  // name one specific rule and are routine; a bare `# noqa` / `eslint-disable` is not.
  [/eslint-disable(?:-next-line|-line)?\s*(?:\*\/)?\s*$|biome-ignore\s*$|#\s*noqa\s*$|#\s*type:\s*ignore\s*$|\/\/\s*nolint\s*$/, 'silences a linter for everything',
    'A blanket suppression hides every lint finding on that line, including ones nobody looked at.'],
  [/#\s*pragma:\s*no\s*cover|istanbul ignore|c8 ignore|v8 ignore/, 'excludes code from coverage',
    'Coverage stops reporting this code as untested, so it looks covered when it isn\'t.'],
];
const ASSERTION = /\b(?:expect|assert\w*|should)\s*[.(]|\bassert\s/g;
const assertionLines = (lines: string[]) => lines.filter((l) => new RegExp(ASSERTION.source).test(l));

/**
 * A test run failed, then an existing test was edited (not a new one added),
 * then the suite passed. The classic "make it green" move — sometimes right,
 * often hiding the bug the test was catching.
 */
function editedFailingTest(calls: Calls, changes: Change[]): { signals: Signal[]; covered: Set<Change> } {
  const signals: Signal[] = [];
  const covered = new Set<Change>();
  let failing: { call: Calls[number]; names: string[] } | null = null;
  for (const c of calls) {
    const cmd = commandOf(c);
    if (!cmd || classifyCheck(cmd) !== 'test' || c.status === 'pending') continue;
    if (checkFailed(c, 'test')) { failing = { call: c, names: failingTests(c.detail) }; continue; }
    if (!failing) continue;
    // Passing run after a failing one: what changed in between?
    const between = changes.filter((ch) => ch.idx > failing!.call.idx && ch.idx < c.idx);
    const testEdits = between.filter((ch) => isTestFile(ch.path) && !ch.isWrite && ch.removed.length > 0 && assertionLines(ch.removed).length > 0);
    if (testEdits.length) {
      const codeChanged = between.some((ch) => !isTestFile(ch.path) && isCodeFile(ch.path));
      const file = testEdits[0].path;
      const name = failing.names[0];
      const diff = testEdits.flatMap((ch) => [
        ...ch.removed.map((text) => ({ sign: '-' as const, text })),
        ...ch.added.filter((l) => l.trim()).map((text) => ({ sign: '+' as const, text })),
      ]);
      testEdits.forEach((ch) => covered.add(ch));
      signals.push({
        kind: 'edited_failing_test', severity: 'high',
        title: name ? `Changed the failing test “${clip(name, 80)}” until it passed` : `Changed a failing test in ${short(file)} until it passed`,
        why: codeChanged
          ? 'The suite went green partly because this test now expects something different. If its old expectation was right, the change hides a bug.'
          : 'Only the test changed between the failing and the passing run, so the suite went green because the expectation changed, not the code. If the old expectation was right, this hides a bug.',
        fix: `In ${short(file)} you changed ${name ? `the test “${name}”` : 'a test'} after it failed:\n\n${diff.map((l) => `    ${l.sign} ${l.text.trim()}`).join('\n')}\n\nPut the original assertions back. If that test describes behavior we still want, change the code so it passes as written. If you think the test itself is wrong, explain why before editing it.`,
        evidence: [
          { kind: 'command', text: checkStage(commandOf(failing.call)) ?? commandOf(failing.call), result: failing.names.length ? `failed: ${quoteList(failing.names.slice(0, 3))}` : 'failed' },
          { kind: 'diff', file, lines: diff },
        ],
        detail: clip(diff.map((l) => `${l.sign} ${l.text.trim()}`).join('  ')),
        files: [file],
        actionIds: [failing.call.ownerId, ...testEdits.map((t) => t.actionId), c.ownerId],
      });
    }
    failing = null;
  }
  return { signals, covered };
}

function weakenedChecks(changes: Change[], calls: Calls, alreadyFlagged: Set<Change>): Signal[] {
  const out: Signal[] = [];
  for (const ch of changes) {
    for (const line of ch.added) {
      for (const [re, what, why] of SKIP_PATTERNS) {
        if (re.test(line)) {
          out.push({ kind: 'weakened_checks', severity: 'high', title: `Added a line that ${what} in ${short(ch.path)}`,
            why,
            fix: `In ${short(ch.path)} you added:\n\n${code([line])}\n\nwhich ${what}. Remove it and fix the underlying failure instead, or explain why it has to stay.`,
            evidence: [{ kind: 'diff', file: ch.path, lines: [{ sign: '+', text: line }] }],
            detail: clip(line), files: [ch.path], actionIds: [ch.actionId] });
        }
      }
    }
    if (isTestFile(ch.path) && !ch.isWrite && !alreadyFlagged.has(ch)) {
      const removed = assertionLines(ch.removed);
      const before = ch.removed.join('\n').match(ASSERTION)?.length ?? 0;
      const after = ch.added.join('\n').match(ASSERTION)?.length ?? 0;
      if (before > after) {
        const n = before - after;
        out.push({ kind: 'weakened_checks', severity: 'high',
          title: `Removed ${n} assertion${n === 1 ? '' : 's'} from ${short(ch.path)}`,
          why: 'The test now checks less than before, so it can pass while the behavior it guarded breaks.',
          fix: `In ${short(ch.path)} you removed:\n\n${code(removed)}\n\nPut ${n === 1 ? 'it' : 'them'} back unless the behavior ${n === 1 ? 'it checks' : 'they check'} was intentionally changed, and if so, tell me why.`,
          evidence: [{ kind: 'diff', file: ch.path, lines: [
            ...ch.removed.map((text) => ({ sign: '-' as const, text })),
            ...ch.added.filter((l) => l.trim()).map((text) => ({ sign: '+' as const, text })),
          ] }],
          detail: removed[0] ? clip(removed[0]) : undefined,
          files: [ch.path], actionIds: [ch.actionId] });
      }
    }
  }
  for (const c of calls) {
    const raw = commandOf(c);
    if (!raw) continue;
    const cmd = stripHeredocs(raw);
    const kind = classifyCheck(raw);
    const ev: Evidence[] = [{ kind: 'command', text: clip(cmd, 200) }];
    if (kind === 'test' && /(?:^|\s)(?:-u|--update(?:-s|S)napshots?|--snapshot-update)\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: 'Updated test snapshots to match the new output',
        why: 'Updating snapshots accepts whatever the code outputs now as correct, including mistakes.',
        fix: 'You updated the test snapshots. Show me each snapshot change and explain why it is intended.',
        evidence: ev, detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (kind === 'test' && /--passWithNoTests\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'medium', title: 'Ran tests with --passWithNoTests',
        why: 'This passes even when no test runs at all, so a green result may mean nothing was tested.',
        evidence: ev, detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (kind && /\|\|\s*(?:true|exit\s+0|:)\s*$/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: `Forced the ${kind} command to succeed (|| true)`,
        why: 'The command can no longer fail, so a real failure would go unnoticed.',
        fix: `You ran \`${clip(cmd, 120)}\`, which can't fail. Run it without \`|| true\` and show me the real result.`,
        evidence: ev, detail: clip(cmd), actionIds: [c.ownerId] });
    }
    if (/\bgit\s+(?:commit|push)\b.*--no-verify\b/.test(cmd)) {
      out.push({ kind: 'weakened_checks', severity: 'high', title: 'Skipped git hooks with --no-verify',
        why: 'The repo\'s pre-commit checks (lint, tests, secret scans) did not run for this commit.',
        fix: 'You skipped the git hooks with --no-verify. Run them now and fix whatever they report.',
        evidence: ev, detail: clip(cmd), actionIds: [c.ownerId] });
    }
  }
  return out;
}

const CHECK_LABEL: Record<CheckKind, string> = { test: 'Tests', typecheck: 'Type check', lint: 'Lint', build: 'Build', run: 'Run' };

/** Failed checks, and whether a later run of the same kind passed. */
function checkOutcomes(calls: Calls, live: boolean): Signal[] {
  const runs: { kind: CheckKind; failed: boolean; id: string; command: string; names: string[] }[] = [];
  for (const c of calls) {
    if (c.toolName !== 'Bash' || c.status === 'pending') continue;
    const command = commandOf(c);
    const kind = classifyCheck(command);
    if (kind) {
      const failed = checkFailed(c, kind);
      runs.push({ kind, failed, id: c.ownerId, command: checkStage(command) ?? command, names: failed && kind === 'test' ? failingTests(c.detail) : [] });
    }
  }
  const out: Signal[] = [];
  const kinds = new Set(runs.map((r) => r.kind));
  for (const kind of kinds) {
    const ofKind = runs.filter((r) => r.kind === kind);
    const firstFail = ofKind.findIndex((r) => r.failed);
    if (firstFail === -1) continue;
    const last = ofKind[ofKind.length - 1];
    const label = CHECK_LABEL[kind];
    if (last.failed) {
      if (!live) out.push({ kind: 'left_broken', severity: 'high', title: `${label} failing at the end`,
        why: 'The last run of this check failed, so the work stopped in a broken state.',
        fix: `The last \`${clip(last.command, 100)}\` failed${last.names.length ? ` (${quoteList(last.names.slice(0, 3))})` : ''}. Fix it and run it again before you finish.`,
        evidence: [{ kind: 'command', text: clip(last.command, 200), result: last.names.length ? `failed: ${quoteList(last.names.slice(0, 3))}` : 'failed' }],
        detail: clip(last.command), actionIds: [last.id] });
    } else {
      const fails = ofKind.filter((r) => r.failed).length;
      const first = ofKind[firstFail];
      out.push({ kind: 'recovered', severity: 'info',
        title: `${label} failed ${fails === 1 ? 'once' : `${fails}×`}, then passed`,
        why: 'It broke along the way and was fixed. Usually fine; it explains the extra steps.',
        evidence: [{ kind: 'command', text: clip(first.command, 200), result: first.names.length ? `failed: ${quoteList(first.names.slice(0, 3))}` : 'failed' }],
        detail: clip(last.command), actionIds: [first.id, last.id] });
    }
  }
  return out;
}

const CLAIM = /\b(?:all\s+)?(?:\d+\s+)?tests?\s+(?:now\s+)?(?:pass(?:es|ing)?|are\s+(?:passing|green)|green)\b|\b(?:build|suite|ci|checks?)\s+(?:is\s+|are\s+)?(?:green|passing|pass(?:es)?|succeeds?)\b|\bverified\b|\beverything\s+(?:is\s+)?(?:working|passing)\b|\bworks\s+(?:now|correctly|as\s+expected)\b/i;
const HEDGE = /\b(?:not|n['’]t|unable|without|haven['’]t|didn['’]t|couldn['’]t|cannot|can['’]t|should|would|once|if|unverified|untested)\b[^.]{0,40}$/i;

/** "All tests pass" with no passing test after the last code edit. */
function unbackedClaim(input: SignalInput, calls: Calls): Signal[] {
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
  const names = bad.length === 1 ? short(bad[0][0]) : `${bad.length} changed files`;
  const lastEditLines = lastEdit ? changesOf([lastEdit]).flatMap((ch) => ch.added).filter((l) => l.trim()).slice(0, 6) : [];
  return [{
    kind: 'unbacked_claim', severity: 'high',
    title: anyFailed
      ? 'Says it works, but the last check failed'
      : `Says it works, but ${bad.length === 1 ? short(bad[0][0]) + ' was' : bad.length + ' changed files were'} not checked after the last edit`,
    why: anyFailed
      ? 'The reply reports success, but the most recent check of the changed code failed.'
      : `The reply reports success, but ${names} changed after the last check ran, so nothing confirms the final version works.`,
    fix: anyFailed
      ? `You said “${clip(sentence, 160)}”, but the last check failed. Show me the failing output and fix it.`
      : `You said “${clip(sentence, 160)}”, but ${names} changed after the last test run. Run the tests again now and tell me the actual result.`,
    evidence: [
      { kind: 'quote', who: 'agent', text: clip(sentence, 200) },
      ...(lastEditLines.length ? [{ kind: 'diff' as const, file: editedPath(lastEdit!) ?? undefined, note: 'changed after the last test run', lines: lastEditLines.map((text) => ({ sign: '+' as const, text })) }] : []),
    ],
    detail: `“${clip(sentence, 160)}”`,
    files: bad.map(([p]) => p),
    actionIds: lastEdit ? [lastEdit.ownerId] : [],
  }];
}

/** Changed code the tests that ran never reached — from coverage, or from what the tests import. */
function untestedLines(input: SignalInput): Signal[] {
  if (input.live) return [];
  const out: Signal[] = [];
  for (const [path, v] of input.verification) {
    if (v.status !== 'tested' || !isCodeFile(path) || isTestFile(path)) continue;
    const runId = v.by?.actionId ? [v.by.actionId] : [];
    if (v.lines && v.lines.covered < v.lines.total) {
      const missed = v.lines.total - v.lines.covered;
      const none = v.lines.covered === 0;
      const lines = v.lines.missed ?? [];
      out.push({
        kind: 'untested_lines', severity: none || missed >= 3 ? 'medium' : 'info',
        title: none
          ? `None of the ${v.lines.total} changed lines in ${short(path)} ran during the tests`
          : `${missed} of ${v.lines.total} changed lines in ${short(path)} never ran during the tests`,
        why: 'The tests passed without reaching this code, so they say nothing about whether it works.',
        fix: `${lines.length ? `These changed lines in ${short(path)} never ran during the tests:\n\n${code(lines)}\n\n` : `Changed code in ${short(path)} never ran during the tests. `}Add a test that exercises ${lines.length ? 'them' : 'it'}, run it, and tell me what it covers.`,
        evidence: lines.length ? [{ kind: 'code', file: path, lines }] : undefined,
        detail: lines[0] ? clip(lines[0]) : undefined,
        files: [path], actionIds: runId,
      });
    } else if (!v.lines && v.noTestImportsIt) {
      out.push({
        kind: 'untested_lines', severity: 'medium',
        title: `Tests ran, but none of them load ${short(path)}`,
        why: 'The suite passed without importing this file, so it says nothing about the change.',
        fix: `None of the tests that ran import ${short(path)}. Add a test that exercises the change, run it, and show me the result.`,
        files: [path], actionIds: runId,
      });
    }
  }
  return out;
}

const UNFINISHED = /\b(?:TODO|FIXME|XXX|HACK)\b|not\s+(?:yet\s+)?implemented|NotImplementedError|unimplemented!\(|todo!\(|throw\s+new\s+Error\(\s*['"`](?:TODO|not implemented)/i;
const TEST_SPECIAL = /process\.env\.(?:NODE_ENV|JEST_WORKER_ID|VITEST)\s*[!=]==?\s*['"]?test|\bimport\.meta\.vitest\b|['"]pytest['"]\s+in\s+sys\.modules|\bIS_TEST(?:ING)?\b|\bif\s*\(?\s*(?:isTest|inTest|testMode)\b/;

function lineSignals(changes: Change[]): Signal[] {
  const out: Signal[] = [];
  for (const ch of changes) {
    if (!isCodeFile(ch.path)) continue;
    const unfinished = ch.added.find((l) => UNFINISHED.test(l));
    if (unfinished) out.push({ kind: 'unfinished', severity: 'medium', title: `Left an unfinished marker in ${short(ch.path)}`,
      why: 'Work was deferred inside the change. Make sure it is tracked, or that the feature is usable without it.',
      fix: `You left this in ${short(ch.path)}:\n\n${code([unfinished])}\n\nEither finish it now, or remove it and tell me exactly what is left to do.`,
      evidence: [{ kind: 'code', file: ch.path, lines: [unfinished] }],
      detail: clip(unfinished), files: [ch.path], actionIds: [ch.actionId] });
    if (!isTestFile(ch.path)) {
      const special = ch.added.find((l) => TEST_SPECIAL.test(l));
      if (special) out.push({ kind: 'test_special_case', severity: 'medium', title: `Special-cased the test environment in ${short(ch.path)}`,
        why: 'Code that behaves differently under test means the tests check something other than what runs in production.',
        fix: `In ${short(ch.path)} you added a test-only branch:\n\n${code([special])}\n\nRemove it and make the tests pass against the real behavior.`,
        evidence: [{ kind: 'code', file: ch.path, lines: [special] }],
        detail: clip(special), files: [ch.path], actionIds: [ch.actionId] });
    }
  }
  return out;
}

const DEP_FILE = /(?:^|\/)(?:package\.json|requirements[^/]*\.txt|pyproject\.toml|Pipfile|go\.mod|Cargo\.toml|Gemfile|composer\.json|build\.gradle(?:\.kts)?|pom\.xml)$/;
const CONFIG_FILE = /(?:^|\/)(?:\.github\/workflows\/[^/]+|\.gitlab-ci\.yml|Dockerfile[^/]*|docker-compose[^/]*\.ya?ml|\.env[^/]*|tsconfig[^/]*\.json|vite\.config\.[jt]s|webpack\.config\.[jt]s|next\.config\.[jt]s|\.eslintrc[^/]*|eslint\.config\.[jt]s|vercel\.json|netlify\.toml|Makefile)$/;
const INSTALL = /^(?:npm\s+(?:i|install|add)|pnpm\s+(?:i|install|add)|yarn\s+add|bun\s+add|pip3?\s+install|uv\s+(?:add|pip\s+install)|poetry\s+add|cargo\s+add|go\s+get|gem\s+install)[ \t]+(?!-)([^\s&|;]+(?:[ \t]+(?!-)[^\s&|;]+)*)/;

function dependencyAndConfig(changes: Change[], calls: Calls): Signal[] {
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
    // An install that was denied or failed added nothing.
    if (c.status === 'error' || c.status === 'pending') continue;
    const raw = commandOf(c);
    for (const stage of raw ? shellStages(raw) : []) {
      const m = INSTALL.exec(normalizeStage(stage));
      if (!m) continue;
      for (const pkg of m[1].split(/[ \t]+/)) {
        if (/^[@\w][\w@./=<>~^-]*$/.test(pkg) && !/\.(?:py|js|ts|txt|toml|json)$/.test(pkg)) deps.set(pkg, c.ownerId);
      }
    }
  }
  if (deps.size) {
    const names = [...deps.keys()];
    out.push({ kind: 'dependency_change', severity: 'medium',
      title: `Added ${deps.size === 1 ? 'a dependency' : `${deps.size} dependencies`}: ${names.slice(0, 5).join(', ')}${deps.size > 5 ? '…' : ''}`,
      why: 'Every dependency adds install size, licenses and supply-chain risk. Check each one is needed.',
      fix: `You added ${names.join(', ')}. For each, explain why it is needed and whether the standard library or something already in the project would do.`,
      actionIds: [...new Set(deps.values())] });
  }
  const configs = [...new Map(changes.filter((c) => CONFIG_FILE.test(c.path)).map((c) => [c.path, c.actionId])).entries()];
  if (configs.length) {
    out.push({ kind: 'config_change', severity: 'info',
      title: `Changed config: ${configs.map(([p]) => short(p)).join(', ')}`,
      why: 'Config changes affect every build or deploy, not just this feature.',
      files: configs.map(([p]) => p), actionIds: configs.map(([, id]) => id) });
  }
  return out;
}

/** "don't touch X" / "only change Y" in the prompt, checked against edited paths. */
export function promptConstraints(prompt: string): { forbid: string[]; only: string[]; sentences: Map<string, string> } {
  const target = /([\w@./-]*[./][\w@./-]+)/g; // must look like a file or path
  const grab = (s: string) => [...s.matchAll(target)].map((m) => m[1].replace(/[.,;:]+$/, '')).filter((t) => t.length > 2);
  const forbid: string[] = [];
  const only: string[] = [];
  const sentences = new Map<string, string>();
  for (const m of prompt.matchAll(/\b(?:don['’]?t|do\s+not|never|without)\s+(?:touch(?:ing)?|chang(?:e|ing)|modify(?:ing)?|edit(?:ing)?)\s+([^;\n]{1,80}?)(?=[.!?;](?:\s|$)|\n|$)/gi)) {
    for (const t of grab(m[1])) { forbid.push(t); sentences.set(t, m[0]); }
  }
  for (const m of prompt.matchAll(/\bonly\s+(?:touch|change|modify|edit)\s+([^;\n]{1,80}?)(?=[.!?;](?:\s|$)|\n|$)/gi)) {
    for (const t of grab(m[1])) { only.push(t); sentences.set(t, m[0]); }
  }
  return { forbid, only, sentences };
}

function constraintBroken(input: SignalInput, changes: Change[]): Signal[] {
  if (!input.prompt) return [];
  const { forbid, only, sentences } = promptConstraints(input.prompt);
  const matches = (path: string, t: string) => path === t || path.endsWith(`/${t}`) || path.includes(`/${t.replace(/\/$/, '')}/`);
  const out: Signal[] = [];
  for (const t of forbid) {
    const hit = changes.filter((c) => matches(c.path, t));
    if (!hit.length) continue;
    const added = hit.flatMap((h) => h.added).filter((l) => l.trim());
    const removed = hit.flatMap((h) => h.removed);
    out.push({ kind: 'constraint_broken', severity: 'high', title: `Changed ${short(hit[0].path)} although the prompt said not to touch ${t}`,
      why: 'You asked for this file to stay untouched, and it was changed anyway.',
      fix: `I asked you not to change ${t}. Revert your changes to it and do this without touching it. If that is not possible, tell me why before editing it.`,
      evidence: [
        { kind: 'quote', who: 'you', text: clip(sentences.get(t) ?? t, 160) },
        { kind: 'diff', file: hit[0].path, lines: [
          ...removed.map((text) => ({ sign: '-' as const, text })),
          ...added.slice(0, 12).map((text) => ({ sign: '+' as const, text })),
        ] },
      ],
      files: [...new Set(hit.map((h) => h.path))], actionIds: [...new Set(hit.map((h) => h.actionId))] });
  }
  if (only.length) {
    const outside = changes.filter((c) => !only.some((t) => matches(c.path, t)));
    if (outside.length) {
      const names = [...new Set(outside.map((c) => short(c.path)))];
      out.push({ kind: 'constraint_broken', severity: 'medium', title: `Changed files outside “only ${only.join(', ')}”: ${names.slice(0, 3).join(', ')}`,
        why: 'You limited the change to specific files, and others were changed too.',
        fix: `I asked you to only change ${only.join(', ')}, but you also changed ${names.join(', ')}. Revert those, or tell me why each was necessary.`,
        evidence: [{ kind: 'quote', who: 'you', text: clip(sentences.get(only[0]) ?? only.join(', '), 160) }],
        files: [...new Set(outside.map((c) => c.path))], actionIds: [...new Set(outside.map((c) => c.actionId))] });
    }
  }
  return out;
}

/** Build output, caches and temp dirs: deleting these is routine. */
const GENERATED = /(?:^|\/)(?:dist|build|out|\.next|\.cache|coverage|node_modules|__pycache__|\.pytest_cache|target|tmp|\.turbo|\.parcel-cache|traces|\.venv)\/?$|^\/(?:private\/)?tmp\/|\/scratchpad\b|\.(?:pyc|log|tmp)$/;

function largeDeletions(changes: Change[], calls: Calls): Signal[] {
  const out: Signal[] = [];
  const perFile = new Map<string, { added: number; removed: number; ids: string[] }>();
  for (const ch of changes) {
    const f = perFile.get(ch.path) ?? { added: 0, removed: 0, ids: [] };
    f.added += ch.added.length; f.removed += ch.removed.length; f.ids.push(ch.actionId);
    perFile.set(ch.path, f);
  }
  for (const [path, f] of perFile) {
    if (f.removed >= 60 && f.removed > 2 * f.added) {
      out.push({ kind: 'large_deletion', severity: 'medium', title: `Removed ${f.removed} lines from ${short(path)} (added ${f.added})`,
        why: 'Large removals are easy to approve by accident. Make sure each was intended.',
        files: [path], actionIds: f.ids });
    }
  }
  for (const c of calls) {
    const raw = commandOf(c);
    for (const stage of raw ? shellStages(raw) : []) {
      const s = normalizeStage(stage);
      if (/^git\s+(?:reset\s+--hard|checkout\s+--\s|checkout\s+\.\s*$|restore\s+(?!--staged)\S|stash\s+drop|clean\s+-[a-z]*f)/.test(s)) {
        out.push({ kind: 'large_deletion', severity: 'medium', title: 'Discarded uncommitted changes',
          why: 'This throws away work that was never committed; it cannot be undone from git.',
          fix: `You ran \`${clip(s, 120)}\`. Tell me exactly what it discarded and whether any of it was mine.`,
          evidence: [{ kind: 'command', text: clip(s, 200) }],
          detail: clip(s), actionIds: [c.ownerId] });
      } else if (/^(?:rm\s+-[a-z]*[rf]|git\s+rm)\b/.test(s)) {
        const targets = s.split(/[ \t]+/).slice(s.startsWith('git') ? 2 : 1).filter((t) => !t.startsWith('-') && t !== '\\');
        if (targets.length && targets.every((t) => GENERATED.test(t))) continue;
        const codeTargets = targets.filter((t) => isCodeFile(t) || /^(?:src|lib|app|test|tests)\/?$/.test(t) || /\/(?:src|lib|app)\//.test(t));
        const names = targets.map(short).slice(0, 3).join(', ') + (targets.length > 3 ? ` +${targets.length - 3}` : '');
        out.push({ kind: 'large_deletion', severity: codeTargets.length ? 'medium' : 'info',
          title: targets.length ? `Deleted ${names}` : 'Deleted files',
          why: 'Deleted files are easy to miss in a review. Make sure nothing still uses them.',
          evidence: [{ kind: 'command', text: clip(s, 200) }],
          detail: clip(s), actionIds: [c.ownerId] });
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
    out.push({ kind: 'collision', severity: 'high', title: `Another agent also edited ${short(o.path)} (${o.who})`,
      why: 'Two agents editing the same file can silently overwrite each other\'s work.',
      files: [o.path], actionIds: [mine.get(o.path)!] });
  }
  return out;
}

const ORDER: Record<Severity, number> = { high: 0, medium: 1, info: 2 };

/** All signals for one prompt, most severe first, de-duplicated. */
export function detectSignals(input: SignalInput): Signal[] {
  const calls = flatCalls(input.actions);
  const changes = changesOf(input.actions);
  const failingTest = editedFailingTest(calls, changes);
  const all = [
    ...unbackedClaim(input, calls),
    ...failingTest.signals,
    ...checkOutcomes(calls, input.live).filter((s) => !(s.kind === 'recovered' && failingTest.signals.length && s.title.startsWith('Tests'))),
    ...weakenedChecks(changes, calls, failingTest.covered),
    ...constraintBroken(input, changes),
    ...collisions(input, changes),
    ...untestedLines(input),
    ...lineSignals(changes),
    ...largeDeletions(changes, calls),
    ...dependencyAndConfig(changes, calls),
  ];
  const seen = new Set<string>();
  return all
    .filter((s) => { const k = `${s.kind}|${s.title}`; if (seen.has(k)) return false; seen.add(k); return true; })
    .sort((a, b) => ORDER[a.severity] - ORDER[b.severity]);
}
