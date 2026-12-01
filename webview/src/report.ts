/**
 * The report for one request, written for the person in charge: what the
 * agent was asked, a verdict in plain words, the few things that need their
 * OK, and what changed — with every edit reachable down to the line.
 *
 * Pure and deterministic: built from the recorded actions, never from the
 * agent's own summary (that is checked, not repeated).
 */
import type { PromptChapter } from './chapters';
import type { TimelineNode } from './components/TimelineCard';
import { computeFileChanges } from './fileChanges';
import { detectSignals, Signal } from '../../src/signals';
import { ActionLike, editedPath, flatCalls, verifyFiles, Verification, classifyCheck, checkFailed, isCodeFile } from '../../src/verify';
import { describeStep } from '../../src/stepText';
import { promptConstraints } from '../../src/signals';
import type { AnomalyRecordUI, LedgerItemUI } from './useSessionFeed';

export type Verdict = 'working' | 'good' | 'check' | 'fix' | 'answered' | 'empty';

export const VERDICT_TEXT: Record<Verdict, string> = {
  working:  'Working',
  good:     'Looks good',
  check:    'Worth a check',
  fix:      'Needs fixing',
  answered: 'Answered',
  empty:    'Nothing done',
};

/** Where "Open in editor" lands: the file, and text to find in it. */
export interface Jump { file: string; find?: string }

export interface ReportItem {
  key: string;
  level: 'fix' | 'check';
  /** Short, plain: "Edited db.js — you said not to". */
  title: string;
  /** One sentence of context a non-specialist can follow. */
  detail?: string;
  /** Code to show on "See code": removed/added lines or plain lines. */
  code?: { file?: string; lines: { sign: '+' | '-' | ' '; text: string }[] };
  /** Drafted message to send the agent. */
  sendBack?: string;
  jump?: Jump;
  actionIds: string[];
}

export type TestState = 'tested' | 'partly' | 'untested' | 'failing' | 'checked' | 'na';

export const TEST_TEXT: Record<TestState, string> = {
  tested:   'Tested',
  partly:   'Partly tested',
  untested: 'Not tested',
  failing:  'Tests failing',
  checked:  'Checked, no tests',
  na:       'No tests needed',
};

export interface FileEdit { old: string; new: string; actionId: string; created: boolean }

export interface FileRow {
  path: string;
  name: string;
  dir: string;
  created: boolean;
  added: number;
  removed: number;
  test: TestState;
  /** "4 of 21 new lines never ran" — only when it adds something. */
  testNote?: string;
  edits: FileEdit[];
  isTest: boolean;
}

export type ActivityKind = 'read' | 'search' | 'edit' | 'test' | 'run' | 'ask' | 'other';

export interface ActivityStep {
  id: string;
  kind: ActivityKind;
  failed: boolean;
  text: string;
  running: boolean;
}

export type CheckState = 'pass' | 'fail' | 'warn' | 'skip';

/** One thing TraceBack verified for this request, shown even when it passed. */
export interface Check {
  id: string;
  label: string;
  state: CheckState;
  /** Short reason, mostly for warn/fail/skip. */
  note?: string;
  /** The finding that explains a failure. */
  itemKey?: string;
}

export interface Decision { kind: 'decision' | 'assumption'; text: string }

export interface TaskReport {
  verdict: Verdict;
  checks: Check[];
  decisions: Decision[];
  /** Real tokens from the transcript when known. */
  usage?: { input: number; output: number };
  /** "Changed 2 files · all tested" — facts only. */
  headline: string;
  items: ReportItem[];
  files: FileRow[];
  activity: ActivityStep[];
  /** What the agent is doing right now (live only). */
  now?: string;
}

const base = (p: string) => p.split('/').pop() ?? p;
const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

/** The first function/const a set of source lines declares: "decodeCursor". */
function nameIn(lines: string[]): string | null {
  for (const l of lines) {
    const m = /\bfunction\s+([A-Za-z_$][\w$]*)|\b(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(|^\s*(?:async\s+)?([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{|\bdef\s+([A-Za-z_]\w*)/.exec(l);
    const name = m && (m[1] ?? m[2] ?? m[3] ?? m[4]);
    if (name && !['if', 'for', 'while', 'switch', 'catch', 'return'].includes(name)) return name;
  }
  return null;
}

function jumpFrom(s: Signal): Jump | undefined {
  for (const ev of s.evidence ?? []) {
    if (ev.kind === 'diff') {
      const added = ev.lines.filter((l) => l.sign === '+').map((l) => l.text);
      const pick = added.find((t) => t.trim().length > 3) ?? ev.lines[0]?.text;
      if (ev.file) return { file: ev.file, find: pick?.trim() };
    }
    if (ev.kind === 'code' && ev.file) return { file: ev.file, find: ev.lines.find((t) => t.trim())?.trim() };
  }
  return s.files?.[0] ? { file: s.files[0] } : undefined;
}

function codeFrom(s: Signal): ReportItem['code'] {
  for (const ev of s.evidence ?? []) {
    if (ev.kind === 'diff') return { file: ev.file, lines: ev.lines.slice(0, 14) };
    if (ev.kind === 'code') return { file: ev.file, lines: ev.lines.slice(0, 14).map((text) => ({ sign: ' ' as const, text })) };
  }
  return undefined;
}

/** Signal → a sentence the person in charge can act on. Info-level signals stay out. */
function plain(s: Signal, i: number): ReportItem | null {
  if (s.severity === 'info') return null;
  const file = s.files?.[0] ? base(s.files[0]) : '';
  const quote = s.evidence?.find((e) => e.kind === 'quote');
  const cmd = s.evidence?.find((e) => e.kind === 'command');
  let title = s.title;
  let detail: string | undefined = s.why;
  switch (s.kind) {
    case 'edited_failing_test': {
      const name = /“(.+)”/.exec(s.title)?.[1];
      title = 'Made the tests pass by changing a test, not the code';
      detail = name
        ? `The test “${name}” was failing. Claude changed what it expects instead of fixing the code.`
        : 'A test was failing. Claude changed what it expects instead of fixing the code.';
      break;
    }
    case 'unbacked_claim':
      title = s.title.includes('last check failed')
        ? 'Says it works, but the last test run failed'
        : `Says it works, but didn't re-test its last change`;
      detail = quote?.kind === 'quote'
        ? `Claude said “${clip(quote.text, 80)}”, then ${file ? `${file} changed` : 'the code changed'} after the last test run.`
        : undefined;
      if (s.title.includes('last check failed')) detail = quote?.kind === 'quote' ? `Claude said “${clip(quote.text, 80)}”.` : undefined;
      break;
    case 'constraint_broken':
      title = s.severity === 'high' ? `Edited ${file}, which you said not to touch` : `Changed files you didn't ask for`;
      detail = quote?.kind === 'quote' ? `You wrote: “${clip(quote.text, 90)}”` : s.why;
      break;
    case 'untested_lines': {
      const code = s.evidence?.find((e) => e.kind === 'code');
      const fn = code?.kind === 'code' ? nameIn(code.lines) : null;
      const m = /(\d+) of (\d+)/.exec(s.title);
      title = fn ? `${fn}() in ${file} was never tested` : s.title.startsWith('None') ? `None of the new code in ${file} was tested` : `Some new code in ${file} was never tested`;
      detail = m ? `${m[1]} of ${m[2]} new lines didn't run during the tests.` : 'The tests that ran never load this file.';
      break;
    }
    case 'unfinished':
      title = `Left a to-do in ${file}`;
      detail = undefined;
      break;
    case 'left_broken':
      title = 'Tests are failing at the end';
      detail = cmd?.kind === 'command' && cmd.result ? cmd.result.replace(/^failed: /, 'Failing: ') : undefined;
      break;
    case 'weakened_checks':
      if (/^Removed \d+ assertion/.test(s.title)) title = `Deleted test checks in ${file}`;
      else if (/skips|isolates/.test(s.title)) title = `Switched off tests in ${file}`;
      else if (/type checker/.test(s.title)) title = `Silenced type errors in ${file}`;
      else if (/linter/.test(s.title)) title = `Silenced lint warnings in ${file}`;
      else if (/coverage/.test(s.title)) title = `Hid code from coverage in ${file}`;
      else if (/snapshots/.test(s.title)) title = 'Accepted new test snapshots without review';
      else if (/\|\| true/.test(s.title)) title = 'Made a check unable to fail';
      else if (/--no-verify/.test(s.title)) title = "Skipped the repo's pre-commit checks";
      break;
    case 'test_special_case':
      title = `Code in ${file} behaves differently under tests`;
      break;
    case 'dependency_change':
      title = s.title.replace(/^Added (?:a dependency|\d+ dependencies): /, 'Added packages: ').replace(/^Added packages: ([^,]+)$/, 'Added a package: $1');
      break;
    case 'collision':
      title = `Another agent edited ${file} at the same time`;
      break;
    default:
      break;
  }
  return {
    key: `${s.kind}-${i}`,
    level: s.severity === 'high' ? 'fix' : 'check',
    title, detail,
    code: codeFrom(s),
    sendBack: s.fix,
    jump: jumpFrom(s),
    actionIds: s.actionIds,
  };
}

const INCIDENT: Record<string, string> = {
  near_duplicate_loop: 'Got stuck repeating the same step',
  error_thrash: 'Ran into several errors in a row',
  context_spiral: 'Kept reading without making progress',
  scope_creep: 'Drifted beyond the task',
};

/** A recorded loop or error streak, as a finding. Waiting-for-you stalls are not incidents. */
function incident(a: AnomalyRecordUI, i: number, nodeOf: (eventId: string) => string | undefined, nodes: TimelineNode[]): ReportItem | null {
  // Stalls are "waiting on you", not trouble; old scope-creep records judged by
  // the start folder rather than the repo were mostly wrong, and the
  // "Stay in project folder" rule covers the real case.
  if (a.type === 'stall' || a.type === 'thrash_no_progress' || a.type === 'scope_creep') return null;
  // Reading a lot is how a question gets answered; "kept reading" only helps
  // live, while the agent is spinning. Afterwards it's noise.
  if (a.type === 'context_spiral') return null;
  const ids = [...new Set(a.flaggedEventIds.map(nodeOf).filter((x): x is string => !!x))];
  const flagged = nodes.filter((n) => ids.includes(n.id));
  const anyFailed = flagged.some((n) => n.status === 'error');
  // Several successful edits to one file is ordinary work, not a loop.
  if (a.type === 'near_duplicate_loop' && flagged.length && !anyFailed && flagged.every((n) => /^(?:Edit|MultiEdit|Write|FileWrite)$/.test(n.toolName))) return null;
  return {
    key: `incident-${i}`,
    // A repeat that never failed wasted time, but broke nothing.
    level: a.severity === 'medium' || (flagged.length > 0 && !anyFailed) ? 'check' : 'fix',
    title: INCIDENT[a.type] ?? a.title ?? 'Something went wrong',
    detail: [a.description ?? a.reason, a.flaggedEventIds.length > 1 ? `${a.flaggedEventIds.length} steps involved.` : ''].filter(Boolean).join(' '),
    actionIds: ids,
  };
}

function testState(v: Verification | undefined, isTest: boolean, path: string): { test: TestState; note?: string } {
  if (!isCodeFile(path)) return { test: 'na' }; // config, docs, data
  if (!v) return { test: 'untested' };
  if (v.status === 'failed') return { test: 'failing' };
  if (v.status === 'unverified') return { test: 'untested', note: 'changed after the last test run' };
  if (v.status === 'checked') return { test: 'checked' };
  if (v.lines && v.lines.covered < v.lines.total && !isTest) {
    const missed = v.lines.total - v.lines.covered;
    return v.lines.covered === 0
      ? { test: 'untested', note: 'tests ran but never reached it' }
      : { test: 'partly', note: `${missed} of ${v.lines.total} new lines never ran` };
  }
  if (v.noTestImportsIt) return { test: 'untested', note: 'no test loads this file' };
  return { test: 'tested' };
}

function activityKind(n: TimelineNode): ActivityKind {
  const t = n.toolName;
  if (t === 'Read' || t === 'LS') return 'read';
  if (t === 'Grep' || t === 'Glob' || t === 'WebSearch' || t === 'WebFetch' || t.startsWith('mcp__')) return 'search';
  if (/^(?:Edit|MultiEdit|Write|FileWrite|NotebookEdit)$/.test(t)) return 'edit';
  if (t === 'AskUserQuestion') return 'ask';
  if (t === 'Bash') return classifyCheck(String(n.toolInput?.command ?? '')) === 'test' ? 'test' : 'run';
  return 'other';
}

const isTestPath = (p: string) => /(?:^|\/)(?:__tests__|tests?)\/|\.(?:test|spec)\.[cm]?[jt]sx?$|(?:^|\/)test_[^/]+\.py$|_test\.(?:py|go)$/.test(p);

export interface ReportOptions {
  live: boolean;
  finalText?: string;
  usage?: { input: number; output: number };
  otherSessionEdits?: { path: string; who: string }[];
  /** Session anomaly records (loops, error streaks); scoped to this request here. */
  records?: AnomalyRecordUI[];
  /** Session decision log; scoped to this request here. */
  ledger?: LedgerItemUI[];
  /** More than one agent is running (collisions are possible). */
  multiAgent?: boolean;
}

// Reports are rebuilt only when their request changed: the rail asks for every
// request's verdict on every live update, and most requests are finished.
const cache = new Map<string, TaskReport>();
const CACHE_MAX = 400;

function cacheKey(chapter: PromptChapter, o: ReportOptions): string {
  const last = chapter.nodes[chapter.nodes.length - 1];
  const end = chapter.endTimestamp;
  const inWindow = (t: number) => t >= chapter.timestamp && t <= end;
  return [
    chapter.id, chapter.nodes.length, last?.id, last?.status, last?.count, last?.durationMs,
    chapter.nodes.reduce((n, x) => n + (x.intent ? 1 : 0) + ((x as { coverage?: unknown }).coverage ? 2 : 0), 0),
    o.live, o.finalText?.length ?? -1, o.usage?.output ?? -1, o.multiAgent,
    (o.records ?? []).filter((r) => inWindow(r.detectedAt)).length,
    (o.ledger ?? []).filter((l) => inWindow(l.timestamp)).length,
    (o.otherSessionEdits ?? []).length, chapter.text.length,
  ].join('|');
}

export function buildReport(chapter: PromptChapter, opts: ReportOptions): TaskReport {
  const key = cacheKey(chapter, opts);
  const hit = cache.get(key);
  if (hit) return hit;
  const report = buildReportUncached(chapter, opts);
  if (cache.size >= CACHE_MAX) cache.delete(cache.keys().next().value!);
  cache.set(key, report);
  return report;
}

function buildReportUncached(chapter: PromptChapter, opts: ReportOptions): TaskReport {
  const actions = chapter.nodes.filter((n) => !n.toolName.startsWith('__') && !n.isPlanUpdate) as (TimelineNode & ActionLike)[];
  const verification = verifyFiles(actions);
  const signals = detectSignals({ actions, prompt: chapter.text, finalText: opts.finalText, live: opts.live, verification, otherSessionEdits: opts.otherSessionEdits });
  const end = chapter.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : chapter.endTimestamp;
  const nodeOf = (() => {
    const m = new Map<string, string>();
    for (const n of chapter.nodes) for (const e of n.eventIds ?? []) m.set(e, n.id);
    return (id: string) => m.get(id);
  })();
  // One stuck stretch often trips two detectors (a loop is also an error
  // streak): keep the clearer one when they share steps.
  const PRIORITY = ['near_duplicate_loop', 'context_spiral', 'error_thrash', 'scope_creep'];
  const kept: AnomalyRecordUI[] = [];
  for (const r of (opts.records ?? [])
    .filter((r) => r.detectedAt >= chapter.timestamp && r.detectedAt < end)
    .sort((a, b) => PRIORITY.indexOf(a.type) - PRIORITY.indexOf(b.type))) {
    if (kept.some((k) => k.flaggedEventIds.some((id) => r.flaggedEventIds.includes(id)))) continue;
    kept.push(r);
  }
  const incidents = kept.map((r, i) => incident(r, i, nodeOf, chapter.nodes)).filter((x): x is ReportItem => !!x);
  const signalItems = signals.map(plain);
  const items = [...incidents, ...signalItems.filter((x): x is ReportItem => !!x)]
    .sort((a, b) => Number(a.level === 'check') - Number(b.level === 'check'));
  const decisions: Decision[] = (opts.ledger ?? [])
    .filter((l) => l.timestamp >= chapter.timestamp && l.timestamp <= end)
    .map((l) => ({ kind: l.kind, text: l.text }));

  // Files: every edit in order, so any change can be traced to its line.
  const edits = new Map<string, FileEdit[]>();
  for (const c of flatCalls(actions)) {
    const p = editedPath(c);
    if (!p) continue;
    const i = c.toolInput ?? {};
    const list = edits.get(p) ?? [];
    if (Array.isArray(i.edits)) for (const e of i.edits as { old_string?: string; new_string?: string }[]) list.push({ old: e.old_string ?? '', new: e.new_string ?? '', actionId: c.ownerId, created: false });
    else if (typeof i.content === 'string') list.push({ old: '', new: i.content, actionId: c.ownerId, created: true });
    else if (typeof i.new_string === 'string') list.push({ old: typeof i.old_string === 'string' ? i.old_string : '', new: i.new_string, actionId: c.ownerId, created: false });
    edits.set(p, list);
  }
  const files: FileRow[] = computeFileChanges(chapter.nodes).map((f) => {
    const isTest = isTestPath(f.path);
    const name = base(f.path);
    const st = testState(verification.get(f.path), isTest, f.path);
    return {
      path: f.path, name,
      dir: f.path.slice(0, f.path.length - name.length - 1).replace(/^\/(?:Users|home)\/[^/]+/, '~'),
      created: f.kind === 'created', added: f.linesAdded, removed: f.linesRemoved,
      test: st.test, testNote: st.note, edits: edits.get(f.path) ?? [], isTest,
    };
  })
    // Source before tests; within each, the biggest change first.
    .sort((a, b) => Number(a.isTest) - Number(b.isTest) || (b.added + b.removed) - (a.added + a.removed));

  const activity: ActivityStep[] = [];
  for (const n of actions) {
    const items_ = n.isBatch && n.batchItems ? n.batchItems.map((b) => ({ ...n, ...b, isBatch: false })) : [n];
    for (const it of items_) {
      const kind = activityKind(it as TimelineNode);
      const failed = kind === 'test'
        ? checkFailed(it as ActionLike, 'test')
        : it.status === 'error';
      const s = describeStep(n.toolName, it.toolInput ?? {});
      activity.push({ id: n.id, kind, failed, running: it.status === 'pending', text: `${s.verb} ${s.object}`.trim() });
    }
  }

  const code = files.filter((f) => !f.isTest && f.test !== 'na');
  let verdict: Verdict;
  if (opts.live) verdict = 'working';
  else if (!files.length && !items.length) verdict = activity.length ? 'answered' : 'empty';
  else if (items.some((i) => i.level === 'fix') || files.some((f) => f.test === 'failing')) verdict = 'fix';
  else if (items.length || code.some((f) => f.test === 'untested' || f.test === 'partly')) verdict = 'check';
  else verdict = 'good';

  const headline = headlineOf(files, activity, opts.live);
  const checks = buildChecks({ files, signals, signalItems, incidents, activity, prompt: chapter.text, finalText: opts.finalText, live: opts.live, multiAgent: !!opts.multiAgent });
  const running = [...activity].reverse().find((a) => a.running) ?? (opts.live ? activity[activity.length - 1] : undefined);
  return { verdict, headline, items, files, activity, checks, decisions, usage: opts.usage, now: opts.live && running ? presentTense(running.text, running.running) : undefined };
}

function headlineOf(files: FileRow[], activity: ActivityStep[], live: boolean): string {
  const n = files.length;
  if (!n) {
    const reads = activity.filter((a) => a.kind === 'read' || a.kind === 'search').length;
    return live ? 'No changes yet' : reads ? `No code changed · looked at ${reads} thing${reads === 1 ? '' : 's'}` : 'No code changed';
  }
  const parts = [`Changed ${n} file${n === 1 ? '' : 's'}`];
  const code = files.filter((f) => !f.isTest && f.test !== 'na');
  const tests = files.filter((f) => f.isTest).length;
  if (tests) parts[0] += ` (${tests} test${tests === 1 ? '' : 's'})`;
  if (!live) {
    const failing = files.some((f) => f.test === 'failing');
    const untested = code.filter((f) => f.test === 'untested' || f.test === 'partly').length;
    const buildOnly = code.filter((f) => f.test === 'checked').length;
    if (failing) parts.push('tests failing');
    else if (!code.length) parts.push(files.some((f) => f.isTest) ? 'tests only' : 'no code to test');
    else if (untested) parts.push(`${untested} not fully tested`);
    else if (buildOnly === code.length) parts.push('checked by a build, no tests');
    else if (buildOnly) parts.push(`${buildOnly} checked by a build only`);
    else parts.push('all tested');
  }
  return parts.join(' · ');
}

const ING: Record<string, string> = {
  Ran: 'Running', Read: 'Reading', Edited: 'Editing', Wrote: 'Writing', Searched: 'Searching', Checked: 'Checking',
  Installed: 'Installing', Built: 'Building', 'Asked you': 'Asking you', 'Found files': 'Finding files', Opened: 'Opening',
  Delegated: 'Delegating', Updated: 'Updating', Listed: 'Listing', Reviewed: 'Reviewing', Created: 'Creating',
  Deleted: 'Deleting', Fetched: 'Fetching', Tested: 'Testing', Used: 'Using', Loaded: 'Loading', Showed: 'Showing',
};

/** "Ran the tests" → "Running the tests" for the step happening right now. */
function presentTense(text: string, running: boolean): string {
  if (!running) return `Just ${text.charAt(0).toLowerCase()}${text.slice(1)}`;
  const verb = Object.keys(ING).sort((a, b) => b.length - a.length).find((v) => text.startsWith(`${v} `) || text === v);
  return verb ? ING[verb] + text.slice(verb.length) : text;
}

// ─── checks ──────────────────────────────────────────────────────────────────

/** Everything TraceBack verified, phrased as what a reviewer would ask. */
function buildChecks(x: {
  files: FileRow[]; signals: Signal[]; signalItems: (ReportItem | null)[]; incidents: ReportItem[];
  activity: ActivityStep[]; prompt: string; finalText?: string; live: boolean; multiAgent: boolean;
}): Check[] {
  const keyOf = (kinds: string[]) => {
    const i = x.signals.findIndex((s) => kinds.includes(s.kind) && s.severity !== 'info');
    return i >= 0 ? x.signalItems[i]?.key : undefined;
  };
  const has = (kinds: string[]) => x.signals.some((s) => kinds.includes(s.kind));
  const code = x.files.filter((f) => !f.isTest && f.test !== 'na');
  const tests = x.activity.filter((a) => a.kind === 'test');
  const ranTests = tests.length > 0;
  const checks: Check[] = [];

  if (!x.files.length) {
    checks.push({ id: 'no_changes', label: 'Changed no code', state: x.live ? 'skip' : 'pass', note: x.live ? 'still working' : undefined });
  } else if (x.live) {
    // Testing usually comes last: judging it mid-run would cry wolf.
    checks.push({ id: 'tests_after', label: 'Tests ran after the last change', state: 'skip', note: 'still working' });
    checks.push({ id: 'code_ran', label: 'New code actually ran in the tests', state: 'skip', note: 'still working' });
  } else {
    const untested = code.filter((f) => f.test === 'untested' || f.test === 'checked');
    const built = code.length > 0 && code.every((f) => f.test === 'checked');
    checks.push(!code.length
      ? { id: 'tests_after', label: 'Tests ran after the last change', state: 'skip', note: 'no code changed' }
      : !ranTests
        ? { id: 'tests_after', label: 'Tests ran after the last change', state: 'warn', note: built ? 'only a build or lint ran' : 'no tests were run', itemKey: keyOf(['unbacked_claim']) }
        : untested.length
          ? { id: 'tests_after', label: 'Tests ran after the last change', state: 'warn', note: `not after ${untested.map((f) => f.name).join(', ')} changed`, itemKey: keyOf(['unbacked_claim']) }
          : { id: 'tests_after', label: 'Tests ran after the last change', state: 'pass' });
    const partly = code.filter((f) => f.test === 'partly' || (f.test === 'untested' && f.testNote === 'tests ran but never reached it'));
    const measured = code.some((f) => f.test === 'partly' || f.test === 'tested' || f.testNote === 'tests ran but never reached it');
    checks.push(partly.length
      ? { id: 'code_ran', label: 'New code actually ran in the tests', state: 'warn', note: partly.map((f) => `${f.name}: ${f.testNote}`).join('; '), itemKey: keyOf(['untested_lines']) }
      : measured && ranTests
        ? { id: 'code_ran', label: 'New code actually ran in the tests', state: 'pass' }
        : { id: 'code_ran', label: 'New code actually ran in the tests', state: 'skip', note: ranTests ? 'no coverage report' : 'no tests ran' });
  }
  checks.push(!ranTests
    ? { id: 'tests_pass', label: 'Tests pass at the end', state: 'skip', note: 'no tests ran' }
    : has(['left_broken'])
      ? { id: 'tests_pass', label: 'Tests pass at the end', state: 'fail', itemKey: keyOf(['left_broken']) }
      : { id: 'tests_pass', label: 'Tests pass at the end', state: x.live ? 'skip' : 'pass', note: x.live ? 'still working' : undefined });
  checks.push(has(['edited_failing_test', 'weakened_checks'])
    ? { id: 'not_weakened', label: 'Tests weren\'t weakened', state: 'fail', itemKey: keyOf(['edited_failing_test', 'weakened_checks']) }
    : { id: 'not_weakened', label: 'Tests weren\'t weakened', state: 'pass' });
  const limits = promptConstraints(x.prompt);
  checks.push(has(['constraint_broken'])
    ? { id: 'scope', label: 'Respected your limits', state: 'fail', itemKey: keyOf(['constraint_broken']) }
    : limits.forbid.length || limits.only.length
      ? { id: 'scope', label: 'Respected your limits', state: 'pass', note: `kept off ${[...limits.forbid, ...limits.only].join(', ')}` }
      : { id: 'scope', label: 'Respected your limits', state: 'skip', note: 'you set none' });
  checks.push(!x.finalText || x.live
    ? { id: 'claims', label: 'Its summary matches what it did', state: 'skip', note: x.live ? 'still working' : 'no summary' }
    : has(['unbacked_claim'])
      ? { id: 'claims', label: 'Its summary matches what it did', state: 'fail', itemKey: keyOf(['unbacked_claim']) }
      : { id: 'claims', label: 'Its summary matches what it did', state: 'pass' });
  checks.push(x.incidents.length
    ? { id: 'loops', label: 'No loops or error streaks', state: x.incidents.some((i) => i.level === 'fix') ? 'fail' : 'warn', itemKey: x.incidents[0].key }
    : { id: 'loops', label: 'No loops or error streaks', state: 'pass', note: has(['recovered']) ? 'one failure, then fixed' : undefined });
  if (x.files.length) {
    checks.push(has(['unfinished', 'test_special_case'])
      ? { id: 'finished', label: 'Nothing left half-done', state: 'warn', itemKey: keyOf(['unfinished', 'test_special_case']) }
      : { id: 'finished', label: 'Nothing left half-done', state: 'pass' });
  }
  const dep = x.signals.find((s) => s.kind === 'dependency_change');
  checks.push(dep
    ? { id: 'packages', label: 'No new packages', state: 'warn', note: dep.title.replace(/^Added (?:a dependency|\d+ dependencies): /, ''), itemKey: keyOf(['dependency_change']) }
    : { id: 'packages', label: 'No new packages', state: 'pass' });
  checks.push(has(['large_deletion'])
    ? { id: 'deletes', label: 'Nothing deleted', state: 'warn', itemKey: keyOf(['large_deletion']) }
    : { id: 'deletes', label: 'Nothing deleted', state: 'pass' });
  if (x.multiAgent) {
    checks.push(has(['collision'])
      ? { id: 'collision', label: 'No clash with other agents', state: 'fail', itemKey: keyOf(['collision']) }
      : { id: 'collision', label: 'No clash with other agents', state: 'pass' });
  }
  return checks;
}
