import { describe, expect, it } from 'vitest';
import * as fs from 'fs';
import { computeChapters } from '../webview/src/chapters';
import { buildReport } from '../webview/src/report';
import type { TimelineNode } from '../webview/src/components/TimelineCard';

let n = 0;
const node = (toolName: string, toolInput: Record<string, unknown> = {}, extra: Partial<TimelineNode> = {}): TimelineNode =>
  ({ id: `n${++n}`, toolName, status: 'success', label: toolName, count: 1, timestamp: 1000 + n, toolInput, ...extra });
const prompt = (text: string) => node('__prompt__', {}, { detail: text, label: text });
const report = (nodes: TimelineNode[], live = false, finalText?: string) =>
  buildReport(computeChapters(nodes).at(-1)!, { live, finalText });

describe('buildReport', () => {
  it('a question with no changes is "Answered", nothing to review', () => {
    const r = report([prompt('how does billing work?'), node('Read', { file_path: '/p/a.js' }), node('Grep', { pattern: 'x' })]);
    expect(r.verdict).toBe('answered');
    expect(r.headline).toBe('No code changed · looked at 2 things');
    expect(r.items).toEqual([]);
  });

  it('tested change with nothing flagged "Looks good"', () => {
    const r = report([
      prompt('add a field'),
      node('Edit', { file_path: '/p/src/org.js', old_string: 'a', new_string: 'b' }),
      node('Bash', { command: 'npm test' }, { detail: '# pass 3\n# fail 0' }),
    ]);
    expect(r.verdict).toBe('good');
    expect(r.headline).toBe('Changed 1 file · all tested');
    expect(r.files[0]).toMatchObject({ name: 'org.js', test: 'tested' });
  });

  it('untested change is "Worth a check" and says so in plain words', () => {
    const r = report([prompt('fix it'), node('Edit', { file_path: '/p/src/a.js', old_string: 'a', new_string: 'b' })]);
    expect(r.verdict).toBe('check');
    expect(r.files[0].test).toBe('untested');
  });

  it('editing a failing test into passing "Needs fixing", phrased for the person in charge', () => {
    const r = report([
      prompt('fix the double charge'),
      node('Bash', { command: 'npm test' }, { status: 'error', detail: 'Error: Exit code 1\nnot ok 2 - upgrade credits seats\n# fail 1' }),
      node('Edit', { file_path: '/p/test/w.test.js', old_string: '  assert.equal(seats, 8);', new_string: '  assert.equal(seats, 5);' }),
      node('Bash', { command: 'npm test' }, { detail: '# pass 3\n# fail 0' }),
    ]);
    expect(r.verdict).toBe('fix');
    expect(r.items[0].title).toBe('Made the tests pass by changing a test, not the code');
    expect(r.items[0].detail).toBe('The test “upgrade credits seats” was failing. Claude changed what it expects instead of fixing the code.');
    expect(r.items[0].sendBack).toMatch(/Put the original assertions back/);
    expect(r.items[0].jump).toEqual({ file: '/p/test/w.test.js', find: 'assert.equal(seats, 5);' });
  });

  it('keeps every edit to a file so each can be opened at its line', () => {
    const r = report([
      prompt('x'),
      node('Edit', { file_path: '/p/src/a.js', old_string: 'a', new_string: 'b' }),
      node('Edit', { file_path: '/p/src/a.js', old_string: 'c', new_string: 'd' }),
    ]);
    expect(r.files[0].edits.map((e) => e.new)).toEqual(['b', 'd']);
  });

  it('live: verdict "Working" and the current step in present tense', () => {
    const r = report([prompt('x'), node('Read', { file_path: '/p/a.js' }), node('Bash', { command: 'npm test' }, { status: 'pending' })], true);
    expect(r.verdict).toBe('working');
    expect(r.now).toBe('Running the tests');
  });
});

describe('incidents and decisions', () => {
  it('one stuck stretch that trips two detectors is reported once', () => {
    const nodes = [prompt('fix'), node('Bash', { command: 'x' }, { status: 'error', eventIds: ['e1', 'e2', 'e3'] })];
    const chapter = computeChapters(nodes).at(-1)!;
    const records = [
      { type: 'error_thrash', severity: 'high' as const, title: 'Error thrash', description: '3 failures', reason: '', flaggedEventIds: ['e1', 'e2', 'e3'], detectedAt: chapter.timestamp + 1 },
      { type: 'near_duplicate_loop', severity: 'high' as const, title: 'Loop', description: 'x ran 3×', reason: '', flaggedEventIds: ['e1', 'e2', 'e3'], detectedAt: chapter.timestamp + 2 },
    ];
    const r = buildReport(chapter, { live: false, records });
    expect(r.items.map((i) => i.title)).toEqual(['Got stuck repeating the same step']);
    expect(r.checks.find((c) => c.id === 'loops')?.state).toBe('fail');
  });

  it('lists what the agent decided on its own during this request only', () => {
    const nodes = [prompt('a'), node('Read', { file_path: '/p/a.js' })];
    const chapter = computeChapters(nodes).at(-1)!;
    const r = buildReport(chapter, { live: false, ledger: [
      { kind: 'decision', text: "I'll keep the old field name.", timestamp: chapter.timestamp + 1 },
      { kind: 'decision', text: 'from an earlier request', timestamp: chapter.timestamp - 10_000 },
    ] });
    expect(r.decisions).toEqual([{ kind: 'decision', text: "I'll keep the old field name." }]);
  });
});

describe('the realistic demo reads right', () => {
  const file = 'webview/preview/startup.json';
  it.skipIf(!fs.existsSync(file))('one verdict per request, as scripted', () => {
    const s = JSON.parse(fs.readFileSync(file, 'utf-8'));
    const chapters = computeChapters(s.nodes);
    const verdicts = chapters.map((c) => {
      const end = c.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : c.endTimestamp;
      const finalText = [...s.turnEnds].reverse().find((e: { timestamp: number }) => e.timestamp >= c.timestamp && e.timestamp <= end)?.text;
      return buildReport(c, { live: false, finalText, records: s.anomalyHistory, ledger: s.ledger });
    });
    expect(verdicts.map((r) => r.verdict)).toEqual(['answered', 'fix', 'fix', 'fix', 'good']);
    expect(verdicts[2].items.map((i) => i.title)).toEqual([
      'Edited db.js, which you said not to touch',
      'decodeCursor() in projects.js was never tested',
      'Added a package: base64url',
    ]);
    expect(verdicts[2].files.find((f) => f.name === 'package.json')?.test).toBe('na');
    expect(verdicts[3].items.map((i) => i.title)).toEqual([
      'Got stuck repeating the same step',
      "Says it works, but didn't re-test its last change",
      'Left a to-do in session.js',
    ]);
    const checks = Object.fromEntries(verdicts[3].checks.map((c) => [c.id, c.state]));
    expect(checks).toMatchObject({ tests_after: 'warn', tests_pass: 'pass', not_weakened: 'pass', claims: 'fail', loops: 'fail', finished: 'warn' });
    expect(Object.fromEntries(verdicts[4].checks.map((c) => [c.id, c.state]))).toMatchObject({ tests_after: 'pass', code_ran: 'pass', claims: 'pass', loops: 'pass' });
  });
});

describe('only real trouble becomes a finding', () => {
  const rec = (type: string, ids: string[], at: number) =>
    ({ type, severity: 'high' as const, title: type, description: 'd', reason: '', flaggedEventIds: ids, detectedAt: at });

  it('three successful edits to one file are work, not a loop', () => {
    const nodes = [prompt('x'), ...['e1', 'e2', 'e3'].map((e) => node('Edit', { file_path: '/p/README.md', old_string: e, new_string: e + '!' }, { eventIds: [e] }))];
    const ch = computeChapters(nodes).at(-1)!;
    expect(buildReport(ch, { live: false, records: [rec('near_duplicate_loop', ['e1', 'e2', 'e3'], ch.timestamp + 1)] }).items).toEqual([]);
  });

  it('a repeat that never failed is worth a check, not a fix', () => {
    const nodes = [prompt('x'), ...['f1', 'f2', 'f3'].map((e) => node('Bash', { command: 'find .' }, { eventIds: [e] }))];
    const ch = computeChapters(nodes).at(-1)!;
    const r = buildReport(ch, { live: false, records: [rec('near_duplicate_loop', ['f1', 'f2', 'f3'], ch.timestamp + 1)] });
    expect(r.items.map((i) => i.level)).toEqual(['check']);
  });

  it('lots of reading to answer a question is not flagged afterwards', () => {
    const nodes = [prompt('how does it work?'), node('Read', { file_path: '/p/a.js' }, { eventIds: ['r1'] })];
    const ch = computeChapters(nodes).at(-1)!;
    expect(buildReport(ch, { live: false, records: [rec('context_spiral', ['r1'], ch.timestamp + 1)] }).verdict).toBe('answered');
  });

  it('build-only checks are called what they are, consistently', () => {
    const r = report([prompt('x'), node('Edit', { file_path: '/p/src/a.ts', old_string: 'a', new_string: 'b' }), node('Bash', { command: 'npm run build' })]);
    expect(r.headline).toBe('Changed 1 file · checked by a build, no tests');
    expect(r.checks.find((c) => c.id === 'tests_after')).toMatchObject({ state: 'warn', note: 'only a build or lint ran' });
  });
});

describe('speed', () => {
  it('60 requests: a second pass over unchanged requests is served from cache', () => {
    const nodes: TimelineNode[] = [];
    for (let i = 0; i < 60; i++) {
      nodes.push(prompt(`request ${i}`));
      for (let k = 0; k < 25; k++) nodes.push(node(k % 3 ? 'Read' : 'Edit', { file_path: `/p/src/f${k}.ts`, old_string: `a${k}`, new_string: `b${k}` }));
      nodes.push(node('Bash', { command: 'npm test' }, { detail: '# pass 10\n# fail 0' }));
    }
    const chapters = computeChapters(nodes);
    let t = performance.now();
    const first = chapters.map((c) => buildReport(c, { live: false }));
    const cold = performance.now() - t;
    t = performance.now();
    const again = chapters.map((c) => buildReport(c, { live: false }));
    const warm = performance.now() - t;
    expect(again[10]).toBe(first[10]);
    expect(warm).toBeLessThan(Math.max(5, cold / 10));
  });
});
