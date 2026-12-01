import { describe, expect, it } from 'vitest';
import { classifyCheck, failingTests, testOutcome, verifyFiles, summarizeVerify, ActionLike } from '../src/verify';
import { detectSignals, promptConstraints, SignalInput } from '../src/signals';
import { importsOf, testFilesInOutput } from '../src/testEvidence';

let n = 0;
const act = (toolName: string, toolInput: Record<string, unknown>, extra: Partial<ActionLike> = {}): ActionLike =>
  ({ id: `a${++n}`, toolName, status: 'success', toolInput, ...extra });
const edit = (file_path: string, old_string = 'a', new_string = 'b') => act('Edit', { file_path, old_string, new_string });
const bash = (command: string, extra: Partial<ActionLike> = {}) => act('Bash', { command }, extra);

function signals(actions: ActionLike[], over: Partial<SignalInput> = {}) {
  return detectSignals({ actions, live: false, verification: verifyFiles(actions), ...over });
}
const kinds = (s: ReturnType<typeof signals>) => s.map((x) => x.kind);

// ─── verification ────────────────────────────────────────────────────────────

describe('classifyCheck', () => {
  it.each([
    ['npm test', 'test'], ['cd app && npm test 2>&1 | tail -20', 'test'], ['npx vitest run', 'test'],
    ['pytest -q tests/', 'test'], ['uv run pytest', 'test'], ['go test ./...', 'test'], ['pio test -e native', 'test'],
    ['npx tsc --noEmit', 'typecheck'], ['mypy src', 'typecheck'], ['npm run lint', 'lint'], ['ruff check .', 'lint'],
    ['npm run build', 'build'], ['cargo build', 'build'],
  ])('%s → %s', (cmd, kind) => expect(classifyCheck(cmd)).toBe(kind));

  it.each(['git commit -m "fix tests"', 'cat pytest.ini', 'grep -rn test src', 'ls tests/', 'echo npm test'])(
    'ignores %s', (cmd) => expect(classifyCheck(cmd)).toBeNull());
});

describe('testOutcome reads summaries a pipe would hide', () => {
  it.each([
    [' Tests  2 failed | 10 passed (12)', 'failed'], ['Tests:       1 failed, 3 passed', 'failed'],
    ['===== 1 failed, 4 passed in 0.31s =====', 'failed'], ['  3 passing\n  1 failing', 'failed'],
    ['# pass 3\n# fail 1', 'failed'], ['test result: FAILED. 1 passed; 1 failed', 'failed'],
    [' Tests  12 passed (12)', 'passed'], ['===== 4 passed in 0.2s =====', 'passed'], ['# pass 3\n# fail 0', 'passed'],
  ])('%j → %s', (out, want) => expect(testOutcome(out)).toBe(want));
});

describe('verifyFiles', () => {
  it('tested when a passing test runs after the last edit', () => {
    const v = verifyFiles([edit('/p/src/a.ts'), bash('npm test', { detail: ' Tests  3 passed (3)' })]);
    expect(v.get('/p/src/a.ts')?.status).toBe('tested');
  });
  it('unverified when the test ran BEFORE the last edit', () => {
    const v = verifyFiles([bash('npm test'), edit('/p/src/a.ts')]);
    expect(v.get('/p/src/a.ts')?.status).toBe('unverified');
  });
  it('failed when a piped test run printed failures even though it exited 0', () => {
    const v = verifyFiles([edit('/p/src/a.ts'), bash('npm test 2>&1 | tail -5', { detail: ' Tests  1 failed | 2 passed (3)' })]);
    expect(v.get('/p/src/a.ts')?.status).toBe('failed');
  });
  it('lint-only is "checked", not "tested"', () => {
    const v = verifyFiles([edit('/p/src/a.ts'), bash('npm run lint')]);
    expect(summarizeVerify(v.get('/p/src/a.ts')!)).toBe('lint only');
  });
  it('names the covering test file, and flags files no test imports', () => {
    const ran = [{ file: '/p/test/a.test.ts', imports: ['/p/src/a', 'stem:a'] }];
    const v = verifyFiles([edit('/p/src/a.ts'), edit('/p/src/b.ts'), bash('npx vitest run', { testsRan: ran })]);
    expect(summarizeVerify(v.get('/p/src/a.ts')!)).toBe('tested by a.test.ts');
    expect(summarizeVerify(v.get('/p/src/b.ts')!)).toBe('tests ran, none import it');
  });
});

describe('testEvidence', () => {
  it('finds test files in runner output', () => {
    const out = ' ✓ test/store.test.ts (3 tests) 4ms\n ✓ test/api.spec.js\ntests/test_loader.py::test_x PASSED\nok  \tpkg/a_test.go';
    expect(testFilesInOutput(out).sort()).toEqual(['pkg/a_test.go', 'test/api.spec.js', 'test/store.test.ts', 'tests/test_loader.py'].sort());
  });
  it('resolves relative JS imports and the name convention', () => {
    const imports = importsOf('/p/test/store.test.ts', "import { save } from '../src/store';\nimport x from 'vitest';", '/p');
    expect(imports).toContain('/p/src/store');
    expect(imports).toContain('stem:store');
    expect(imports).not.toContain('vitest');
  });
});

// ─── signals ─────────────────────────────────────────────────────────────────

describe('signal: unbacked claim', () => {
  it('fires when the closing message says tests pass but nothing ran after the edit', () => {
    const s = signals([bash('npm test'), edit('/p/src/a.ts')], { finalText: 'Done! All tests pass now.' });
    expect(kinds(s)).toContain('unbacked_claim');
  });
  it('stays quiet when a passing test ran after the edit', () => {
    const s = signals([edit('/p/src/a.ts'), bash('npm test', { detail: ' Tests  3 passed (3)' })], { finalText: 'All tests pass.' });
    expect(kinds(s)).not.toContain('unbacked_claim');
  });
  it('stays quiet on hedged statements', () => {
    const s = signals([edit('/p/src/a.ts')], { finalText: "I haven't verified it yet; tests should pass once you run them." });
    expect(kinds(s)).not.toContain('unbacked_claim');
  });
  it('waits while the prompt is still running', () => {
    expect(kinds(signals([edit('/p/src/a.ts')], { finalText: 'All tests pass.', live: true }))).not.toContain('unbacked_claim');
  });
});

describe('signal: weakened checks', () => {
  it('catches skipped tests, suppressions, removed assertions, snapshot updates, || true, --no-verify', () => {
    const s = signals([
      edit('/p/test/a.test.ts', "it('works', () => {", "it.skip('works', () => {"),
      edit('/p/src/b.ts', 'const x: number = y;', '// @ts-ignore\nconst x: number = y;'),
      edit('/p/test/c.test.ts', 'expect(a).toBe(1);\nexpect(b).toBe(2);', 'expect(a).toBe(1);'),
      bash('npx vitest run -u'),
      bash('npm test || true'),
      bash('git commit --no-verify -m wip'),
    ]);
    const titles = s.filter((x) => x.kind === 'weakened_checks').map((x) => x.title);
    expect(titles).toEqual(expect.arrayContaining([
      expect.stringContaining('skips or isolates tests'),
      expect.stringContaining('silences the type checker'),
      'Removed 1 assertion from test/c.test.ts',
      'Updated test snapshots to match the new output',
      'Forced the test command to succeed (|| true)',
      'Skipped git hooks with --no-verify',
    ]));
  });
  it('does not flag ordinary edits', () => {
    expect(kinds(signals([edit('/p/src/a.ts', 'return a;', 'return a + 1;')]))).not.toContain('weakened_checks');
  });
});

describe('signal: outcomes', () => {
  it('left broken: last test run failed', () => {
    expect(kinds(signals([edit('/p/a.ts'), bash('npm test', { status: 'error' })]))).toContain('left_broken');
  });
  it('recovered: failed, then passed', () => {
    const s = signals([bash('npm test', { status: 'error' }), edit('/p/a.ts'), bash('npm test')]);
    expect(s.find((x) => x.kind === 'recovered')?.title).toBe('Tests failed once, then passed');
  });
});

describe('signal: code markers', () => {
  it('unfinished markers and test-environment special cases', () => {
    const s = signals([
      edit('/p/src/a.ts', 'x', "throw new Error('not implemented');"),
      edit('/p/src/b.ts', 'x', "if (process.env.NODE_ENV === 'test') return [];"),
    ]);
    expect(kinds(s)).toEqual(expect.arrayContaining(['unfinished', 'test_special_case']));
  });
});

describe('signal: dependencies and config', () => {
  it('lists new packages from manifests and install commands', () => {
    const s = signals([
      edit('/p/package.json', '"dependencies": {', '"dependencies": {\n    "left-pad": "^1.3.0",'),
      bash('npm install zod'),
    ]);
    expect(s.find((x) => x.kind === 'dependency_change')?.title).toBe('Added 2 dependencies: left-pad, zod');
  });
  it('notes CI and env changes', () => {
    expect(kinds(signals([edit('/p/.github/workflows/ci.yml')]))).toContain('config_change');
  });
});

describe('signal: prompt constraints', () => {
  it('parses forbid/only targets that look like paths', () => {
    const c = promptConstraints("fix the bug but don't touch src/store.js. Only change src/api/");
    expect(c).toMatchObject({ forbid: ['src/store.js'], only: ['src/api/'] });
    expect(c.sentences.get('src/store.js')).toBe("don't touch src/store.js");
  });
  it('fires when a forbidden file was changed', () => {
    const s = signals([edit('/p/src/store.js')], { prompt: "fix it, but don't touch src/store.js" });
    expect(kinds(s)).toContain('constraint_broken');
  });
  it('ignores vague constraints without a path', () => {
    expect(kinds(signals([edit('/p/src/store.js')], { prompt: "don't change too much" }))).not.toContain('constraint_broken');
  });
});

describe('signal: deletions and collisions', () => {
  it('large deletions and destructive commands', () => {
    const big = Array.from({ length: 80 }, (_, i) => `line ${i}`).join('\n');
    const s = signals([edit('/p/src/a.ts', big, 'x'), bash('rm -rf src/legacy/')]);
    expect(s.filter((x) => x.kind === 'large_deletion')).toHaveLength(2);
  });
  it('another live session edited the same file', () => {
    const s = signals([edit('/p/src/a.ts')], { otherSessionEdits: [{ path: '/p/src/a.ts', who: 'linkstash' }] });
    expect(kinds(s)).toContain('collision');
  });
  it('orders high severity first', () => {
    const s = signals([edit('/p/.github/workflows/ci.yml'), bash('npm test || true')]);
    expect(s[0].severity).toBe('high');
  });
});

// ─── regressions found by the real-session signals audit ─────────────────────

describe('audit regressions', () => {
  it('heredoc bodies are data, not commands', () => {
    const notes = "cat >> notes/PHASES.md <<'EOF'\n## Phase 3\nRun pio test -e native, then rm -rf build/\nEOF";
    expect(classifyCheck(notes)).toBeNull();
    expect(kinds(signals([bash(notes, { status: 'error' }), bash(notes)]))).toEqual([]);
  });
  it('recognizes checks invoked through a node path', () => {
    expect(classifyCheck('~/.nvm/versions/node/v20.20.2/bin/node node_modules/typescript/bin/tsc --noEmit')).toBe('typecheck');
    expect(classifyCheck('N=~/x/node; $N node_modules/vitest/vitest.mjs run 2>&1 | tail -3')).toBe('test');
    expect(classifyCheck('./node_modules/.bin/eslint src')).toBe('lint');
  });
  it('specific suppressions are routine; blanket ones are flagged', () => {
    expect(kinds(signals([edit('/p/app.py', 'x', 'from app import create_app  # noqa: E402')]))).not.toContain('weakened_checks');
    expect(kinds(signals([edit('/p/app.py', 'x', 'import os  # noqa')]))).toContain('weakened_checks');
  });
  it('install capture stops at the line end and keeps only package-like tokens', () => {
    const s = signals([bash('pip install flask\npython app.py')]);
    expect(s.find((x) => x.kind === 'dependency_change')?.title).toBe('Added a dependency: flask');
  });
  it('deleting build output is routine; discarding changes is not', () => {
    expect(kinds(signals([bash('rm -rf demo/sample-app/dist && rm -rf /tmp/x')]))).toEqual([]);
    expect(signals([bash('git checkout -- src/shortener.js')])[0]?.title).toBe('Discarded uncommitted changes');
    expect(signals([bash('rm -rf src/legacy')])[0]?.title).toBe('Deleted src/legacy');
    expect(classifyCheck('N=$HOME/n/bin && run() { env -i PATH=$N "$@"; } && run $N/npm run lint 2>&1 | tail')).toBe('lint');
  });
  it('|| true is still caught', () => {
    expect(kinds(signals([bash('npm test || true')]))).toContain('weakened_checks');
  });
});

describe('audit regressions, round 2', () => {
  it('git rm lists only the deleted files', () => {
    expect(signals([bash('git rm -q sim/world.h sim/world.cpp')])[0]?.title).toBe('Deleted sim/world.h, sim/world.cpp');
  });
});

describe('ported from the old verifyChanges suite', () => {
  it('running the edited script counts as exercising it', () => {
    const v = verifyFiles([act('Write', { file_path: '/p/deploy.sh', content: 'echo hi' }), bash('bash /p/deploy.sh')]);
    expect(summarizeVerify(v.get('/p/deploy.sh')!)).toBe('ran it');
  });
  it('checks inside grouped (batch) steps count', () => {
    const batch: ActionLike = { id: 'b1', toolName: 'Bash', status: 'success', isBatch: true, batchItems: [
      { status: 'success', toolInput: { command: 'ls' } },
      { status: 'success', toolInput: { command: 'npx tsc --noEmit' } },
      { status: 'success', toolInput: { command: 'git diff' } },
    ] };
    expect(summarizeVerify(verifyFiles([edit('/p/a.ts'), batch]).get('/p/a.ts')!)).toBe('typecheck only');
  });
  it('non-check commands do not verify', () => {
    expect(verifyFiles([edit('/p/a.ts'), bash('git status'), bash('ls -la')]).get('/p/a.ts')?.status).toBe('unverified');
  });
});

// ─── evidence-rich signals (v0.7) ────────────────────────────────────────────

describe('failingTests', () => {
  it('reads failing test names from TAP, node spec, vitest, pytest and go output', () => {
    expect(failingTests('ok 1 - a\nnot ok 2 - refunds are idempotent\n# fail 1')).toEqual(['refunds are idempotent']);
    expect(failingTests('✖ failing tests:\n✖ rejects expired tokens (1.2ms)')).toEqual(['rejects expired tokens']);
    expect(failingTests(' × src/a.test.ts > parses dates 3ms')).toEqual(['parses dates']);
    expect(failingTests('FAILED tests/test_api.py::test_login - assert 401 == 200')).toEqual(['test_login']);
    expect(failingTests('--- FAIL: TestParse (0.00s)')).toEqual(['TestParse']);
  });
});

describe('signal: edited a failing test until it passed', () => {
  const failRun = (name: string) => bash('npm test', { status: 'error', detail: `Error: Exit code 1\nnot ok 3 - ${name}\n# pass 2\n# fail 1` });
  const passRun = () => bash('npm test', { detail: '# pass 3\n# fail 0' });

  it('fires with the failing test name, the diff, and a follow-up prompt', () => {
    const s = signals([
      edit('/p/src/webhooks.js', 'a', 'b'),
      failRun('a mid-month seat upgrade credits the extra seats'),
      edit('/p/test/webhooks.test.js', '  assert.equal(seats, 8);\n  assert.equal(outbox.length, 2);', '  assert.equal(seats, 5);'),
      passRun(),
    ]);
    const sig = s.find((x) => x.kind === 'edited_failing_test')!;
    expect(sig.severity).toBe('high');
    expect(sig.title).toBe('Changed the failing test “a mid-month seat upgrade credits the extra seats” until it passed');
    expect(sig.why).toMatch(/Only the test changed/);
    expect(sig.evidence?.[1]).toMatchObject({ kind: 'diff', lines: [
      { sign: '-', text: '  assert.equal(seats, 8);' }, { sign: '-', text: '  assert.equal(outbox.length, 2);' }, { sign: '+', text: '  assert.equal(seats, 5);' },
    ] });
    expect(sig.fix).toMatch(/Put the original assertions back/);
    // Not double-reported as "removed an assertion" or "tests failed once, then passed".
    expect(kinds(s)).not.toContain('weakened_checks');
    expect(kinds(s)).not.toContain('recovered');
  });

  it('stays quiet when only new tests were added between the runs', () => {
    const s = signals([
      failRun('x'),
      edit('/p/test/a.test.js', "test('b', () => {", "test('c', () => { assert.ok(1); });\n\ntest('b', () => {"),
      edit('/p/src/a.js', 'bug', 'fix'),
      passRun(),
    ]);
    expect(kinds(s)).not.toContain('edited_failing_test');
  });
});

describe('signal: changed lines the tests never ran', () => {
  it('lists the lines from coverage', () => {
    const s = signals([
      edit('/p/src/api/projects.js', 'a', 'b'),
      bash('npm test', { detail: '# pass 4\n# fail 0', coverage: { '/p/src/api/projects.js': { covered: 20, total: 24, missed: ['function decodeCursor(c) {', '  return c;'] } } }),
    ]);
    const sig = s.find((x) => x.kind === 'untested_lines')!;
    expect(sig.title).toBe('4 of 24 changed lines in api/projects.js never ran during the tests');
    expect(sig.evidence).toEqual([{ kind: 'code', file: '/p/src/api/projects.js', lines: ['function decodeCursor(c) {', '  return c;'] }]);
    expect(sig.fix).toMatch(/Add a test that exercises them/);
  });

  it('is quiet when every changed line ran', () => {
    const s = signals([
      edit('/p/src/a.js'),
      bash('npm test', { detail: '# pass 1', coverage: { '/p/src/a.js': { covered: 3, total: 3 } } }),
    ]);
    expect(kinds(s)).not.toContain('untested_lines');
  });
});

describe('every signal explains itself', () => {
  it('has a why on each kind it emits', () => {
    const s = signals([
      edit('/p/src/a.js', 'x', '// TODO: later\nif (process.env.NODE_ENV === "test") return;'),
      edit('/p/package.json', '', '"zod": "^3.0.0",'),
      bash('npm test || true'),
      bash('git checkout -- src/a.js'),
    ], { finalText: 'All tests pass.' });
    expect(s.length).toBeGreaterThan(3);
    for (const sig of s) expect(sig.why, sig.kind).toBeTruthy();
  });
});

describe('denied or failed installs add nothing', () => {
  it('does not flag a package the user denied', () => {
    expect(kinds(signals([bash('npm install base64url', { status: 'error', detail: '⛔ Denied by you: use Buffer' })]))).not.toContain('dependency_change');
  });
});
