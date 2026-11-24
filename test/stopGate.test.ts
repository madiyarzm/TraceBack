import { describe, expect, it } from 'vitest';
import { stopGateReason, GateNode } from '../src/stopGate';
import { nudgeFor } from '../src/promptHeuristics';

let n = 0;
const node = (toolName: string, toolInput: Record<string, unknown> = {}, extra: Partial<GateNode> = {}): GateNode =>
  ({ id: `g${++n}`, toolName, status: 'success', toolInput, timestamp: n, ...extra });
const prompt = () => node('__prompt__');
const edit = (file_path: string) => node('Edit', { file_path, old_string: 'a', new_string: 'b' });
const bash = (command: string, extra: Partial<GateNode> = {}) => node('Bash', { command }, extra);

describe('verify-before-done gate', () => {
  it('blocks when code changed this turn was never checked after the edit', () => {
    const r = stopGateReason([prompt(), bash('npm test'), edit('/repo/src/a.ts')], '/repo');
    expect(r).toContain('src/a.ts (not checked since edit)');
    expect(r).toContain('`npm test`');
  });
  it('blocks when the last test run failed', () => {
    expect(stopGateReason([prompt(), edit('/repo/src/a.ts'), bash('npm test', { status: 'error' })], '/repo')).toContain('tests failing');
  });
  it('lets the agent stop once a passing check ran after the last edit', () => {
    expect(stopGateReason([prompt(), edit('/repo/src/a.ts'), bash('npm test')], '/repo')).toBeNull();
  });
  it('only looks at the current turn', () => {
    expect(stopGateReason([prompt(), edit('/repo/src/a.ts'), prompt(), node('Read', { file_path: '/repo/x' })], '/repo')).toBeNull();
  });
  it('ignores docs and assets', () => {
    expect(stopGateReason([prompt(), edit('/repo/README.md'), edit('/repo/logo.svg')], '/repo')).toBeNull();
  });
});

describe('prompt nudge modes', () => {
  const long = 'Refactor the loader so it streams files, add retries with backoff, and update the docs. Then run the tests.';
  it('narration (default) asks only for one-sentence narration', () => {
    const t = nudgeFor(long, 'narration')!;
    expect(t).toMatch(/one concise sentence/);
    expect(t).not.toMatch(/todo/i);
  });
  it('plan keeps the todo ask; off adds nothing; short prompts get nothing', () => {
    expect(nudgeFor(long, 'plan')).toMatch(/todo/i);
    expect(nudgeFor(long, 'off')).toBeNull();
    expect(nudgeFor('yes go ahead', 'narration')).toBeNull();
  });
});
