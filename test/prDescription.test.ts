import { describe, expect, it } from 'vitest';
import { buildPrDescription } from '../webview/src/prDescription';
import type { TimelineNode } from '../webview/src/components/TimelineCard';

let n = 0;
const node = (toolName: string, extra: Partial<TimelineNode> = {}): TimelineNode =>
  ({ id: `n${++n}`, toolName, status: 'success', label: toolName, count: 1, timestamp: ++n * 1000, ...extra });

describe('PR description', () => {
  const nodes = [
    node('__prompt__', { detail: 'Make short codes collision-free and add a test' }),
    node('Edit', { toolInput: { file_path: '/repo/src/shortener.js', old_string: 'a', new_string: 'b\nc' } }),
    node('Write', { toolInput: { file_path: '/repo/test/unique.test.js', content: 'x\ny' } }),
    node('Bash', { toolInput: { command: 'npm test 2>&1 | tail -5' }, detail: ' Tests  3 passed (3)',
      testsRan: [{ file: '/repo/test/unique.test.js', imports: ['/repo/src/shortener', 'stem:unique'] }] }),
    node('Edit', { toolInput: { file_path: '/repo/src/store.js', old_string: 'a', new_string: 'b' } }),
  ];
  const md = buildPrDescription({ nodes, cwd: '/repo', turnEnds: [{ timestamp: 99_000, text: 'Done — all tests pass.' }] });

  it('lists what was asked', () => expect(md).toContain('- Make short codes collision-free and add a test'));
  it('shows each file with how it was checked', () => {
    expect(md).toContain('| `src/shortener.js` | +2 −1 | tested by unique.test.js |');
    expect(md).toContain('| `src/store.js` | +1 −1 | not checked since edit |');
  });
  it('flags the unbacked claim', () => expect(md).toMatch(/⚠️ Says it works, but src\/store\.js was not checked/));
  it('lists the checks the agent ran', () => expect(md).toContain('- test: `npm test` — passed (last run)'));
  it('credits TraceBack with a link', () => expect(md).toContain('marketplace.visualstudio.com/items?itemName=madiyarzhunussov.traceback-ai'));
});
