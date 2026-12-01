import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { editedLineCoverage, linesOf, readCoverage } from '../src/coverage';
import { summarizeVerify, verifyFiles } from '../src/verify';

let dir: string;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tb-cov-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

const src = 'line1\nconst a = 1;\nif (a) {\n  doThing();\n}\nreturn a;\n';
const write = (rel: string, text: string) => { fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true }); fs.writeFileSync(path.join(dir, rel), text); };

describe('coverage reports', () => {
  it('maps an edited snippet to its lines', () => {
    expect(linesOf(src, 'if (a) {\n  doThing();\n}')).toEqual([3, 4, 5]);
    expect(linesOf(src, 'not there')).toEqual([]);
  });

  it('lcov: counts edited lines that executed', () => {
    write('src/a.js', src);
    write('coverage/lcov.info', 'SF:src/a.js\nDA:2,1\nDA:3,1\nDA:4,0\nDA:6,1\nend_of_record\n');
    const map = readCoverage(dir, 0)!;
    const r = editedLineCoverage(map, [{ path: path.join(dir, 'src/a.js'), texts: ['if (a) {\n  doThing();\n}'] }]);
    expect(r[path.join(dir, 'src/a.js')]).toEqual({ covered: 1, total: 2, missed: ['  doThing();'] }); // line 3 ran, line 4 did not; 5 not executable
  });

  it('istanbul coverage-final.json', () => {
    write('src/a.js', src);
    const file = path.join(dir, 'src/a.js');
    write('coverage/coverage-final.json', JSON.stringify({ [file]: { path: file,
      statementMap: { 0: { start: { line: 2 }, end: { line: 2 } }, 1: { start: { line: 4 }, end: { line: 4 } } }, s: { 0: 1, 1: 3 } } }));
    expect(editedLineCoverage(readCoverage(dir, 0)!, [{ path: file, texts: ['  doThing();'] }])[file]).toEqual({ covered: 1, total: 1 });
  });

  it('coverage.py json', () => {
    write('pkg/m.py', 'x = 1\ndef f():\n    return 2\n');
    write('coverage.json', JSON.stringify({ files: { 'pkg/m.py': { executed_lines: [1, 2], missing_lines: [3] } } }));
    const file = path.join(dir, 'pkg/m.py');
    expect(editedLineCoverage(readCoverage(dir, 0)!, [{ path: file, texts: ['def f():\n    return 2'] }])[file]).toEqual({ covered: 1, total: 2, missed: ['    return 2'] });
  });

  it('ignores a stale report written before the test run started', () => {
    write('coverage/lcov.info', 'SF:a.js\nDA:1,1\nend_of_record\n');
    expect(readCoverage(dir, Date.now() + 60_000)).toBeNull();
  });
});

describe('verification with coverage', () => {
  const edit = { id: 'e', toolName: 'Edit', status: 'success', toolInput: { file_path: '/p/a.ts', old_string: 'x', new_string: 'y' } };
  const test = (coverage: Record<string, { covered: number; total: number }>) =>
    ({ id: 't', toolName: 'Bash', status: 'success', toolInput: { command: 'npx vitest run --coverage' }, coverage });

  it('reports how many edited lines ran', () => {
    expect(summarizeVerify(verifyFiles([edit, test({ '/p/a.ts': { covered: 12, total: 14 } })]).get('/p/a.ts')!))
      .toBe('tested · 12/14 edited lines ran');
  });
  it('flags tests that never executed the edited lines', () => {
    const v = verifyFiles([edit, test({ '/p/a.ts': { covered: 0, total: 5 } })]).get('/p/a.ts')!;
    expect(summarizeVerify(v)).toBe('tests ran, edited lines never executed');
    expect(v.noTestImportsIt).toBe(true);
  });
});
