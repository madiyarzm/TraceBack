/**
 * Test evidence: which test files a test run executed (parsed from its
 * output), and which modules each of them imports (parsed from source).
 * Lets verification say "tested by store.test.js" instead of "a test command
 * ran", and catch "tests passed, but none of them import the changed file".
 * Deterministic; the only I/O is reading a bounded number of test files.
 */
import * as fs from 'fs';
import * as path from 'path';

const MAX_FILES = 40;
const MAX_BYTES = 200 * 1024;

const TEST_PATH = /(?:^|[\s'"(✓✗×✔✘›>:])((?:[\w@.-]+\/)*(?:[\w.-]+\.(?:test|spec)\.[cm]?[jt]sx?|test_[\w-]+\.py|[\w-]+_test\.(?:py|go)))(?=$|[\s'"):,]|::)/gm;

/** Test file paths printed by a runner (vitest/jest ✓ lines, pytest node ids, go/tap paths). */
export function testFilesInOutput(output: string): string[] {
  const o = output.replace(/\\n/g, '\n');
  const found = new Set<string>();
  for (const m of o.matchAll(TEST_PATH)) found.add(m[1]);
  return [...found];
}

const JS_IMPORT = /(?:import\s+(?:[^'"]*?\s+from\s+)?|export\s+[^'"]*?\s+from\s+|require\(\s*|import\(\s*|vi\.mock\(\s*|jest\.mock\(\s*)['"]([^'"]+)['"]/g;
const PY_IMPORT = /^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))/gm;

/** Module paths a test file imports, resolved to extensionless absolute paths where possible. */
export function importsOf(testFile: string, source: string, cwd: string): string[] {
  const out = new Set<string>();
  const dir = path.dirname(testFile);
  if (/\.py$/.test(testFile)) {
    for (const m of source.matchAll(PY_IMPORT)) {
      const mod = (m[1] ?? m[2] ?? '').replace(/^\.+/, '');
      if (!mod) continue;
      const rel = mod.replace(/\./g, '/');
      out.add(path.join(cwd, rel));
      out.add(path.join(cwd, 'src', rel));
      out.add(path.join(dir, rel));
    }
  } else {
    for (const m of source.matchAll(JS_IMPORT)) {
      const spec = m[1];
      if (!spec.startsWith('.')) continue; // packages, not project files
      out.add(path.resolve(dir, spec).replace(/\.(?:[cm]?[jt]sx?)$/, '').replace(/\/index$/, ''));
    }
  }
  // Name convention: store.test.ts / test_store.py / store_test.go cover "store".
  const stem = path.basename(testFile)
    .replace(/\.(?:test|spec)\.[cm]?[jt]sx?$/, '')
    .replace(/^test_/, '')
    .replace(/_test\.(?:py|go)$/, '')
    .replace(/\.py$/, '');
  out.add(`stem:${stem}`);
  return [...out];
}

/**
 * For a finished test run: the test files it executed (that exist on disk)
 * and what each imports. Bounded; never throws.
 */
export function collectTestsRan(output: string | undefined, cwd: string | undefined): { file: string; imports: string[] }[] {
  if (!output || !cwd) return [];
  const result: { file: string; imports: string[] }[] = [];
  for (const rel of testFilesInOutput(output).slice(0, MAX_FILES)) {
    const abs = path.isAbsolute(rel) ? rel : path.join(cwd, rel);
    try {
      const st = fs.statSync(abs);
      if (!st.isFile() || st.size > MAX_BYTES) continue;
      const source = fs.readFileSync(abs, 'utf-8');
      result.push({ file: abs, imports: importsOf(abs, source, cwd) });
    } catch {
      // printed path that doesn't resolve from cwd — skip
    }
  }
  return result;
}
