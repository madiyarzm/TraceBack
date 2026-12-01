/**
 * Coverage-based verification: when a test run leaves a coverage report
 * behind (istanbul `coverage-final.json`, `lcov.info`, coverage.py
 * `coverage.json`), find which of the lines the agent edited actually
 * executed. Deterministic; reads only files the project's own test command
 * wrote, and only if they were written by this run (mtime ≥ run start).
 */
import * as fs from 'fs';
import * as path from 'path';

/** Edited, executable lines that ran; `missed` is the text of those that didn't (first 8). */
export interface LineCoverage { covered: number; total: number; missed?: string[] }

/** Executed and executable line numbers per absolute file path. */
export type CoverageMap = Map<string, { executed: Set<number>; executable: Set<number> }>;

const CANDIDATES = [
  'coverage/coverage-final.json',
  'coverage/lcov.info',
  'lcov.info',
  'coverage.json',
  'coverage/coverage.json',
];
const MAX_REPORT_BYTES = 20 * 1024 * 1024;

/** Parse whichever supported report the run wrote, or null. */
export function readCoverage(cwd: string, sinceMs: number): CoverageMap | null {
  for (const rel of CANDIDATES) {
    const file = path.join(cwd, rel);
    try {
      const st = fs.statSync(file);
      if (!st.isFile() || st.size > MAX_REPORT_BYTES || st.mtimeMs + 1000 < sinceMs) continue;
      const text = fs.readFileSync(file, 'utf-8');
      const map = rel.endsWith('.info') ? parseLcov(text, cwd) : parseJsonCoverage(text, cwd);
      if (map && map.size) return map;
    } catch {
      // missing or unreadable — try the next format
    }
  }
  return null;
}

export function parseLcov(text: string, cwd: string): CoverageMap {
  const map: CoverageMap = new Map();
  let cur: { executed: Set<number>; executable: Set<number> } | null = null;
  for (const line of text.split('\n')) {
    if (line.startsWith('SF:')) {
      const p = line.slice(3).trim();
      cur = { executed: new Set(), executable: new Set() };
      map.set(path.isAbsolute(p) ? p : path.join(cwd, p), cur);
    } else if (cur && line.startsWith('DA:')) {
      const [ln, count] = line.slice(3).split(',').map(Number);
      if (!Number.isFinite(ln)) continue;
      cur.executable.add(ln);
      if (count > 0) cur.executed.add(ln);
    } else if (line.startsWith('end_of_record')) {
      cur = null;
    }
  }
  return map;
}

export function parseJsonCoverage(text: string, cwd: string): CoverageMap | null {
  const data = JSON.parse(text) as Record<string, any>;
  const map: CoverageMap = new Map();
  const abs = (p: string) => (path.isAbsolute(p) ? p : path.join(cwd, p));
  if (data.files && typeof data.files === 'object') {
    // coverage.py JSON
    for (const [p, f] of Object.entries<any>(data.files)) {
      const executed = new Set<number>(f.executed_lines ?? []);
      map.set(abs(p), { executed, executable: new Set<number>([...executed, ...(f.missing_lines ?? [])]) });
    }
    return map;
  }
  // istanbul coverage-final.json: { file: { statementMap, s } }
  for (const [p, f] of Object.entries<any>(data)) {
    if (!f?.statementMap || !f?.s) continue;
    const executed = new Set<number>();
    const executable = new Set<number>();
    for (const [id, loc] of Object.entries<any>(f.statementMap)) {
      for (let ln = loc.start.line; ln <= loc.end.line; ln++) {
        executable.add(ln);
        if (f.s[id] > 0) executed.add(ln);
      }
    }
    map.set(abs(f.path ?? p), { executed, executable });
  }
  return map;
}

/** 1-based line numbers of `snippet` inside `content`, or [] if not found. */
export function linesOf(content: string, snippet: string): number[] {
  if (!snippet.trim()) return [];
  const idx = content.indexOf(snippet);
  if (idx === -1) return [];
  const start = content.slice(0, idx).split('\n').length;
  return snippet.split('\n').map((_, i) => start + i);
}

/**
 * For each edited file: how many of its edited, executable lines ran.
 * `edits` are the new texts the agent wrote (Edit new_string / Write content).
 */
export function editedLineCoverage(
  map: CoverageMap,
  edits: { path: string; texts: string[] }[],
  readFile: (p: string) => string | null = safeRead,
): Record<string, LineCoverage> {
  const out: Record<string, LineCoverage> = {};
  for (const { path: p, texts } of edits) {
    const cov = map.get(p);
    if (!cov) continue;
    const content = readFile(p);
    if (content === null) continue;
    const edited = new Set<number>();
    for (const t of texts) for (const ln of linesOf(content, t)) edited.add(ln);
    const fileLines = content.split('\n');
    // Count lines a reader would call code: a lone `}` or `);` is not news.
    const isCode = (ln: number) => { const t = fileLines[ln - 1] ?? ''; return t.trim() !== '' && !/^[\s})\];,]*$/.test(t); };
    const measurable = [...edited].filter((ln) => cov.executable.has(ln) && isCode(ln)).sort((a, b) => a - b);
    if (!measurable.length) continue;
    const missed = measurable.filter((ln) => !cov.executed.has(ln))
      .map((ln) => (fileLines[ln - 1] ?? '').replace(/\s+$/, ''))
      .slice(0, 8);
    out[p] = {
      covered: measurable.filter((ln) => cov.executed.has(ln)).length,
      total: measurable.length,
      ...(missed.length ? { missed } : {}),
    };
  }
  return out;
}

function safeRead(p: string): string | null {
  try {
    const st = fs.statSync(p);
    return st.isFile() && st.size <= 1024 * 1024 ? fs.readFileSync(p, 'utf-8') : null;
  } catch {
    return null;
  }
}
