/**
 * Report audit over real archived sessions: the verdict, every "needs your
 * OK" finding and every check that didn't pass, per request — the exact words
 * the person in charge would read — so false alarms are found by reading.
 *
 * Output: eval/results/report.md (gitignored). See eval/README.md.
 */
import { describe, it } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { computeChapters } from '../webview/src/chapters';
import type { TimelineNode } from '../webview/src/components/TimelineCard';
import { buildReport, Verdict } from '../webview/src/report';

function readTranscript(file: string): { json: Record<string, any> }[] {
  return fs.readFileSync(file, 'utf-8').split('\n').flatMap((l) => {
    try { return l.trim() ? [{ json: JSON.parse(l) }] : []; } catch { return []; }
  });
}

const ARCHIVE = process.env.TB_ARCHIVE_DIR ??
  path.join(os.homedir(), 'Library/Application Support/Code/User/globalStorage/madiyarzhunussov.traceback-ai/sessions');
const PROJECTS = path.join(os.homedir(), '.claude', 'projects');
const OUT = path.join(__dirname, 'results');

function transcriptFor(id: string): string | null {
  if (!fs.existsSync(PROJECTS)) return null;
  for (const d of fs.readdirSync(PROJECTS)) {
    const p = path.join(PROJECTS, d, `${id}.jsonl`);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

/** Closing assistant text of each turn, with the time it was written. */
function turnEnds(file: string): { ts: number; text: string }[] {
  const ends: { ts: number; text: string }[] = [];
  let cur: { ts: number; text: string } | null = null;
  for (const { json } of readTranscript(file)) {
    if (json.isSidechain) continue;
    const c = json.message?.content;
    const isPrompt = json.type === 'user' && !json.isMeta &&
      (typeof c === 'string' || (Array.isArray(c) && !c.some((b: any) => b?.type === 'tool_result')));
    if (isPrompt) { if (cur) ends.push(cur); cur = null; continue; }
    if (json.type === 'assistant' && Array.isArray(c)) {
      const text = c.filter((b: any) => b?.type === 'text').map((b: any) => b.text).join('\n').trim();
      if (text) cur = { ts: Date.parse(json.timestamp ?? '') || 0, text };
    }
  }
  if (cur) ends.push(cur);
  return ends;
}

describe('report audit', () => {
  it('builds the report for every real request', () => {
    if (!fs.existsSync(ARCHIVE)) return;
    const verdicts = new Map<Verdict, number>();
    const titles = new Map<string, number>();
    const checkMisses = new Map<string, number>();
    const lines: string[] = [];
    let requests = 0;
    let slowest = 0;
    for (const f of fs.readdirSync(ARCHIVE).filter((x) => x.endsWith('.json'))) {
      const s = JSON.parse(fs.readFileSync(path.join(ARCHIVE, f), 'utf-8'));
      const nodes: TimelineNode[] = s.nodes ?? [];
      const chapters = computeChapters(nodes);
      const tpath = transcriptFor(s.id);
      const ends = tpath ? turnEnds(tpath) : [];
      for (const ch of chapters) {
        if (!ch.nodes.length) continue;
        requests++;
        const end = ch.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : ch.endTimestamp;
        const finalText = [...ends].reverse().find((e) => e.ts >= ch.timestamp && e.ts <= end)?.text;
        const t0 = performance.now();
        const r = buildReport(ch, { live: false, finalText, records: s.anomalyHistory, ledger: s.ledger });
        slowest = Math.max(slowest, performance.now() - t0);
        verdicts.set(r.verdict, (verdicts.get(r.verdict) ?? 0) + 1);
        for (const it of r.items) titles.set(it.title.replace(/\S+\.(?:[jt]sx?|py|json|md|css|html)/g, '<file>'), (titles.get(it.title.replace(/\S+\.(?:[jt]sx?|py|json|md|css|html)/g, '<file>')) ?? 0) + 1);
        const misses = r.checks.filter((c) => c.state === 'fail' || c.state === 'warn');
        for (const c of misses) checkMisses.set(`${c.state} ${c.label}`, (checkMisses.get(`${c.state} ${c.label}`) ?? 0) + 1);
        lines.push(`### ${s.label ?? '?'} · ${String(s.id).slice(0, 8)} · P${ch.index} — **${r.verdict}** · ${r.headline}`);
        lines.push(`> ${ch.text.replace(/\s+/g, ' ').slice(0, 220)}`, '');
        for (const it of r.items) lines.push(`- [ ] **${it.level}** ${it.title}${it.detail ? ` — ${it.detail}` : ''}`);
        for (const c of misses) lines.push(`- [ ] check ${c.state}: ${c.label}${c.note ? ` (${c.note})` : ''}`);
        for (const d of r.decisions) lines.push(`- decided: ${d.text}`);
        lines.push('');
      }
    }
    const table = (m: Map<string, number>) => [...m].sort((a, b) => b[1] - a[1]).map(([k, v]) => `| ${k} | ${v} |`).join('\n');
    fs.mkdirSync(OUT, { recursive: true });
    fs.writeFileSync(path.join(OUT, 'report.md'), [
      `# Report audit — ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`, '',
      `${requests} requests · slowest report ${slowest.toFixed(1)} ms`, '',
      '| verdict | count |', '|---|---|', table(verdicts as Map<string, number>), '',
      '| finding | count |', '|---|---|', table(titles), '',
      '| check not passed | count |', '|---|---|', table(checkMisses), '',
      'Tick each finding a reviewer would want to see.', '', ...lines,
    ].join('\n'));
  });
});
