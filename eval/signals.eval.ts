/**
 * Signals audit over real archived sessions: every signal the detectors fire,
 * per prompt, with its evidence — so precision can be judged by reading, not
 * assumed. Also the verification breakdown of every changed file.
 *
 * Output: eval/results/signals.md (gitignored). See eval/README.md.
 */
import { describe, it } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { computeChapters } from '../webview/src/chapters';
import type { TimelineNode } from '../webview/src/components/TimelineCard';
import { verifyFiles, summarizeVerify } from '../src/verify';
import { detectSignals, SignalKind } from '../src/signals';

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

describe('signals audit', () => {
  it('fires every detector over archived sessions', () => {
    if (!fs.existsSync(ARCHIVE)) return;
    const counts = new Map<SignalKind, number>();
    const verifyCounts = new Map<string, number>();
    const lines: string[] = [];
    let prompts = 0, withSignals = 0;

    for (const f of fs.readdirSync(ARCHIVE).filter((x) => x.endsWith('.json'))) {
      const s = JSON.parse(fs.readFileSync(path.join(ARCHIVE, f), 'utf-8'));
      const nodes: TimelineNode[] = s.nodes ?? [];
      const chapters = computeChapters(nodes);
      const tpath = transcriptFor(s.id);
      const ends = tpath ? turnEnds(tpath) : [];

      for (const ch of chapters) {
        prompts++;
        const actions = ch.nodes.filter((n) => !n.toolName.startsWith('__'));
        const verification = verifyFiles(actions);
        for (const v of verification.values()) verifyCounts.set(summarizeVerify(v).replace(/ by .*/, ' by <file>'), (verifyCounts.get(summarizeVerify(v).replace(/ by .*/, ' by <file>')) ?? 0) + 1);
        const end = ch.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : ch.endTimestamp;
        const finalText = [...ends].reverse().find((e) => e.ts >= ch.timestamp && e.ts <= end)?.text;
        const sigs = detectSignals({ actions, prompt: ch.text, finalText, live: false, verification });
        if (!sigs.length) continue;
        withSignals++;
        lines.push(`### ${s.label} · ${s.id.slice(0, 8)} · P${ch.index}`, `> ${ch.text.replace(/\s+/g, ' ').slice(0, 160)}`, '');
        for (const g of sigs) {
          counts.set(g.kind, (counts.get(g.kind) ?? 0) + 1);
          lines.push(`- [ ] **${g.severity}** \`${g.kind}\` ${g.title}${g.detail ? ` — ${g.detail}` : ''}`);
        }
        lines.push('');
      }
    }

    const md = [
      `# Signals audit — ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`,
      '',
      `${prompts} prompts · ${withSignals} with at least one signal`,
      '',
      'Tick each signal that is a real "worth a look" for a reviewer; precision = ticked ÷ total.',
      '',
      '| signal | count |', '|---|---|',
      ...[...counts.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `| ${k} | ${v} |`),
      '',
      '| verification of changed files | count |', '|---|---|',
      ...[...verifyCounts.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `| ${k} | ${v} |`),
      '',
      ...lines,
    ];
    fs.mkdirSync(OUT, { recursive: true });
    fs.writeFileSync(path.join(OUT, 'signals.md'), md.join('\n') + '\n');
    console.log(md.slice(0, 30).join('\n'));
  });
});
