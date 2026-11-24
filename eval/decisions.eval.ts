/**
 * Decisions audit: what the decision/assumption miner keeps from every local
 * Claude Code transcript that still exists, for reading and ticking.
 * Output: eval/results/decisions.md (gitignored). See eval/README.md.
 */
import { describe, it } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { decisionsFromTranscript } from '../src/tokenReader';

const PROJECTS = path.join(os.homedir(), '.claude', 'projects');
const OUT = path.join(__dirname, 'results');

describe('decisions audit', () => {
  it('mines every local transcript', () => {
    if (!fs.existsSync(PROJECTS)) return;
    const lines: string[] = [];
    let total = 0, files = 0;
    for (const dir of fs.readdirSync(PROJECTS)) {
      const full = path.join(PROJECTS, dir);
      if (!fs.statSync(full).isDirectory()) continue;
      for (const f of fs.readdirSync(full).filter((x) => x.endsWith('.jsonl'))) {
        const items = decisionsFromTranscript(fs.readFileSync(path.join(full, f), 'utf-8'));
        files++;
        if (!items.length) continue;
        total += items.length;
        lines.push(`### ${dir.replace(/^-Users-[^-]+-/, '')} · ${f.slice(0, 8)}`);
        for (const it of items) lines.push(`- [ ] \`${it.kind}\` ${it.text}`);
        lines.push('');
      }
    }
    const md = [`# Decisions audit — ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`, '',
      `${files} transcripts · ${total} items kept. Tick the real decisions/assumptions; precision = ticked ÷ total.`, '', ...lines];
    fs.mkdirSync(OUT, { recursive: true });
    fs.writeFileSync(path.join(OUT, 'decisions.md'), md.join('\n') + '\n');
    console.log(md.slice(0, 3).join('\n'));
  });
});
