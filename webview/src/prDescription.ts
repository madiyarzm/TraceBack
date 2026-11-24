import { anomaliesFor, computeChapters } from './chapters';
import { computeFileChanges } from './fileChanges';
import type { TimelineNode } from './components/TimelineCard';
import type { AnomalyRecordUI } from './useSessionFeed';
import { classifyCheck, checkFailed, checkStage, flatCalls, summarizeVerify, verifyFiles } from '../../src/verify';
import { detectSignals } from '../../src/signals';

export const MARKETPLACE_URL = 'https://marketplace.visualstudio.com/items?itemName=madiyarzhunussov.traceback-ai';

export interface PrSource {
  nodes: TimelineNode[];
  anomalyHistory?: AnomalyRecordUI[];
  turnEnds?: { timestamp: number; text: string }[];
  cwd?: string;
}

/**
 * A pull-request description written from the evidence, not the agent's
 * self-report: what was asked, what changed and how each file was checked,
 * what is worth a reviewer's look, and which checks ran. Markdown, ready to
 * paste. Deterministic.
 */
export function buildPrDescription(s: PrSource): string {
  const chapters = computeChapters(s.nodes);
  const actions = s.nodes.filter((n) => !n.toolName.startsWith('__'));
  const verification = verifyFiles(actions);
  const changes = computeFileChanges(s.nodes);
  const rel = (p: string) => (s.cwd && p.startsWith(s.cwd + '/') ? p.slice(s.cwd.length + 1) : p.replace(/^\/(?:Users|home)\/[^/]+/, '~'));
  const md: string[] = [];

  // What was asked
  const asked = chapters.filter((c) => c.id !== '' && c.text.trim());
  if (asked.length) {
    md.push('## What was asked', '');
    for (const c of asked) md.push(`- ${oneLine(c.text, 240)}`);
    md.push('');
  }

  // Changes
  if (changes.length) {
    md.push('## Changes', '', '| File | Lines | Checked after the last edit |', '|---|---|---|');
    for (const c of changes) {
      const v = verification.get(c.path);
      const lines = `${c.linesAdded ? `+${c.linesAdded}` : ''}${c.linesRemoved ? ` −${c.linesRemoved}` : ''}`.trim() || '—';
      const status = v ? summarizeVerify(v) : 'not checked since edit';
      md.push(`| \`${rel(c.path)}\`${c.kind === 'created' ? ' (new)' : ''} | ${lines} | ${status} |`);
    }
    md.push('');
  }

  // Worth a look (per prompt, so each finding is judged in its own context)
  const findings: string[] = [];
  for (const ch of chapters) {
    const chActions = ch.nodes.filter((n) => !n.toolName.startsWith('__'));
    const end = ch.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : ch.endTimestamp;
    const finalText = [...(s.turnEnds ?? [])].reverse().find((e) => e.timestamp >= ch.timestamp && e.timestamp <= end)?.text;
    for (const sig of detectSignals({ actions: chActions, prompt: ch.text, finalText, live: false, verification: verifyFiles(chActions) })) {
      if (sig.severity === 'info') continue;
      findings.push(`- ${sig.severity === 'high' ? '⚠️' : '•'} ${sig.title}${sig.detail ? ` — ${inlineCode(sig.detail)}` : ''}`);
    }
    for (const a of anomaliesFor(ch, s.anomalyHistory)) {
      findings.push(`- ⚠️ ${a.title ?? a.type.replace(/_/g, ' ')}: ${a.description ?? a.reason}`);
    }
  }
  md.push('## Worth a look', '');
  md.push(...(findings.length ? [...new Set(findings)] : ['Nothing unusual found.']), '');

  // Checks that ran
  const runs = new Map<string, { command: string; failed: boolean }>();
  for (const c of flatCalls(actions)) {
    const cmd = c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : '';
    const kind = cmd ? classifyCheck(cmd) : null;
    if (!kind || c.status === 'pending') continue;
    runs.set(kind, { command: checkStage(cmd) ?? cmd, failed: checkFailed(c, kind) }); // last run of each kind
  }
  md.push('## Checks run by the agent', '');
  if (runs.size) {
    for (const [kind, r] of runs) md.push(`- ${kind}: \`${oneLine(r.command, 100)}\` — ${r.failed ? '**failed**' : 'passed'} (last run)`);
  } else {
    md.push('No tests, type checks, lint or builds were run.');
  }
  md.push('', `<sub>Written from the agent's session by [TraceBack](${MARKETPLACE_URL}): changes, checks and findings come from what the agent actually ran, not from its summary.</sub>`);
  return md.join('\n');
}

function oneLine(s: string, max: number): string {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

function inlineCode(s: string): string {
  const t = oneLine(s, 140);
  return t.startsWith('“') ? t : `\`${t.replace(/`/g, "'")}\``;
}
