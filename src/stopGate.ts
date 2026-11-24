/**
 * Verify-before-done gate (opt-in: `traceback.verifyBeforeStop`). When the
 * agent tries to end its turn while code it changed in this turn was never
 * checked after the edit — or the last check failed — the Stop hook answers
 * "block" with a reason, and Claude Code sends the agent back to work.
 *
 * Detection is deterministic (src/verify.ts); the agent the user already
 * runs does the checking, so there is no second model or extra setup.
 */
import { ActionLike, classifyCheck, isCodeFile, verifyFiles, summarizeVerify, flatCalls } from './verify';

export interface GateNode extends ActionLike { timestamp: number }

/** Actions since the last user prompt (the current turn). */
export function currentTurn(nodes: GateNode[]): GateNode[] {
  let start = 0;
  nodes.forEach((n, i) => { if (n.toolName === '__prompt__') start = i + 1; });
  return nodes.slice(start).filter((n) => !n.toolName.startsWith('__'));
}

/** The block reason, or null to let the agent stop. */
export function stopGateReason(nodes: GateNode[], cwd?: string): string | null {
  const turn = currentTurn(nodes);
  const bad = [...verifyFiles(turn).entries()]
    .filter(([p, v]) => isCodeFile(p) && (v.status === 'unverified' || v.status === 'failed'));
  if (!bad.length) return null;

  const rel = (p: string) => (cwd && p.startsWith(cwd + '/') ? p.slice(cwd.length + 1) : p);
  const lastTest = [...flatCalls(nodes)].reverse()
    .map((c) => (c.toolName === 'Bash' && typeof c.toolInput?.command === 'string' ? c.toolInput.command : ''))
    .find((cmd) => cmd && classifyCheck(cmd) === 'test');

  const list = bad.slice(0, 8).map(([p, v]) => `${rel(p)} (${summarizeVerify(v)})`).join(', ');
  return [
    `TraceBack verify-before-done: code you changed in this turn has no passing check after its last edit: ${list}${bad.length > 8 ? `, and ${bad.length - 8} more` : ''}.`,
    lastTest ? `Run the relevant tests (this session last used \`${lastTest.split('\n')[0].slice(0, 120)}\`) and report the result.`
             : 'Run the relevant tests, type check, or build, and report the result.',
    'If they cannot be run here, say so plainly instead of saying the change works.',
  ].join(' ');
}
