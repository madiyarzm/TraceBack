/**
 * "Ask me first": rules that hold an agent's tool call until a person approves
 * or denies it. Guards say no on their own; these put the decision in front of
 * the person in charge — in TraceBack's inbox and as a VS Code notification —
 * for every agent at once.
 *
 * The hold is the PreToolUse curl itself: Claude Code waits on our HTTP
 * response (hook timeout 600 s, see hookManager.ts), so the agent pauses
 * exactly at the boundary of the risky call.
 *
 * Settings: traceback.askFirst { [key]: boolean }.
 */
import * as vscode from 'vscode';
import type { TraceEvent } from './traceStore';
import { normalizeStage, shellStages } from './verify';

export type AskFirstKey = 'install_packages' | 'git_push' | 'migrations' | 'delete_files';

interface AskFirstDef {
  key: AskFirstKey;
  label: string;
  description: string;
  /** Plain description of the call, or null when the rule doesn't apply. */
  match(event: TraceEvent): string | null;
}

const commandOf = (e: TraceEvent) => (typeof e.toolInput?.command === 'string' ? e.toolInput.command : '');
const stagesOf = (e: TraceEvent) => (e.toolName === 'Bash' ? shellStages(commandOf(e)).map(normalizeStage) : []);
const fileOf = (e: TraceEvent) => {
  const p = e.toolInput?.file_path ?? e.toolInput?.path;
  return typeof p === 'string' ? p : '';
};
const EDIT_TOOLS = /^(?:Edit|MultiEdit|Write|FileWrite|NotebookEdit)$/;
const GENERATED = /(?:^|\/)(?:dist|build|out|\.next|\.cache|coverage|node_modules|__pycache__|tmp|\.turbo)\/?$/;

export const ASK_FIRST: AskFirstDef[] = [
  {
    key: 'install_packages',
    label: 'Installing packages',
    description: 'npm, pnpm, yarn, bun, pip, uv, poetry, cargo, go get.',
    match: (e) => {
      for (const s of stagesOf(e)) {
        const m = /^(?:npm\s+(?:i|install|add)|pnpm\s+(?:i|install|add)|yarn\s+add|bun\s+add|pip3?\s+install|uv\s+(?:add|pip\s+install)|poetry\s+add|cargo\s+add|go\s+get)\s+(.+)$/.exec(s);
        if (m) {
          const pkgs = m[1].split(/\s+/).filter((a) => !a.startsWith('-'));
          if (pkgs.length) return `install ${pkgs.join(', ')}`;
        }
      }
      return null;
    },
  },
  {
    key: 'git_push',
    label: 'Pushing to git',
    description: 'Any git push.',
    match: (e) => (stagesOf(e).some((s) => /^git\s+push\b/.test(s)) ? 'push to the remote' : null),
  },
  {
    key: 'migrations',
    label: 'Database migrations',
    description: 'Editing migration or schema files, or running migrate commands.',
    match: (e) => {
      if (EDIT_TOOLS.test(e.toolName ?? '')) {
        const f = fileOf(e);
        if (/(?:^|\/)(?:migrations?|migrate)\/|(?:^|\/)schema\.(?:prisma|sql|rb)$|\.sql$/.test(f)) return `edit ${f.split('/').slice(-2).join('/')}`;
      }
      const s = stagesOf(e).find((x) => /\b(?:prisma\s+migrate|prisma\s+db\s+push|drizzle-kit\s+(?:push|migrate)|knex\s+migrate|sequelize\s+db:migrate|rails\s+db:|alembic\s+upgrade|manage\.py\s+migrate|supabase\s+db\s+push)/.test(x));
      return s ? `run ${s.slice(0, 60)}` : null;
    },
  },
  {
    key: 'delete_files',
    label: 'Deleting files',
    description: 'rm or git rm on anything other than build output.',
    match: (e) => {
      for (const s of stagesOf(e)) {
        if (!/^(?:rm|git\s+rm)\b/.test(s)) continue;
        const targets = s.split(/\s+/).slice(s.startsWith('git') ? 2 : 1).filter((t) => !t.startsWith('-'));
        if (targets.length && targets.every((t) => GENERATED.test(t))) continue;
        return `delete ${targets.map((t) => t.split('/').pop()).slice(0, 3).join(', ') || 'files'}`;
      }
      return null;
    },
  },
];

function enabledRules(): Record<string, boolean> {
  return vscode.workspace.getConfiguration('traceback').get<Record<string, boolean>>('askFirst') ?? {};
}

export function askFirstState(): { key: AskFirstKey; label: string; description: string; enabled: boolean }[] {
  const on = enabledRules();
  return ASK_FIRST.map((r) => ({ key: r.key, label: r.label, description: r.description, enabled: on[r.key] === true }));
}

export async function setAskFirst(key: AskFirstKey, enabled: boolean): Promise<void> {
  const config = vscode.workspace.getConfiguration('traceback');
  const next = { ...enabledRules(), [key]: enabled };
  const target = vscode.workspace.workspaceFolders?.length ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global;
  await config.update('askFirst', next, target);
}

/** The first enabled rule this call trips, or null. Never throws. */
export function checkAskFirst(event: TraceEvent): { rule: AskFirstDef; what: string } | null {
  try {
    const on = enabledRules();
    for (const rule of ASK_FIRST) {
      if (!on[rule.key]) continue;
      const what = rule.match(event);
      if (what) return { rule, what };
    }
  } catch {
    // a broken rule must never break the hook path
  }
  return null;
}

// ─── pending approvals ───────────────────────────────────────────────────────

export interface Approval {
  id: string;
  sessionId: string;
  /** "install zod" */
  what: string;
  rule: string;
  toolName: string;
  command?: string;
  file?: string;
  cwd?: string;
  requestedAt: number;
}

type Resolver = (decision: 'allow' | 'deny', note?: string) => void;
const pending = new Map<string, { approval: Approval; resolve: Resolver }>();
const changed = new vscode.EventEmitter<void>();
export const onDidChangeApprovals = changed.event;

export function listApprovals(): Approval[] {
  return [...pending.values()].map((p) => p.approval);
}

/** Hold a call; `resolve` is called exactly once with the person's decision. */
export function requestApproval(event: TraceEvent, what: string, rule: string, resolve: Resolver): Approval {
  const approval: Approval = {
    id: `ap-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    sessionId: event.sessionId, what, rule,
    toolName: event.toolName ?? 'tool',
    command: commandOf(event) || undefined,
    file: fileOf(event) || undefined,
    cwd: event.cwd,
    requestedAt: Date.now(),
  };
  pending.set(approval.id, { approval, resolve });
  changed.fire();
  const project = event.cwd?.split('/').filter(Boolean).pop() ?? 'An agent';
  void vscode.window.showInformationMessage(
    `${project} wants to ${what}.`, 'Approve', 'Deny',
  ).then((choice) => {
    if (choice === 'Approve') resolveApproval(approval.id, 'allow');
    else if (choice === 'Deny') resolveApproval(approval.id, 'deny');
  });
  return approval;
}

export function resolveApproval(id: string, decision: 'allow' | 'deny', note?: string): boolean {
  const p = pending.get(id);
  if (!p) return false;
  pending.delete(id);
  p.resolve(decision, note);
  changed.fire();
  return true;
}

/** Drop holds whose connection is gone (agent stopped, hook timed out). */
export function forgetApproval(id: string): void {
  if (pending.delete(id)) changed.fire();
}
