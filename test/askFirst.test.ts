import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import * as http from 'http';

let askFirstConfig: Record<string, boolean> = {};
vi.mock('vscode', () => ({
  EventEmitter: class {
    private l: Array<(v: unknown) => void> = [];
    event = (cb: (v: unknown) => void) => { this.l.push(cb); return { dispose: () => {} }; };
    fire = (v: unknown) => this.l.forEach((cb) => cb(v));
    dispose = () => { this.l = []; };
  },
  workspace: {
    getConfiguration: () => ({
      get: (key: string) => (key === 'askFirst' ? askFirstConfig : key === 'guards' ? {} : key === 'customGuards' ? [] : undefined),
      update: async () => {},
    }),
    workspaceFolders: [],
  },
  window: {
    showInformationMessage: () => new Promise(() => {}), // user never clicks the toast here
    showWarningMessage: () => {}, showErrorMessage: () => {}, setStatusBarMessage: () => {},
  },
  ConfigurationTarget: { Global: 1, Workspace: 2 },
}));

const { ASK_FIRST, listApprovals, resolveApproval } = await import('../src/askFirst');
const { startServer, stopServer } = await import('../src/server');

const rule = (key: string) => ASK_FIRST.find((r) => r.key === key)!;
const bash = (command: string) => ({ id: 'e', sessionId: 's', kind: 'pre_tool_use' as const, toolName: 'Bash', toolInput: { command }, timestamp: 0 });

describe('ask-first rules', () => {
  it.each([
    ['install_packages', 'cd web && npm install zod', 'install zod'],
    ['install_packages', 'pip install requests flask', 'install requests, flask'],
    ['git_push', 'git add -A && git push origin feat', 'push to the remote'],
    ['delete_files', 'rm -rf src/legacy', 'delete legacy'],
  ])('%s matches %s', (key, cmd, what) => expect(rule(key).match(bash(cmd))).toBe(what));

  it('ignores the harmless look-alikes', () => {
    expect(rule('install_packages').match(bash('npm install'))).toBeNull();       // restoring the lockfile
    expect(rule('delete_files').match(bash('rm -rf dist node_modules'))).toBeNull(); // build output
    expect(rule('git_push').match(bash('git status'))).toBeNull();
  });

  it('migrations: schema edits and migrate commands', () => {
    expect(rule('migrations').match({ ...bash(''), toolName: 'Edit', toolInput: { file_path: '/p/prisma/migrations/001_init/migration.sql' } })).toMatch(/^edit /);
    expect(rule('migrations').match(bash('npx prisma migrate dev'))).toMatch(/^run /);
  });
});

describe('the hook really waits for your answer', () => {
  const PORT = 47911;
  beforeAll(() => {
    askFirstConfig = { install_packages: true };
    startServer({ appendLine: () => {} } as never, PORT);
  });
  afterAll(() => stopServer());

  function preToolUse(command: string): Promise<Record<string, unknown>> {
    const body = JSON.stringify({ hook_event_name: 'PreToolUse', session_id: 'sess-ask', cwd: '/p/app', tool_name: 'Bash', tool_input: { command } });
    return new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port: PORT, path: '/event', method: 'POST', headers: { 'Content-Type': 'application/json' } }, (res) => {
        let out = ''; res.on('data', (c) => (out += c)); res.on('end', () => resolve(JSON.parse(out)));
      });
      req.on('error', reject); req.end(body);
    });
  }
  const tick = (ms: number) => new Promise((r) => setTimeout(r, ms));

  it('holds the call, then lets it run on Approve', async () => {
    await tick(50);
    let answered = false;
    const res = preToolUse('npm install zod').then((r) => { answered = true; return r; });
    await tick(150);
    expect(answered).toBe(false);
    const pending = listApprovals();
    expect(pending).toHaveLength(1);
    expect(pending[0]).toMatchObject({ what: 'install zod', rule: 'Installing packages', sessionId: 'sess-ask' });
    resolveApproval(pending[0].id, 'allow');
    expect(await res).toEqual({ ok: true });
    expect(listApprovals()).toHaveLength(0);
  });

  it('denies with your note, which the agent reads', async () => {
    const res = preToolUse('npm i left-pad');
    await tick(150);
    resolveApproval(listApprovals()[0].id, 'deny', 'use String.padStart');
    const r = await res as { hookSpecificOutput: { permissionDecision: string; permissionDecisionReason: string } };
    expect(r.hookSpecificOutput.permissionDecision).toBe('deny');
    expect(r.hookSpecificOutput.permissionDecisionReason).toMatch(/use String\.padStart/);
  });

  it('lets everything else straight through', async () => {
    expect(await preToolUse('npm test')).toEqual({ ok: true });
  });
});
