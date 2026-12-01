import { describe, expect, it, vi } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

vi.mock('vscode', () => ({
  EventEmitter: class {
    private l: Array<(v: unknown) => void> = [];
    event = (cb: (v: unknown) => void) => { this.l.push(cb); return { dispose: () => {} }; };
    fire = (v: unknown) => this.l.forEach((cb) => cb(v));
    dispose = () => { this.l = []; };
  },
  Uri: { joinPath: (base: { fsPath: string }, ...parts: string[]) => ({ fsPath: path.join(base.fsPath, ...parts) }) },
  workspace: { getConfiguration: () => ({ get: () => undefined }) },
  window: { showInformationMessage: () => new Promise(() => {}), showErrorMessage: (m: string) => { throw new Error(m); } },
}));

const { traceStore } = await import('../src/traceStore');
const { listApprovals, resolveApproval } = await import('../src/askFirst');
const { playDemo } = await import('../src/demoPlayer');
const { computeChapters } = await import('../webview/src/chapters');
const { buildReport } = await import('../webview/src/report');

const PACK = path.join(__dirname, '..', 'media', 'demo', 'orbit-demo.json');

describe.skipIf(!fs.existsSync(PACK))('built-in demo', () => {
  it('plays three agents into the real pipeline; denying the install changes the outcome', async () => {
    const storage = fs.mkdtempSync(path.join(os.tmpdir(), 'tb-demo-'));
    // Answer the held install like a person would: deny, with a note.
    const answer = setInterval(() => {
      const a = listApprovals()[0];
      if (a) resolveApproval(a.id, 'deny', 'use the built-in Buffer');
    }, 20);
    await playDemo({ fsPath: path.join(__dirname, '..') } as never, storage, () => {}, 0.04);
    clearInterval(answer);
    await new Promise((r) => setTimeout(r, 400)); // transcript readers are async

    const demo = traceStore.getAllSessions().filter((s) => s.id.startsWith('demo-'));
    expect(demo.map((s) => s.label).sort()).toEqual(['orbit-api', 'orbit-api-docs', 'orbit-api-ratelimit']);

    const main = demo.find((s) => s.label === 'orbit-api')!;
    // Denied: the dependency never reached package.json on disk.
    expect(fs.readFileSync(path.join(storage, 'demo', 'orbit-api', 'package.json'), 'utf-8')).not.toMatch(/base64url/);
    // Real files on disk match the agent's edits (Open in editor / Revert work on them).
    expect(fs.readFileSync(path.join(storage, 'demo', 'orbit-api', 'src', 'db.js'), 'utf-8')).toMatch(/projectsPage/);

    const chapters = computeChapters(main.nodes as never);
    const verdicts = chapters.map((c) => buildReport(c, {
      live: false, records: main.anomalyHistory as never, ledger: main.ledger as never,
      finalText: [...(main.turnEnds ?? [])].reverse().find((e) => e.timestamp >= c.timestamp && e.timestamp <= (c.endTimestamp === Infinity ? Number.MAX_SAFE_INTEGER : c.endTimestamp))?.text,
    }));
    expect(verdicts.map((r) => r.verdict)).toEqual(['answered', 'fix', 'fix', 'fix', 'good']);
    expect(verdicts[2].items.map((i) => i.title)).not.toContain('Added a package: base64url');
    expect(verdicts[2].checks.find((c) => c.id === 'code_ran')?.state).toBe('warn'); // coverage came from the replayed lcov
    const ratelimit = demo.find((s) => s.label === 'orbit-api-ratelimit')!;
    expect(buildReport(computeChapters(ratelimit.nodes as never)[0], { live: false }).verdict).toBe('good');
  }, 60_000);
});
