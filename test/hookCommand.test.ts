import { describe, it, expect } from 'vitest';
import * as http from 'http';
import { execFile } from 'child_process';
import type { AddressInfo } from 'net';
import { HOOK_MARKER, INITIATOR_HEADER, hookCommand, isAutomated } from '../src/hookCommand';

/** Runs the hook command the way Claude Code does (a shell, payload on stdin). */
async function runHook(env: Record<string, string>): Promise<{ headers: http.IncomingHttpHeaders; body: string }> {
  let received: { headers: http.IncomingHttpHeaders; body: string } | null = null;
  const server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      received = { headers: req.headers, body };
      res.end('{"ok":true}');
    });
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const port = (server.address() as AddressInfo).port;
  try {
    await new Promise<void>((resolve, reject) => {
      const child = execFile('sh', ['-c', hookCommand(port)], { env: { PATH: process.env.PATH ?? '', ...env } },
        (err) => (err ? reject(err) : resolve()));
      child.stdin!.end('{"hook_event_name":"Stop","session_id":"s1"}');
    });
  } finally {
    server.close();
  }
  return received!;
}

describe('hook command', () => {
  it('keeps the managed marker so install and removal still find it', () => {
    expect(hookCommand(7777)).toContain(HOOK_MARKER);
    expect(hookCommand(7777)).toContain('http://127.0.0.1:7777/event');
  });

  it('forwards WEAVE_PROMPT_INITIATOR from the hook environment', async () => {
    const got = await runHook({ WEAVE_PROMPT_INITIATOR: 'automation' });
    expect(got.headers[INITIATOR_HEADER]).toBe('automation');
    expect(JSON.parse(got.body)).toEqual({ hook_event_name: 'Stop', session_id: 's1' });
    expect(isAutomated(got.headers)).toBe(true);
  });

  it('sends no initiator for a person at a prompt', async () => {
    const got = await runHook({});
    // curl drops a header whose value is empty, so nothing is sent at all.
    expect(got.headers[INITIATOR_HEADER]).toBeUndefined();
    expect(isAutomated(got.headers)).toBe(false);
  });

  it('exits cleanly and silently when TraceBack is not running', async () => {
    // A port that was just free: nothing listens there now.
    const probe = http.createServer();
    await new Promise<void>((r) => probe.listen(0, '127.0.0.1', r));
    const port = (probe.address() as AddressInfo).port;
    await new Promise<void>((r) => probe.close(() => r()));
    const result = await new Promise<{ code: number | null; stdout: string; stderr: string }>((resolve) => {
      const child = execFile('sh', ['-c', hookCommand(port)], { env: { PATH: process.env.PATH ?? '' } },
        (err, stdout, stderr) => resolve({ code: err ? (err as NodeJS.ErrnoException & { code?: number }).code as unknown as number : 0, stdout, stderr }));
      child.stdin!.end('{"hook_event_name":"PreToolUse","session_id":"s1"}');
    });
    expect(result).toEqual({ code: 0, stdout: '', stderr: '' });
  });
});
