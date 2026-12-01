import type { IncomingHttpHeaders } from 'http';

/** Identifies the hook entries TraceBack owns in ~/.claude/settings.json. */
export const HOOK_MARKER = '# traceback-managed';

/**
 * Who started the session, forwarded from the hook's environment. Weave Checks
 * sets WEAVE_PROMPT_INITIATOR=automation on every `claude -p` review it runs
 * locally, so hooks can tell its sessions from a person at a prompt.
 */
export const INITIATOR_HEADER = 'x-prompt-initiator';

/**
 * The command every TraceBack hook runs: pipe the hook payload (stdin) to the
 * local server. The `${WEAVE_PROMPT_INITIATOR:-}` expansion happens in the
 * hook's shell; when the variable is unset the value is empty and curl sends
 * no header at all.
 */
export function hookCommand(port: number): string {
  return `curl -s -X POST http://127.0.0.1:${port}/event` +
    ` -H 'Content-Type: application/json'` +
    ` -H "X-Prompt-Initiator: \${WEAVE_PROMPT_INITIATOR:-}"` +
    ` -d @- ${HOOK_MARKER}`;
}

/** True for a session an automated tool started, not the user. */
export function isAutomated(headers: IncomingHttpHeaders): boolean {
  return headers[INITIATOR_HEADER] === 'automation';
}
