/**
 * Raw Claude Code hook payload → TraceEvent. Pure (no vscode): the server
 * uses it for live traffic, and the demo capture uses it to drive the real
 * traceStore without VS Code.
 */
import type { EventKind, TraceEvent } from './traceStore';

export function hookTypeToKind(hookType: string): EventKind | null {
  switch (hookType) {
    case 'PreToolUse':         return 'pre_tool_use';
    case 'PostToolUse':        return 'post_tool_use';
    // Failures arrive on a dedicated event — PostToolUse only fires on success
    case 'PostToolUseFailure': return 'post_tool_use';
    case 'Stop':               return 'stop';
    case 'Notification':       return 'notification';
    case 'UserPromptSubmit':   return 'user_prompt';
    default:
      return null;
  }
}

/** Null for payloads TraceBack doesn't track (no hook name, unknown hook). */
export function payloadToEvent(payload: Record<string, unknown>): TraceEvent | null {
  const hookType = payload.hook_event_name as string | undefined;
  if (!hookType) return null;
  const kind = hookTypeToKind(hookType);
  if (!kind) return null;
  return {
    id: `evt-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    sessionId: (payload.session_id as string) ?? 'default',
    kind,
    toolName: payload.tool_name as string | undefined,
    toolInput: payload.tool_input as Record<string, unknown> | undefined,
    toolResponse:
      // Notification payloads carry the user-facing prompt in `message`;
      // UserPromptSubmit carries the user's prompt text in `prompt`.
      kind === 'notification'
        ? (payload.message as string | undefined)
        : kind === 'user_prompt'
          ? (payload.prompt as string | undefined)
          : typeof payload.tool_response === 'string'
            ? payload.tool_response
            : JSON.stringify(payload.tool_response),
    isError: hookType === 'PostToolUseFailure' || isErrorResponse(payload.tool_response),
    transcriptPath: payload.transcript_path as string | undefined,
    cwd: payload.cwd as string | undefined,
    timestamp: Date.now(),
  };
}

/**
 * Defensive error sniffing for PostToolUse payloads. Verified against real
 * transcripts: failed Bash calls return tool_response as a plain string
 * starting with "Error:", while successes return an {stdout, stderr, ...}
 * object. The flag checks cover other tools / future payload shapes.
 */
export function isErrorResponse(resp: unknown): boolean {
  if (typeof resp === 'string') return /^Error[:\s]/i.test(resp);
  if (resp && typeof resp === 'object') {
    const r = resp as Record<string, unknown>;
    if (r.is_error === true || r.isError === true) return true;
    if (r.success === false) return true;
    if (typeof r.exitCode === 'number' && r.exitCode !== 0) return true;
    if (typeof r.exit_code === 'number' && r.exit_code !== 0) return true;
    if (r.interrupted === true) return true;
  }
  return false;
}
