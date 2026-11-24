import * as http from 'http';
import * as vscode from 'vscode';
import { traceStore, TraceEvent, EventKind } from './traceStore';
import { checkGuards } from './guardsManager';
import { nudgeFor, NudgeMode } from './promptHeuristics';
import { stopGateReason } from './stopGate';
import { parsePrompt } from './promptText';

let _server: http.Server | null = null;
let _outputChannel: vscode.OutputChannel;

export function startServer(outputChannel: vscode.OutputChannel, port: number): void {
  _outputChannel = outputChannel;

  if (_server) {
    _outputChannel.appendLine(`[TraceBack] Server already running on :${port}`);
    return;
  }

  _server = http.createServer((req, res) => {
    // Drive-by defense. This endpoint only ever receives curl from Claude Code
    // hooks, which never set an Origin header. A browser making a cross-origin
    // request always does — so any request carrying Origin is a web page (a
    // malicious site probing localhost) and is refused. No CORS headers are
    // sent, so even a permitted request's response stays unreadable to scripts.
    if (req.headers.origin !== undefined) {
      res.writeHead(403);
      res.end();
      return;
    }

    if (req.method === 'POST' && req.url === '/event') {
      let body = '';
      req.on('data', (chunk) => (body += chunk));
      req.on('end', () => {
        try {
          const payload = JSON.parse(body);
          const event = handleHookPayload(payload);

          // UserPromptSubmit: nudge toward a todo breakdown, calibrated to the
          // prompt's substance — nothing for continuations, a soft suggestion
          // for medium prompts, a firm ask (incl. in_progress marking, which
          // is what makes plan attribution work) for multi-part requests.
          // Claude Code merges `additionalContext` into the prompt.
          if (event && event.kind === 'user_prompt') {
            // Classify what the user TYPED: IDE context blocks would inflate the
            // length, and harness-injected turns (task notifications, subagent
            // hand-backs) must never get a todo nudge.
            const parsed = parsePrompt(event.toolResponse ?? '');
            const mode = vscode.workspace.getConfiguration('traceback').get<NudgeMode>('promptNudge') ?? 'narration';
            const instruction = parsed.kind === 'user' ? nudgeFor(parsed.text, mode) : null;
            if (instruction) {
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({
                hookSpecificOutput: {
                  hookEventName:     'UserPromptSubmit',
                  additionalContext: instruction,
                },
              }));
              return;
            }
          }

          // Verify-before-done (opt-in): block the end of a turn while code
          // changed in it has no passing check after its last edit. Skipped
          // when this Stop is already a continuation we caused (no loops).
          if (event && event.kind === 'stop' && payload.stop_hook_active !== true &&
              vscode.workspace.getConfiguration('traceback').get<boolean>('verifyBeforeStop') === true) {
            const session = traceStore.getSession(event.sessionId);
            const reason = session ? stopGateReason(session.nodes, session.cwd) : null;
            if (reason) {
              _outputChannel.appendLine(`[TraceBack] verify-before-done: sent ${event.sessionId.slice(0, 8)} back to check its changes`);
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ decision: 'block', reason }));
              return;
            }
          }

          // Guards: policy rules checked BEFORE execution. A match denies the
          // call immediately, fleet-wide, no human in the loop; the guard name
          // is sent back so Claude receives it as context.
          if (event && event.kind === 'pre_tool_use') {
            const hit = checkGuards(event);
            if (hit) {
              denyCall(event, res, hit.name, hit.reason);
              return;
            }
          }

          // Breakpoint gate: while a session is paused, PreToolUse responses
          // are held open — Claude Code waits on the curl, freezing the agent
          // at the boundary of its next tool call. resume/redirect resolves it.
          if (
            event &&
            event.kind === 'pre_tool_use' &&
            traceStore.getSession(event.sessionId)?.paused
          ) {
            parkCall(event, res);
            return;
          }

          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: true }));
        } catch (err) {
          _outputChannel.appendLine(`[TraceBack] Failed to parse hook payload: ${err}`);
          res.writeHead(400);
          res.end(JSON.stringify({ error: 'Invalid JSON' }));
        }
      });
      return;
    }

    // Health check endpoint — useful to verify the server is up
    if (req.method === 'GET' && req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok', version: '0.1.0' }));
      return;
    }

    res.writeHead(404);
    res.end();
  });

  _server.on('error', (err: NodeJS.ErrnoException) => {
    // A failed bind must not leave the dead server object behind — otherwise
    // every retry sees "_server already running" and silently does nothing.
    _server = null;
    if (err.code === 'EADDRINUSE') {
      _outputChannel.appendLine(
        `[TraceBack] ✗ Port ${port} is already in use — NOT listening. ` +
        `Another TraceBack instance (e.g. the Marketplace extension in a different window) probably owns it.`
      );
      vscode.window.showErrorMessage(
        `TraceBack: Port ${port} is already in use — events are going to another window. ` +
        `Disable other TraceBack instances, then run "TraceBack: Start Listening".`
      );
    } else {
      _outputChannel.appendLine(`[TraceBack] Server error: ${err.message}`);
    }
  });

  _server.listen(port, '127.0.0.1', () => {
    _outputChannel.appendLine(`[TraceBack] Listening on http://127.0.0.1:${port}`);
    vscode.window.setStatusBarMessage(`$(pulse) TraceBack listening on :${port}`, 4000);
  });
}

export function stopServer(): void {
  // Release any frozen agents before going down.
  for (const sessionId of Array.from(_parked.keys())) {
    flushSession(sessionId, 'allow');
  }
  if (!_server) return;
  _server.close(() => {
    _outputChannel.appendLine('[TraceBack] Server stopped.');
  });
  _server = null;
}

// ─── Breakpoint gate ──────────────────────────────────────────────────────────
// Held PreToolUse responses, keyed by session. While parked, the agent's curl
// is blocked and the agent is frozen at its next tool call.

interface ParkedCall {
  event: TraceEvent;
  res:   http.ServerResponse;
}

const _parked = new Map<string, ParkedCall[]>();

function parkCall(event: TraceEvent, res: http.ServerResponse): void {
  const list = _parked.get(event.sessionId) ?? [];
  list.push({ event, res });
  _parked.set(event.sessionId, list);
  _outputChannel.appendLine(
    `[TraceBack] ⏸ holding ${event.toolName ?? 'tool'} call (session ${event.sessionId.slice(0, 8)})`
  );
}

/**
 * Resolve all held calls for a session.
 *  - 'allow': respond neutrally — the tool call proceeds as normal.
 *  - 'deny':  respond with a PreToolUse deny decision; `reason` is fed back
 *             into Claude's context verbatim (the human-in-the-loop redirect).
 */
export function flushSession(sessionId: string, decision: 'allow' | 'deny', reason?: string): number {
  const parked = _parked.get(sessionId) ?? [];
  _parked.delete(sessionId);

  for (const { event, res } of parked) {
    try {
      if (decision === 'allow') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      } else {
        sendDeny(event, res, reason ?? 'Intercepted by user via TraceBack.', 'Intercepted by user');
      }
    } catch (err) {
      _outputChannel.appendLine(`[TraceBack] Failed to flush parked call: ${err}`);
    }
  }
  if (parked.length > 0) {
    _outputChannel.appendLine(
      `[TraceBack] ▶ released ${parked.length} held call(s) (${decision}) for ${sessionId.slice(0, 8)}`
    );
  }
  return parked.length;
}

// Maps the raw Claude Code hook payload into our internal TraceEvent shape.
// Claude Code sends different shapes for PreToolUse vs PostToolUse vs Stop.
function handleHookPayload(payload: Record<string, unknown>): TraceEvent | null {
  const hookType = payload.hook_event_name as string | undefined;

  if (!hookType) {
    _outputChannel.appendLine('[TraceBack] Received payload with no hook_event_name, skipping.');
    return null;
  }

  _outputChannel.appendLine(`[TraceBack] Hook received: ${hookType}`);

  const kind = hookTypeToKind(hookType);
  if (!kind) return null;

  const event: TraceEvent = {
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

  traceStore.addEvent(event);
  return event;
}

/**
 * Defensive error sniffing for PostToolUse payloads. Verified against real
 * transcripts: failed Bash calls return tool_response as a plain string
 * starting with "Error:", while successes return an {stdout, stderr, ...}
 * object. The flag checks cover other tools / future payload shapes.
 */
function isErrorResponse(resp: unknown): boolean {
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

// ─── Guards (see guardsManager.ts for the rules) ─────────────────────────────

function denyCall(event: TraceEvent, res: http.ServerResponse, guardName: string, reason: string): void {
  sendDeny(event, res, reason, `Guard "${guardName}" blocked`);
  _outputChannel.appendLine(`[TraceBack] ⛔ guard "${guardName}" blocked ${event.toolName ?? 'tool'}`);
  vscode.window.showWarningMessage(
    `TraceBack guard "${guardName}" blocked ${event.toolName ?? 'a tool call'}.`
  );
}

/** Shared deny response (used by guards and breakpoint redirects). */
function sendDeny(event: TraceEvent, res: http.ServerResponse, reason: string, label: string): void {
  res.writeHead(200, { 'Content-Type': 'application/json' });
  // Both schemas for compatibility: legacy top-level decision and the
  // current hookSpecificOutput.permissionDecision form.
  res.end(JSON.stringify({
    decision: 'block',
    reason,
    hookSpecificOutput: {
      hookEventName:            'PreToolUse',
      permissionDecision:       'deny',
      permissionDecisionReason: reason,
    },
  }));
  // Synthetic completion so the timeline shows the block instead of an
  // eternally-pending node (a denied call emits no PostToolUse).
  traceStore.addEvent({
    id:           `evt-deny-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    sessionId:    event.sessionId,
    kind:         'post_tool_use',
    toolName:     event.toolName,
    toolResponse: `⛔ ${label}: ${reason}`,
    isError:      true,
    timestamp:    Date.now(),
  });
}

function hookTypeToKind(hookType: string): EventKind | null {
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
