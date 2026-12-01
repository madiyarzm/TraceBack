import * as fs from 'fs';
import * as vscode from 'vscode';
import { TraceSession, traceStore } from './traceStore';
import { flushSession } from './server';
import { askFirstState, AskFirstKey, listApprovals, onDidChangeApprovals, resolveApproval, setAskFirst } from './askFirst';

const REVIEWED_KEY = 'traceback.reviewed';
interface RevertEdit { path: string; old: string; new: string; created: boolean; firstTouch?: boolean }
import { listSessions, loadReview, loadSession } from './sessionArchive';
import {
  addCustomGuard, BuiltinGuardKey, getGuardsState, removeCustomGuard, setBuiltinGuard,
} from './guardsManager';

export interface LLMQueryEvent {
  question:    string;
  nodeContext: string;
}

export class TracebackWebviewProvider implements vscode.WebviewViewProvider {
  private _view?:  vscode.WebviewView;
  private _panel?: vscode.WebviewPanel;

  // Sessions we've already handled for auto-open. Once a session is in here we
  // never auto-reveal for it again — so if the user closes the panel, more
  // events from the same session won't re-pop it. A brand-new session isn't in
  // the set, so it gets a fresh auto-open.
  private _autoOpenedSessions = new Set<string>();
  private _autoOpenedOnce = false;

  private _onLlmQuery = new vscode.EventEmitter<LLMQueryEvent>();
  readonly onLlmQuery = this._onLlmQuery.event;

  /** Requests to fix / review, as counted by the webview (it owns the verdicts). */
  private _onInbox = new vscode.EventEmitter<{ toFix: number; toReview: number }>();
  readonly onInbox = this._onInbox.event;
  private _onRequestDone = new vscode.EventEmitter<{ key: string; verdict: string; title: string; agent: string; finding?: string }>();
  readonly onRequestDone = this._onRequestDone.event;

  constructor(
    private readonly _extensionUri: vscode.Uri,
    private readonly _outputChannel: vscode.OutputChannel,
    private readonly _archiveDir: string,
    /** Where "reviewed" marks persist (globalState). */
    private readonly _state?: vscode.Memento,
  ) {
    // A held call appearing or being answered refreshes every view at once.
    onDidChangeApprovals(() => {
      const active = traceStore.getActiveSession();
      if (active) this.postSessionUpdate(active);
    });
  }

  private _reviewed(): string[] {
    return this._state?.get<string[]>(REVIEWED_KEY) ?? [];
  }

  resolveWebviewView(
    webviewView:  vscode.WebviewView,
    _context:     vscode.WebviewViewResolveContext,
    _token:       vscode.CancellationToken
  ): void {
    this._view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [
        vscode.Uri.joinPath(this._extensionUri, 'webview', 'dist'),
      ],
    };

    webviewView.webview.html = this._getHtml(webviewView.webview, 'sidebar');

    webviewView.webview.onDidReceiveMessage((message) => {
      this._handleWebviewMessage(message);
    });

    this._outputChannel.appendLine('[TraceBack] Webview sidebar resolved.');
  }

  postSessionUpdate(session: TraceSession): void {
    const payload = {
      type: 'session_update',
      // The webview only needs which session updated (it renders from
      // `allSessions`); shipping the full object would leak whole-file
      // baselines into every update. Send just the id.
      session: { id: session.id },
      // Only surface sessions that actually have activity. Empty sessions
      // (e.g. the fresh session created by Clear, or a session that errored
      // before any tool ran) must not spawn ghost swimlanes or trip the
      // swimlane-mode threshold.
      allSessions: traceStore.getAllSessions()
        .filter((s) => s.nodes.some((n) => !n.toolName.startsWith('__')))
        .map((s) => ({
        id:           s.id,
        label:        s.label,
        startedAt:    s.startedAt,
        nodeCount:    s.nodes.filter((n) => !n.toolName.startsWith('__')).length,
        stopped:      s.stopped,
        nodes:        s.nodes,
        anomaly:        s.anomaly,
        anomalyHistory: s.anomalyHistory,
        aiSummary:      s.aiSummary,
        contextTokens: s.contextTokens,
        cwd:           s.cwd,
        paused:        s.paused,
        awaitingInput: s.awaitingInput,
        plan:          s.plan,
        ledger:        s.ledger,
        turnEnds:      s.turnEnds,
        })),
      history: listSessions(this._archiveDir),
      approvals: listApprovals(),
      reviewed:  this._reviewed(),
    };
    this._view?.webview.postMessage(payload);
    this._panel?.webview.postMessage(payload);
  }

  postLlmResponse(answer: string): void {
    const msg = { type: 'llm_response', answer };
    this._view?.webview.postMessage(msg);
    this._panel?.webview.postMessage(msg);
  }

  /**
   * Auto-open policy (`traceback.autoOpen`). The status-bar item is the
   * default way TraceBack announces itself, so the default here is "never".
   * Every mode opens BESIDE the current editor without taking focus — an agent
   * starting work must never yank the cursor out of the terminal or the
   * Claude Code chat. Once per session (or per window) so closing the panel
   * sticks.
   */
  maybeAutoOpenPanel(session: TraceSession, trigger: 'activity' | 'anomaly'): void {
    const mode = autoOpenMode();
    if (mode === 'never') return;
    if (mode === 'onAnomaly' && trigger !== 'anomaly') return;
    if (mode !== 'onAnomaly' && trigger !== 'activity') return;
    // Only once the session has done something visible — ignore the empty
    // shell created by Clear or a prompt-only warm-up (__-prefixed nodes).
    if (!session.nodes.some((n) => !n.toolName.startsWith('__'))) return;
    if (mode === 'firstSession' && this._autoOpenedOnce) return;
    if (this._autoOpenedSessions.has(session.id)) return;
    this._autoOpenedSessions.add(session.id);
    this._autoOpenedOnce = true;
    this.openFullPanel(this._extensionUri, { auto: true });
  }

  openFullPanel(extensionUri: vscode.Uri, opts: { auto?: boolean } = {}): void {
    const preserveFocus = !!opts.auto;
    if (this._panel) {
      this._panel.reveal(undefined, preserveFocus);
      return;
    }

    this._panel = vscode.window.createWebviewPanel(
      'traceback.fullMap',
      'TraceBack',
      { viewColumn: opts.auto ? vscode.ViewColumn.Beside : vscode.ViewColumn.Active, preserveFocus },
      {
        enableScripts:          true,
        retainContextWhenHidden: true,
        localResourceRoots: [
          vscode.Uri.joinPath(extensionUri, 'webview', 'dist'),
        ],
      }
    );
    this._panel.iconPath = vscode.Uri.joinPath(extensionUri, 'assets', 'icon_v3.png');

    this._panel.webview.html = this._getHtml(this._panel.webview, 'panel');

    this._panel.webview.onDidReceiveMessage((message) => {
      this._handleWebviewMessage(message);
    });

    this._panel.onDidDispose(() => {
      this._panel = undefined;
    });
  }

  private _handleWebviewMessage(message: { type: string; [key: string]: unknown }): void {
    switch (message.type) {
      case 'ready': {
        this._postGuards();
        const active = traceStore.getActiveSession();
        if (active) {
          this.postSessionUpdate(active);
        } else {
          // No live session yet — still surface archived history in the panel.
          const msg = { type: 'history_update', history: listSessions(this._archiveDir) };
          this._view?.webview.postMessage(msg);
          this._panel?.webview.postMessage(msg);
        }
        break;
      }
      case 'open_full_panel':
        vscode.commands.executeCommand('traceback.openMap');
        break;
      case 'load_archived': {
        if (typeof message.sessionId === 'string') {
          const archived = loadSession(this._archiveDir, message.sessionId);
          if (archived) {
            const msg = { type: 'archived_session', session: archived };
            this._view?.webview.postMessage(msg);
            this._panel?.webview.postMessage(msg);
          }
        }
        break;
      }
      case 'open_file':
        if (typeof message.filePath === 'string') {
          const find = typeof message.find === 'string' ? message.find : undefined;
          vscode.workspace.openTextDocument(message.filePath).then((doc) => {
            // Land on the edited line: find the snippet the agent wrote.
            const idx = find ? doc.getText().indexOf(find) : -1;
            const selection = idx >= 0
              ? new vscode.Range(doc.positionAt(idx), doc.positionAt(idx + find!.length))
              : undefined;
            vscode.window.showTextDocument(doc, { preview: true, selection }).then((editor) => {
              if (selection) editor.revealRange(selection, vscode.TextEditorRevealType.InCenterIfOutsideViewport);
            });
          }, () => vscode.window.showWarningMessage(`TraceBack: couldn't open ${message.filePath}`));
        }
        break;
      case 'switch_session':
        if (typeof message.sessionId === 'string') {
          const session = traceStore.getSession(message.sessionId);
          if (session) this.postSessionUpdate(session);
        }
        break;
      case 'clear_session':
        traceStore.clearActive();
        break;
      case 'pause_session':
        if (typeof message.sessionId === 'string') {
          traceStore.setPaused(message.sessionId, true);
        }
        break;
      case 'resume_session':
        if (typeof message.sessionId === 'string') {
          traceStore.setPaused(message.sessionId, false);
          flushSession(message.sessionId, 'allow');
        }
        break;
      case 'redirect_session':
        if (typeof message.sessionId === 'string') {
          const reason = typeof message.message === 'string' && message.message.trim()
            ? message.message.trim()
            : undefined;
          flushSession(message.sessionId, 'deny', reason);
          traceStore.setPaused(message.sessionId, false);
        }
        break;
      case 'llm_query':
        this._onLlmQuery.fire({
          question:    (message.question as string) ?? '',
          nodeContext: (message.nodeContext as string) ?? '',
        });
        break;
      case 'set_guard':
        if (typeof message.key === 'string') {
          void setBuiltinGuard(message.key as BuiltinGuardKey, message.enabled === true)
            .then(() => this._postGuards());
        }
        break;
      case 'add_custom_guard':
        if (typeof message.pattern === 'string') {
          addCustomGuard(message.pattern)
            .then(() => this._postGuards())
            .catch((err) => {
              vscode.window.showWarningMessage(`TraceBack: ${err.message ?? err}`);
              this._postGuards();
            });
        }
        break;
      case 'remove_custom_guard':
        if (typeof message.pattern === 'string') {
          void removeCustomGuard(message.pattern).then(() => this._postGuards());
        }
        break;
      case 'get_guards':
        this._postGuards();
        break;
      case 'try_demo':
        void vscode.commands.executeCommand('traceback.tryDemo');
        break;
      case 'inbox':
        this._onInbox.fire({ toFix: Number(message.toFix) || 0, toReview: Number(message.toReview) || 0 });
        break;
      case 'request_done':
        if (typeof message.key === 'string') {
          this._onRequestDone.fire({ key: message.key, verdict: String(message.verdict), title: String(message.title ?? ''),
            agent: String(message.agent ?? 'Agent'), finding: typeof message.finding === 'string' ? message.finding : undefined });
        }
        break;
      case 'resolve_approval':
        if (typeof message.id === 'string') {
          resolveApproval(message.id, message.decision === 'allow' ? 'allow' : 'deny',
            typeof message.note === 'string' ? message.note : undefined);
        }
        break;
      case 'set_reviewed':
        if (typeof message.key === 'string') {
          const set = new Set(this._reviewed());
          if (message.reviewed === true) set.add(message.key); else set.delete(message.key);
          void this._state?.update(REVIEWED_KEY, [...set].slice(-3000)).then(() => {
            const active = traceStore.getActiveSession();
            if (active) this.postSessionUpdate(active);
          });
        }
        break;
      case 'set_ask_first':
        if (typeof message.key === 'string') {
          void setAskFirst(message.key as AskFirstKey, message.enabled === true).then(() => this._postGuards());
        }
        break;
      case 'set_verify_gate': {
        const config = vscode.workspace.getConfiguration('traceback');
        const target = vscode.workspace.workspaceFolders?.length ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global;
        void config.update('verifyBeforeStop', message.enabled === true, target).then(() => this._postGuards());
        break;
      }
      case 'revert_request':
        if (Array.isArray(message.edits)) {
          void this._revertRequest(String(message.title ?? 'this request'), String(message.sessionId ?? ''),
            message.edits as RevertEdit[]);
        }
        break;
      case 'request_review':
        if (typeof message.sessionId === 'string') {
          void this._postReviewData(message.sessionId);
        }
        break;
      default:
        this._outputChannel.appendLine(`[TraceBack] Unknown webview message: ${message.type}`);
    }
  }

  private _postGuards(): void {
    const msg = {
      type: 'guards_update',
      guards: {
        ...getGuardsState(),
        askFirst: askFirstState(),
        verifyBeforeStop: vscode.workspace.getConfiguration('traceback').get<boolean>('verifyBeforeStop') === true,
      },
    };
    this._view?.webview.postMessage(msg);
    this._panel?.webview.postMessage(msg);
  }

  /**
   * Undo one request: put back exactly what its edits replaced, newest first.
   * Anything changed since no longer matches and is skipped (never guessed).
   * Applied as a WorkspaceEdit, so Cmd+Z in each file brings it back.
   */
  private async _revertRequest(title: string, sessionId: string, edits: RevertEdit[]): Promise<void> {
    const byFile = new Map<string, RevertEdit[]>();
    for (const e of edits) {
      if (typeof e?.path !== 'string') continue;
      byFile.set(e.path, [...(byFile.get(e.path) ?? []), e]);
    }
    if (!byFile.size) return;
    const names = [...byFile.keys()].map((p) => p.split('/').pop()).join(', ');
    const pick = await vscode.window.showWarningMessage(
      `Revert the changes from “${title.slice(0, 80)}”?`,
      { modal: true, detail: `${byFile.size} file${byFile.size === 1 ? '' : 's'}: ${names}.\n\nOnly this request's edits are undone. Anything changed since is skipped. You can undo the revert with Cmd+Z in each file.` },
      'Revert',
    );
    if (pick !== 'Revert') return;

    const baselines = traceStore.getSession(sessionId)?.baselines ?? {};
    const we = new vscode.WorkspaceEdit();
    const touched: vscode.Uri[] = [];
    const skipped: string[] = [];
    let undone = 0;
    for (const [path, list] of byFile) {
      const uri = vscode.Uri.file(path);
      let doc: vscode.TextDocument;
      try { doc = await vscode.workspace.openTextDocument(uri); } catch { skipped.push(`${path.split('/').pop()} (gone)`); continue; }
      const text = doc.getText();
      let next = text;
      let ok = 0;
      for (const e of [...list].reverse()) {
        if (e.created) {
          // A whole-file write: only restorable when it's still exactly what was written
          // and this request was the file's first change this session.
          const base = baselines[path];
          if (e.firstTouch && base && next === e.new) {
            if (base.content === null) { we.deleteFile(uri, { ignoreIfNotExists: true }); ok++; next = ''; break; }
            next = base.content; ok++;
          } else skipped.push(`${path.split('/').pop()} (rewritten, changed since)`);
          continue;
        }
        const at = e.new ? next.indexOf(e.new) : -1;
        if (at < 0 || next.indexOf(e.new, at + 1) >= 0) { skipped.push(`${path.split('/').pop()} (changed since)`); continue; }
        next = next.slice(0, at) + e.old + next.slice(at + e.new.length);
        ok++;
      }
      if (ok && next !== '' ) {
        we.replace(uri, new vscode.Range(doc.positionAt(0), doc.positionAt(text.length)), next);
        touched.push(uri);
      }
      undone += ok;
    }
    const applied = undone > 0 && await vscode.workspace.applyEdit(we);
    for (const uri of touched) {
      try { await (await vscode.workspace.openTextDocument(uri)).save(); } catch { /* left dirty for the user */ }
    }
    const msg = applied
      ? `TraceBack: reverted ${undone} edit${undone === 1 ? '' : 's'}${skipped.length ? `; skipped ${[...new Set(skipped)].join(', ')}` : ''}.`
      : `TraceBack: nothing reverted${skipped.length ? ` (${[...new Set(skipped)].join(', ')})` : ''}.`;
    if (applied) vscode.window.showInformationMessage(msg); else vscode.window.showWarningMessage(msg);
  }

  /**
   * Net-change review data: for every file baselined during the session, pair
   * the pre-edit snapshot with the file's CURRENT content on disk. Sent on
   * demand only — baselines are whole files and must not ride every
   * session_update.
   */
  private async _postReviewData(sessionId: string): Promise<void> {
    const session = traceStore.getSession(sessionId);
    // Not live (History): use the net change saved at the end of its turns.
    if (!session) {
      const files = loadReview(this._archiveDir, sessionId) ?? [];
      const msg = { type: 'review_data', sessionId, files };
      this._view?.webview.postMessage(msg);
      this._panel?.webview.postMessage(msg);
      return;
    }
    const baselines = session.baselines ?? {};

    const files = await Promise.all(
      Object.entries(baselines).map(async ([path, baseline]) => {
        let current: string | null = null;
        try {
          current = await fs.promises.readFile(path, 'utf8');
        } catch {
          current = null; // deleted since (or unreadable)
        }
        return { path, baseline: baseline.content, current };
      })
    );

    const msg = { type: 'review_data', sessionId, files };
    this._view?.webview.postMessage(msg);
    this._panel?.webview.postMessage(msg);
  }

  private _getHtml(webview: vscode.Webview, mode: 'sidebar' | 'panel'): string {
    const distUri   = vscode.Uri.joinPath(this._extensionUri, 'webview', 'dist');
    // Cache-bust: the bundle filename is stable (no content hash), so without a
    // changing query string the webview serves a stale cached copy across reloads.
    const v         = Date.now();
    const scriptUri = `${webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'assets', 'index.js'))}?v=${v}`;
    const styleUri  = `${webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'assets', 'index.css'))}?v=${v}`;

    const nonce = getNonce();
    const csp = [
      `default-src 'none'`,
      `style-src ${webview.cspSource} 'unsafe-inline'`,
      `script-src 'nonce-${nonce}'`,
      `img-src ${webview.cspSource} data: blob:`,
      `font-src ${webview.cspSource}`,
    ].join('; ');

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="${csp}" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="${styleUri}" />
  <title>TraceBack</title>
</head>
<body>
  <div id="root"></div>
  <script nonce="${nonce}">window.__TB_MODE__ = '${mode}';</script>
  <script nonce="${nonce}" src="${scriptUri}"></script>
</body>
</html>`;
  }

  dispose(): void {
    this._onLlmQuery.dispose();
  }
}

function getNonce(): string {
  let text = '';
  const possible = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  for (let i = 0; i < 32; i++) {
    text += possible.charAt(Math.floor(Math.random() * possible.length));
  }
  return text;
}

export type AutoOpenMode = 'never' | 'onAnomaly' | 'firstSession' | 'everySession';

/** Resolve `traceback.autoOpen`, honoring an explicit legacy `autoOpenMap`. */
export function autoOpenMode(): AutoOpenMode {
  const cfg = vscode.workspace.getConfiguration('traceback');
  const explicit = cfg.inspect<AutoOpenMode>('autoOpen');
  const set = explicit?.workspaceFolderValue ?? explicit?.workspaceValue ?? explicit?.globalValue;
  if (set) return set;
  const legacy = cfg.inspect<boolean>('autoOpenMap');
  const legacySet = legacy?.workspaceFolderValue ?? legacy?.workspaceValue ?? legacy?.globalValue;
  if (legacySet === true) return 'firstSession';
  return cfg.get<AutoOpenMode>('autoOpen') ?? 'never';
}
