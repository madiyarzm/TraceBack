import * as vscode from 'vscode';
import * as path from 'path';
import { startServer, stopServer } from './server';
import { installHooks, removeHooks } from './hookManager';
import { traceStore, TraceSession } from './traceStore';
import { TracebackWebviewProvider } from './webviewProvider';
import { callLLM, LLMConfig } from './llmClient';
import { loadEnvFromAllKnownLocations } from './envLoader';
import { saveReview, saveSession } from './sessionArchive';
import { TracebackStatusBar } from './statusBar';
import { listApprovals, onDidChangeApprovals } from './askFirst';
import { isDemoSession, playDemo } from './demoPlayer';

let outputChannel: vscode.OutputChannel;
/** True under F5 (Extension Development Host). */
let devMode = false;
const DEV_PORT = 7778;

/**
 * Resolves the LLM backend in this priority order, per knob:
 *   1. VS Code setting (explicit, per-machine override)
 *   2. process.env (.env file or shell env)
 *   3. hard-coded default
 *
 * Provider auto-detects from the env: if the user only set GROQ_API_KEY (or
 * OLLAMA_MODEL) without flipping traceback.llmProvider, we still light up
 * the Narrative Engine instead of silently doing nothing.
 */
function getLLMConfig(): LLMConfig | null {
  const cfg = vscode.workspace.getConfiguration('traceback');

  let provider = cfg.get<string>('llmProvider') ?? 'disabled';
  if (provider === 'disabled') {
    if (process.env.GROQ_API_KEY)  provider = 'groq';
    else if (process.env.OLLAMA_MODEL) provider = 'ollama';
    else return null;
  }

  return {
    provider: provider as 'groq' | 'ollama',
    apiKey:
      cfg.get<string>('groqApiKey') ||
      process.env.GROQ_API_KEY ||
      '',
    model: provider === 'groq'
      ? (cfg.get<string>('groqModel') ||
         process.env.GROQ_MODEL ||
         'llama-3.1-8b-instant')
      : (cfg.get<string>('ollamaModel') ||
         process.env.OLLAMA_MODEL ||
         'llama3.2'),
    ollamaPort:
      cfg.get<number>('ollamaPort') ||
      Number(process.env.OLLAMA_PORT) ||
      11434,
  };
}

const SUMMARY_SYSTEM =
  'You are a pragmatic, ultra-concise senior engineering monitor watching an AI coding agent work. ' +
  'Describe what the agent just did and its current state in plain, punchy English. ' +
  'HARD LIMITS: maximum 2 short sentences. No greetings, no preamble, no hedging. ' +
  'NO markdown of any kind: no **, no #, no bullets, no code fences. Plain text only.';

const CHAT_SYSTEM =
  'You are a pragmatic senior engineer answering questions about an AI coding agent\'s action timeline. ' +
  'Be direct: maximum 2 short sentences OR 3 short bullet lines starting with "- ". ' +
  'Never use greetings or preamble ("Sure...", "Looking at this..."). ' +
  'Never use headings (#) or section labels like "Possible Context:". Bold (**term**) and `code` are allowed, nothing else. ' +
  'Name the exact tools/files involved. If the timeline does not contain the answer, say so in one sentence.';

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  outputChannel = vscode.window.createOutputChannel('TraceBack');
  outputChannel.appendLine('[TraceBack] Extension activating...');

  const workspaceFolders =
    vscode.workspace.workspaceFolders?.map((f) => f.uri.fsPath) ?? [];
  const loadedKeys = loadEnvFromAllKnownLocations(
    context.extensionUri.fsPath,
    workspaceFolders,
  );
  if (loadedKeys.length) {
    outputChannel.appendLine(
      `[TraceBack] Loaded .env keys: ${loadedKeys.join(', ')}`,
    );
  }

  const config      = vscode.workspace.getConfiguration('traceback');
  // F5 development host: run side by side with the installed extension.
  // Its own port (the installed copy owns 7777), and never touch the shared
  // ~/.claude/settings.json hooks — feed it with `npm run demo` instead.
  devMode = context.extensionMode === vscode.ExtensionMode.Development;
  const port: number =
    Number(process.env.TRACEBACK_PORT) || (devMode ? DEV_PORT : (config.get<number>('port') ?? 7777));
  const autoInstall: boolean = !devMode && (config.get('autoInstallHooks') ?? true);
  if (devMode) {
    outputChannel.appendLine(
      `[TraceBack] Development host: listening on :${port}; global Claude Code hooks left untouched.`);
  }

  startServer(outputChannel, port);

  if (autoInstall) {
    await installHooks(port, outputChannel);
  }

  // Dev and installed builds share globalStorage (same extension id); keep the
  // dev build's seeded sessions out of the real History list.
  const archiveDir = path.join(context.globalStorageUri.fsPath, devMode ? 'sessions-dev' : 'sessions');

  const provider = new TracebackWebviewProvider(context.extensionUri, outputChannel, archiveDir, context.globalState);
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider('traceback.mapView', provider, {
      webviewOptions: { retainContextWhenHidden: true },
    })
  );

  const statusBar = new TracebackStatusBar(devMode ? 'TraceBack dev' : 'TraceBack');
  context.subscriptions.push(statusBar);

  // The inbox: held calls (known here) and requests to fix/review (counted by
  // the webview), in the status bar; a finished request that needs attention
  // raises one notification, however many views reported it.
  context.subscriptions.push(onDidChangeApprovals(() => statusBar.setInbox({ approvals: listApprovals().length })));
  context.subscriptions.push(provider.onInbox((inbox) => statusBar.setInbox(inbox)));
  const announced = new Set<string>();
  context.subscriptions.push(provider.onRequestDone((r) => {
    if (announced.has(r.key)) return;
    announced.add(r.key);
    const head = r.verdict === 'fix' ? 'needs fixing' : 'is worth a check';
    const msg = `${r.agent}: “${r.title}” ${head}${r.finding ? `. ${r.finding}.` : '.'}`;
    const show = r.verdict === 'fix' ? vscode.window.showWarningMessage : vscode.window.showInformationMessage;
    void show(msg, 'Review').then((pick) => { if (pick === 'Review') void vscode.commands.executeCommand('traceback.openMap'); });
  }));

  // LLM auto-summary: fires only after a 4s quiet period (no agent events),
  // and only when the timeline actually changed since the last summary —
  // token refreshes and stall re-checks must not regenerate the text.
  let summaryTimer: ReturnType<typeof setTimeout> | null = null;
  let lastSummarySig = '';

  // Debounced disk archive: at most one write per session per 2s while live;
  // a Stop event flushes immediately so finished sessions are never lost.
  const archiveTimers = new Map<string, ReturnType<typeof setTimeout>>();
  function archive(session: TraceSession): void {
    if (isDemoSession(session.id)) return; // the demo never lands in your History
    try {
      saveSession(archiveDir, session);
      // End of a turn: keep the net change (before/after) for History's review.
      if (session.stopped) saveReview(archiveDir, session);
    } catch (err) {
      outputChannel.appendLine(`[TraceBack] Archive write failed: ${err}`);
    }
  }

  context.subscriptions.push(
    traceStore.onDidUpdate((session) => {
      provider.postSessionUpdate(session);
      provider.maybeAutoOpenPanel(session, 'activity');
      statusBar.update(session);

      const pendingSave = archiveTimers.get(session.id);
      if (pendingSave) clearTimeout(pendingSave);
      if (session.stopped) {
        archiveTimers.delete(session.id);
        archive(session);
      } else {
        archiveTimers.set(session.id, setTimeout(() => {
          archiveTimers.delete(session.id);
          archive(session);
        }, 2000));
      }

      if (summaryTimer) clearTimeout(summaryTimer);
      summaryTimer = setTimeout(async () => {
        const cfg = getLLMConfig();
        if (!cfg) return;
        const realNodes = session.nodes.filter((n) => n.toolName !== '__thinking__');
        if (realNodes.filter((n) => n.toolName !== '__prompt__').length === 0) return;

        const sig = `${session.id}|${realNodes.length}|${realNodes[realNodes.length - 1]?.status}|${session.stopped}`;
        if (sig === lastSummarySig) return;

        const nodeLines = realNodes
          .map((n) => n.toolName === '__prompt__'
            ? `USER PROMPT: "${n.label}"`
            : `${n.toolName}: ${n.label} [${n.status}]`)
          .join('\n');
        try {
          const summary = await callLLM(cfg, SUMMARY_SYSTEM, `Agent actions:\n${nodeLines}`, 90);
          traceStore.setAiSummary(session.id, summary);
          lastSummarySig = sig;
        } catch (err) {
          outputChannel.appendLine(`[TraceBack] LLM summary error: ${err}`);
        }
      }, 4000);
    })
  );

  // On-demand chat queries from the webview
  context.subscriptions.push(
    provider.onLlmQuery(async ({ question, nodeContext }) => {
      const cfg = getLLMConfig();
      if (!cfg) {
        provider.postLlmResponse(
          'LLM is not configured. Add traceback.llmProvider (groq or ollama) in VS Code settings.'
        );
        return;
      }
      try {
        const answer = await callLLM(
          cfg,
          CHAT_SYSTEM,
          `Agent timeline:\n${nodeContext}\n\nQuestion: ${question}`
        );
        provider.postLlmResponse(answer);
      } catch (err) {
        outputChannel.appendLine(`[TraceBack] LLM chat error: ${err}`);
        provider.postLlmResponse(`Error calling LLM: ${err}`);
      }
    })
  );

  // Time-based anomaly detection (silent stalls) — check every 5 seconds
  const anomalyTimer = setInterval(() => traceStore.checkStalls(), 5000);
  context.subscriptions.push({ dispose: () => clearInterval(anomalyTimer) });

  // OS-level alert on anomaly onset — works even when the sidebar is hidden.
  // Fires once per detection (traceStore dedupes re-evaluations).
  context.subscriptions.push(
    traceStore.onAnomaly(({ session, record }) => {
      provider.maybeAutoOpenPanel(session, 'anomaly');
      vscode.window
        .showWarningMessage(`TraceBack — ${session.label}: ${record.reason}`, 'Open Action Map')
        .then((choice) => {
          if (choice === 'Open Action Map') {
            vscode.commands.executeCommand('traceback.openMap');
          }
        });
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('traceback.openMap', () => {
      provider.openFullPanel(context.extensionUri);
    }),
    vscode.commands.registerCommand('traceback.tryDemo', () => {
      provider.openFullPanel(context.extensionUri);
      void playDemo(context.extensionUri, context.globalStorageUri.fsPath, (s) => outputChannel.appendLine(s));
    }),
    vscode.commands.registerCommand('traceback.clearSession', () => {
      traceStore.clearActive();
      vscode.window.showInformationMessage('TraceBack: Session cleared.');
    }),
    vscode.commands.registerCommand('traceback.startListening', async () => {
      startServer(outputChannel, port);
      if (autoInstall) await installHooks(port, outputChannel);
    }),
    vscode.commands.registerCommand('traceback.stopListening', async () => {
      stopServer();
      if (!devMode) await removeHooks(outputChannel);
    })
  );

  outputChannel.appendLine('[TraceBack] Ready.');
}

export async function deactivate(): Promise<void> {
  stopServer();
  traceStore.dispose();
  // Strip our curl hooks on the way out so a disabled or uninstalled extension
  // doesn't leave Claude Code POSTing to a dead port on every tool call.
  // removeHooks only touches traceback-tagged entries, so it's safe here.
  try {
    if (outputChannel && !devMode) await removeHooks(outputChannel);
  } catch {
    /* best-effort during shutdown */
  }
}
