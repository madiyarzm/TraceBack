import * as vscode from 'vscode';
import { TraceSession } from './traceStore';

/**
 * The always-visible, never-intrusive surface: one status-bar item that says
 * what the agent is doing and opens the Action Map on click. This replaces
 * auto-opening an editor tab as the default way TraceBack announces itself.
 */
export class TracebackStatusBar implements vscode.Disposable {
  private readonly _item: vscode.StatusBarItem;

  /** @param name "TraceBack", or "TraceBack dev" in the F5 host so the two are never confused. */
  constructor(private readonly _name = 'TraceBack') {
    this._item = vscode.window.createStatusBarItem('traceback.status', vscode.StatusBarAlignment.Left, 50);
    this._item.name = _name;
    this._item.command = 'traceback.openMap';
    this.update(null);
    this._item.show();
  }

  update(session: TraceSession | null): void {
    const item = this._item;
    item.backgroundColor = undefined;

    const actions = session
      ? session.nodes.filter((n) => !n.toolName.startsWith('__')).reduce((sum, n) => sum + (n.count ?? 1), 0)
      : 0;

    if (!session || actions === 0) {
      item.text = `$(pulse) ${this._name}`;
      item.tooltip = `${this._name}: no agent activity yet. Click to open the Action Map.`;
      return;
    }

    const plural = `${actions} action${actions === 1 ? '' : 's'}`;
    const anomaly = session.anomaly?.isAnomalous && session.anomaly.type !== 'stall' ? session.anomaly : null;

    if (anomaly) {
      item.text = `$(warning) ${this._name} · ${anomaly.title ?? 'anomaly'}`;
      item.tooltip = `${anomaly.description ?? anomaly.reason ?? 'Anomaly detected'}\nClick to open the Action Map.`;
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.errorBackground');
    } else if (session.paused) {
      item.text = `$(debug-pause) ${this._name} · paused`;
      item.tooltip = 'The agent is paused at a breakpoint. Click to resume from the Action Map.';
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
    } else if (session.awaitingInput && !session.stopped) {
      item.text = `$(bell) ${this._name} · waiting for you`;
      item.tooltip = `${session.awaitingInput}\nClick to open the Action Map.`;
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
    } else if (!session.stopped) {
      item.text = `$(pulse) ${this._name} · ${plural}`;
      item.tooltip = `Agent working in ${session.label}. Click to open the Action Map.`;
    } else {
      item.text = `$(check) ${this._name} · ${plural}`;
      item.tooltip = `Agent finished in ${session.label}. Click to review.`;
    }
  }

  dispose(): void {
    this._item.dispose();
  }
}
