import * as vscode from 'vscode';
import { TraceSession } from './traceStore';

/**
 * The always-visible, never-intrusive surface: one status-bar item that says
 * what the agent is doing and opens the TraceBack on click. This replaces
 * auto-opening an editor tab as the default way TraceBack announces itself.
 */
export class TracebackStatusBar implements vscode.Disposable {
  private readonly _item: vscode.StatusBarItem;
  private _session: TraceSession | null = null;
  private _inbox = { approvals: 0, toFix: 0, toReview: 0 };

  /** What's waiting on you across every agent: held calls, requests to fix or review. */
  setInbox(inbox: Partial<{ approvals: number; toFix: number; toReview: number }>): void {
    this._inbox = { ...this._inbox, ...inbox };
    this.update(this._session);
  }

  /** @param name "TraceBack", or "TraceBack dev" in the F5 host so the two are never confused. */
  constructor(private readonly _name = 'TraceBack') {
    this._item = vscode.window.createStatusBarItem('traceback.status', vscode.StatusBarAlignment.Left, 50);
    this._item.name = _name;
    this._item.command = 'traceback.openMap';
    this.update(null);
    this._item.show();
  }

  update(session: TraceSession | null): void {
    this._session = session;
    const item = this._item;
    item.backgroundColor = undefined;
    const { approvals, toFix, toReview } = this._inbox;

    // A held call blocks an agent: it outranks everything else.
    if (approvals > 0) {
      item.text = `$(bell-dot) ${this._name} · ${approvals} need${approvals === 1 ? 's' : ''} your OK`;
      item.tooltip = `${approvals} agent step${approvals === 1 ? ' is' : 's are'} paused until you approve or deny. Click to open.`;
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
      return;
    }
    const inbox = [toFix && `${toFix} to fix`, toReview && `${toReview} to review`].filter(Boolean).join(' · ');

    const actions = session
      ? session.nodes.filter((n) => !n.toolName.startsWith('__')).reduce((sum, n) => sum + (n.count ?? 1), 0)
      : 0;

    if (!session || actions === 0) {
      item.text = inbox ? `$(inbox) ${this._name} · ${inbox}` : `$(pulse) ${this._name}`;
      item.tooltip = inbox ? 'Requests waiting for your review. Click to open.' : `${this._name}: no agent activity yet. Click to open.`;
      return;
    }

    const plural = `${actions} action${actions === 1 ? '' : 's'}`;
    const anomaly = session.anomaly?.isAnomalous && session.anomaly.type !== 'stall' ? session.anomaly : null;

    if (anomaly) {
      item.text = `$(warning) ${this._name} · ${anomaly.title ?? 'anomaly'}`;
      item.tooltip = `${anomaly.description ?? anomaly.reason ?? 'Anomaly detected'}\nClick to open the TraceBack.`;
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.errorBackground');
    } else if (session.paused) {
      item.text = `$(debug-pause) ${this._name} · paused`;
      item.tooltip = 'The agent is paused at a breakpoint. Click to resume from the TraceBack.';
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
    } else if (session.awaitingInput && !session.stopped) {
      item.text = `$(bell) ${this._name} · waiting for you`;
      item.tooltip = `${session.awaitingInput}\nClick to open the TraceBack.`;
      item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
    } else if (!session.stopped) {
      item.text = `$(sync~spin) ${this._name} · working${inbox ? ` · ${inbox}` : ''}`;
      item.tooltip = `Agent working in ${session.label} (${plural}). Click to open.`;
    } else {
      item.text = inbox ? `$(inbox) ${this._name} · ${inbox}` : `$(check) ${this._name} · all reviewed`;
      item.tooltip = inbox ? 'Requests waiting for your review. Click to open.' : `Agent finished in ${session.label}. Nothing left to review.`;
      if (toFix) item.backgroundColor = new vscode.ThemeColor('statusBarItem.warningBackground');
    }
  }

  dispose(): void {
    this._item.dispose();
  }
}
