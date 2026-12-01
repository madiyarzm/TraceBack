import vscode from '../vscodeApi';

/**
 * Empty state: say what TraceBack is waiting for and how to start it — the
 * way VS Code's own welcome views do — and offer the demo, so the first
 * minute shows what TraceBack is for instead of an empty panel.
 */
export default function EmptyState() {
  return (
    <div style={{
      height: '100%',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      padding: '0 24px',
      fontFamily: 'var(--tb-ui-font)',
    }}>
      <div className="tb-enter" style={{ maxWidth: 340, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--tb-text-muted)' }}>
          <span
            className="live-dot"
            style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--tb-green)', flexShrink: 0 }}
          />
          Listening for Claude Code
        </div>

        <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--tb-text)' }}>
          Nothing to review yet
        </div>

        <p style={{ margin: 0, fontSize: 13, lineHeight: 1.55, color: 'var(--tb-text-muted)' }}>
          Run <code style={{
            fontFamily: 'var(--tb-mono-font)', fontSize: 12,
            padding: '1px 5px', borderRadius: 4,
            background: 'var(--tb-code-bg)', color: 'var(--tb-text)',
          }}>claude</code> in a terminal or start Claude Code in VS Code. Each prompt
          becomes a request you can review: a verdict, what needs your OK, and every change down to the line.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
          <button className="tb-btn is-primary" style={{ height: 32, justifyContent: 'center' }}
            onClick={() => vscode.postMessage({ type: 'try_demo' })}>
            Try it with a demo
          </button>
          <span style={{ fontSize: 12, color: 'var(--tb-text-dim)', lineHeight: 1.5 }}>
            Three agents work on a small startup API for about a minute. One will ask for your OK.
          </span>
        </div>
      </div>
    </div>
  );
}
