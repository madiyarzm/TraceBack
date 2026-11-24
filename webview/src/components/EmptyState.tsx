/**
 * Empty state: say what TraceBack is waiting for and how to start it — the
 * way VS Code's own welcome views do. One live indicator, nothing else moving.
 */
export default function EmptyState() {
  return (
    <div style={{
      height: '100%',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      padding: '0 24px',
      fontFamily: 'var(--tb-ui-font)',
    }}>
      <div className="tb-enter" style={{ maxWidth: 320, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--tb-text-muted)' }}>
          <span
            className="live-dot"
            style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--tb-green)', flexShrink: 0 }}
          />
          Listening for Claude Code
        </div>

        <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--tb-text)' }}>
          No agent activity yet
        </div>

        <p style={{ margin: 0, fontSize: 13, lineHeight: 1.55, color: 'var(--tb-text-muted)' }}>
          Run <code style={{
            fontFamily: 'var(--tb-mono-font)', fontSize: 12,
            padding: '1px 5px', borderRadius: 4,
            background: 'var(--tb-code-bg)', color: 'var(--tb-text)',
          }}>claude</code> in a terminal or start Claude Code in VS Code. Each prompt
          and every tool call shows up here as it happens.
        </p>
      </div>
    </div>
  );
}
