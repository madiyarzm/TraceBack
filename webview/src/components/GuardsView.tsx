import { useState } from 'react';
import { BuiltinGuardUI, GuardsStateUI } from '../useSessionFeed';


/**
 * Guards: policy rules checked against every tool call BEFORE it runs. A
 * match denies the call and tells the agent why. Lives in its own view (top
 * bar → Guards) rather than beside every session.
 */
export default function GuardsView({ guards, onSetGuard, onAddGuard, onRemoveGuard }: {
  guards:        GuardsStateUI;
  onSetGuard:    (key: string, enabled: boolean) => void;
  onAddGuard:    (pattern: string) => void;
  onRemoveGuard: (pattern: string) => void;
}) {
  const [draft, setDraft] = useState('');
  const [adding, setAdding] = useState(false);

  function submit() {
    const p = draft.trim();
    if (!p) return;
    onAddGuard(p);
    setDraft('');
    setAdding(false);
  }

  return (
    <div style={{ padding: '10px 12px 20px' }}>
      <SectionLabel>Built-in</SectionLabel>
      {guards.builtins.map((g) => (
        <BuiltinRow key={g.key} guard={g} onToggle={(v) => onSetGuard(g.key, v)} />
      ))}
      {guards.builtins.length === 0 && (
        <div style={{ fontSize: 11.5, color: 'var(--tb-text-dim)', padding: '4px 2px 8px' }}>
          Loading guards…
        </div>
      )}

      <div style={{ marginTop: 14 }}>
        <SectionLabel>Custom</SectionLabel>
        {guards.custom.map((pattern) => (
          <div key={pattern} style={{
            display: 'flex', alignItems: 'center', gap: 8,
            border: '1px solid var(--tb-border)',
            borderRadius: 5,
            padding: '6px 9px',
            marginBottom: 6,
            background: 'var(--tb-surface)',
          }}>
            <span style={{
              flex: 1, minWidth: 0,
              fontSize: 11.5,
              fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
              color: 'var(--tb-blue)',
              overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
            }}>
              /{pattern}/
            </span>
            <button
              title="Delete this rule"
              onClick={() => onRemoveGuard(pattern)}
              style={{
                background: 'none',
                border: '1px solid var(--tb-border)',
                borderRadius: 3,
                color: 'var(--tb-text-muted)',
                fontSize: 11, padding: '1px 7px',
                cursor: 'pointer', flexShrink: 0,
              }}
            >
              ✕
            </button>
          </div>
        ))}

        {adding ? (
          <div style={{ display: 'flex', gap: 6 }}>
            <input
              autoFocus
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') submit();
                if (e.key === 'Escape') { setAdding(false); setDraft(''); }
              }}
              placeholder="regex, e.g. curl.*prod"
              style={{
                flex: 1, minWidth: 0,
                background: 'var(--tb-surface)',
                border: '1px solid var(--tb-border-2)',
                borderRadius: 3,
                color: 'var(--tb-text)',
                fontSize: 11.5,
                fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
                padding: '4px 8px',
                outline: 'none',
              }}
            />
            <button
              onClick={submit}
              disabled={!draft.trim()}
              style={{
                background: 'rgba(88,166,255,0.1)',
                border: '1px solid rgba(88,166,255,0.4)',
                borderRadius: 3,
                color: 'var(--tb-blue)',
                fontSize: 11, fontWeight: 600,
                padding: '0 10px',
                cursor: draft.trim() ? 'pointer' : 'not-allowed',
              }}
            >
              add
            </button>
          </div>
        ) : (
          <button
            onClick={() => setAdding(true)}
            style={{
              width: '100%',
              background: 'transparent',
              border: '1px dashed var(--tb-border-2)',
              borderRadius: 5,
              color: 'var(--tb-text-muted)',
              fontSize: 11.5, fontFamily: 'var(--tb-ui-font)',
              padding: '7px 0',
              cursor: 'pointer',
            }}
          >
            + Add custom rule
          </button>
        )}
      </div>

      <div style={{
        marginTop: 12,
        fontSize: 10.5, lineHeight: 1.5,
        color: 'var(--tb-text-dim)',
      }}>
        A matching call is auto-denied before it runs; the rule name is sent
        back to the agent as context. Custom rules are regexes matched against
        the full tool call (name + arguments).
      </div>
    </div>
  );
}

function BuiltinRow({ guard, onToggle }: {
  guard: BuiltinGuardUI; onToggle: (enabled: boolean) => void;
}) {
  return (
    <div style={{
      display: 'flex', alignItems: 'flex-start', gap: 10,
      border: '1px solid var(--tb-border)',
      borderRadius: 5,
      padding: '8px 10px',
      marginBottom: 6,
      background: 'var(--tb-surface)',
    }}>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--tb-text)' }}>
          {guard.label}
        </div>
        <div style={{ fontSize: 10.5, color: 'var(--tb-text-muted)', marginTop: 2, lineHeight: 1.4 }}>
          {guard.description}
        </div>
      </div>
      <Toggle checked={guard.enabled} onChange={onToggle} />
    </div>
  );
}

function Toggle({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <div
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      style={{
        width: 28, height: 16,
        borderRadius: 8,
        background: checked ? 'var(--tb-green)' : 'var(--tb-surface-2)',
        border: `1px solid ${checked ? 'var(--tb-green)' : 'var(--tb-border-2)'}`,
        position: 'relative',
        cursor: 'pointer',
        flexShrink: 0,
        marginTop: 2,
        transition: 'background 0.15s, border-color 0.15s',
      }}
    >
      <span style={{
        position: 'absolute',
        top: 1, left: checked ? 13 : 1,
        width: 12, height: 12,
        borderRadius: '50%',
        background: checked ? '#0d1117' : 'var(--tb-text-muted)',
        transition: 'left 0.15s',
      }} />
    </div>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div style={{
      fontSize: 11.5, fontWeight: 600,
      color: 'var(--tb-text-muted)',
      padding: '2px 0 7px',
    }}>{children}</div>
  );
}
