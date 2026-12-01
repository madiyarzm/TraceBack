import { useState } from 'react';
import { GuardsStateUI } from '../useSessionFeed';

/**
 * Rules for every agent, in the three ways a person in charge sets limits:
 * things that are never allowed, things that need their OK first, and what
 * must be true before an agent may say it's done. All enforced in the hook
 * path, before the agent's call runs.
 */
export default function RulesView({ guards, onSetGuard, onAddGuard, onRemoveGuard, onSetAskFirst, onSetVerifyGate }: {
  guards: GuardsStateUI;
  onSetGuard: (key: string, enabled: boolean) => void;
  onAddGuard: (pattern: string) => void;
  onRemoveGuard: (pattern: string) => void;
  onSetAskFirst: (key: string, enabled: boolean) => void;
  onSetVerifyGate: (enabled: boolean) => void;
}) {
  const [draft, setDraft] = useState('');
  return (
    <div className="tb-rules">
      <div style={{ fontSize: 18, fontWeight: 600, color: 'var(--tb-text)', letterSpacing: '-0.01em' }}>Rules</div>
      <div style={{ fontSize: 13, color: 'var(--tb-text-muted)', marginTop: 4, lineHeight: 1.55, maxWidth: 560 }}>
        Apply to every agent, checked before each step runs. They are guardrails against accidents, not a security sandbox.
      </div>

      <Group i={1} title="Ask me first" sub="The agent pauses at that step until you approve or deny it, here or from the notification.">
        {(guards.askFirst ?? []).map((r) => (
          <RuleRow key={r.key} label={r.label} description={r.description} on={r.enabled} onChange={(v) => onSetAskFirst(r.key, v)} />
        ))}
      </Group>

      <Group i={2} title="Before saying done" sub="Checked when an agent tries to finish.">
        <RuleRow label="Re-check changed code"
          description="If code changed after the last passing test, type check or build, the agent is sent back to run it and report the result."
          on={guards.verifyBeforeStop === true} onChange={onSetVerifyGate} />
      </Group>

      <Group i={3} title="Never allowed" sub="Blocked on the spot. The agent is told which rule stopped it.">
        {guards.builtins.map((g) => (
          <RuleRow key={g.key} label={g.label} description={g.description} on={g.enabled} onChange={(v) => onSetGuard(g.key, v)} />
        ))}
        {guards.custom.map((pattern) => (
          <div key={pattern} className="tb-rule">
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ fontSize: 13, color: 'var(--tb-text)', fontFamily: 'var(--tb-mono-font)' }}>/{pattern}/</div>
              <div style={{ fontSize: 12, color: 'var(--tb-text-dim)', marginTop: 2 }}>Custom pattern, matched against each step</div>
            </div>
            <button className="tb-btn is-danger" onClick={() => onRemoveGuard(pattern)}>Remove</button>
          </div>
        ))}
        <form style={{ display: 'flex', gap: 8, marginTop: 10 }} onSubmit={(e) => { e.preventDefault(); if (draft.trim()) { onAddGuard(draft.trim()); setDraft(''); } }}>
          <input className="tb-input" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Add a pattern, e.g. prod-db|DROP TABLE" style={{ flex: 1 }} />
          <button className="tb-btn" type="submit" disabled={!draft.trim()}>Add</button>
        </form>
      </Group>
    </div>
  );
}

function Group({ i, title, sub, children }: { i: number; title: string; sub: string; children: React.ReactNode }) {
  return (
    <section className="tb-rise" style={{ ['--i' as string]: i, marginTop: 30 }}>
      <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--tb-text)' }}>{title}</div>
      <div style={{ fontSize: 12.5, color: 'var(--tb-text-dim)', marginTop: 2, marginBottom: 8 }}>{sub}</div>
      <div style={{ borderTop: '1px solid var(--tb-border)' }}>{children}</div>
    </section>
  );
}

function RuleRow({ label, description, on, onChange }: { label: string; description: string; on: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="tb-rule">
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 13, color: 'var(--tb-text)' }}>{label}</div>
        <div style={{ fontSize: 12, color: 'var(--tb-text-dim)', marginTop: 2, lineHeight: 1.45 }}>{description}</div>
      </div>
      <input type="checkbox" className="tb-switch" checked={on} onChange={(e) => onChange(e.target.checked)} />
    </label>
  );
}
