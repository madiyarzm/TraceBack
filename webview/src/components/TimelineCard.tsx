import { memo, useState } from 'react';
import DiffViewer from './DiffViewer';
import { parseToolPayload, formatBytes, summarizeOutput, copyText, isExpectedStumble } from '../payloadParser';
import { AlertIcon, CheckIcon, CopyIcon, FileIcon, ListChecksIcon, PencilIcon } from './Icons';
import Collapse from './Collapse';
import { parsePrompt } from '../../../src/promptText';
import { formatShellCommand } from '../shellFormat';
import { describeStep, describeSteps, StepText } from '../../../src/stepText';

export type NodeStatus = 'pending' | 'success' | 'error' | 'thinking';

export interface TimelineBatchItem {
  label:       string;
  detail?:     string;
  status:      NodeStatus;
  durationMs?: number;
  toolInput?:  Record<string, unknown>;
  intent?:     string;
  testsRan?:   { file: string; imports: string[] }[];
}

export interface TimelineNode {
  id:          string;
  toolName:    string;
  status:      NodeStatus;
  label:       string;
  count:       number;
  detail?:     string;
  toolInput?:  Record<string, unknown>;
  eventIds?:   string[];
  timestamp:   number;
  durationMs?: number;
  isBatch?:    boolean;
  batchItems?: TimelineBatchItem[];
  /** In-progress plan item this call ran under. */
  objective?:  string;
  /** TodoWrite call — rendered as a quiet "plan updated" divider. */
  isPlanUpdate?: boolean;
  /** Why the agent made this call — first sentence of the assistant text
   *  preceding it in the transcript. Optional everywhere; may arrive late. */
  intent?:     string;
  /** Test runs only: test files executed and what each imports. */
  testsRan?:   { file: string; imports: string[] }[];
}

export const STATUS_COLOR: Record<NodeStatus, string> = {
  pending:  '#d29922',
  thinking: '#58a6ff',
  success:  '#3fb950',
  error:    '#f85149',
};

export function formatDuration(ms?: number): string | null {
  if (ms === undefined || ms <= 0) return null;
  if (ms < 1000)   return `${ms}ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
  const m = Math.floor(ms / 60_000);
  const s = Math.round((ms % 60_000) / 1000);
  return `${m}m ${s}s`;
}

interface Props {
  node:     TimelineNode;
  expanded: boolean;
  /** True when this card's events are implicated in the current anomaly. */
  flagged?: boolean;
  /** Set when this card was part of a PAST anomaly — permanent evidence tag. */
  historyReason?: string;
  /** Legacy flag from the old dotted timeline; every card is bare now. */
  bare?: boolean;
  onToggle: (id: string) => void;
}

function TimelineCard({ node, expanded, flagged, historyReason, onToggle }: Props) {
  // User prompts render as a distinct "speech" block — the conversation's
  // structure (prompt → actions → prompt) is what makes exports shareable.
  if (node.toolName === '__prompt__') {
    const text = parsePrompt(node.detail ?? node.label).text;
    return (
      <div
        className="tb-row"
        onClick={() => onToggle(node.id)}
        style={{
          margin: '6px 0 4px',
          padding: '7px 12px',
          borderRadius: 6,
          cursor: 'pointer',
          fontFamily: 'var(--tb-ui-font)',
        }}
      >
        <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--tb-blue)', marginBottom: 2 }}>You</div>
        <div style={{
          fontSize: 12.5, lineHeight: 1.5,
          color: 'var(--tb-text)',
          ...(expanded ? { whiteSpace: 'pre-wrap', wordBreak: 'break-word' } : {
            overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
          }),
        }}>
          {text}
        </div>
      </div>
    );
  }

  // TodoWrite rows render as a quiet "plan updated" divider — a full card here
  // would be noise.
  if (node.isPlanUpdate) {
    const input = node.toolInput ?? {};
    let text = 'Plan updated';
    if (node.toolName === 'TaskCreate' && typeof input.subject === 'string') {
      text = `Task added: ${input.subject}`;
    } else if (node.toolName === 'TaskUpdate') {
      text = typeof input.status === 'string'
        ? `Task ${String(input.status).replace('_', ' ')}`
        : 'Task updated';
    } else if (Array.isArray(input.todos)) {
      const n = (input.todos as unknown[]).length;
      text = `Plan updated: ${n} task${n === 1 ? '' : 's'}`;
    }
    return (
      <div style={{
        display: 'flex', alignItems: 'center', gap: 7,
        padding: '2px 10px',
        color: 'var(--tb-text-dim)',
        fontSize: 11, fontFamily: 'var(--tb-ui-font)',
        userSelect: 'none',
      }}>
        <ListChecksIcon size={11} />
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{text}</span>
      </div>
    );
  }

  if (node.toolName === '__thinking__') {
    return (
      <div style={{ padding: '0 10px', color: 'var(--tb-line)', fontSize: 11, letterSpacing: 3, userSelect: 'none' }}>
        · · ·
      </div>
    );
  }

  // An expected stumble (Read on a directory) keeps its explanation but loses
  // the red: the agent recovers by itself, so alarm styling would cry wolf.
  const stumble  = node.status === 'error' && isExpectedStumble(node);
  const isError  = node.status === 'error' && !stumble;
  const duration = formatDuration(node.durationMs);
  const text     = stepTextOf(node);

  return (
    <div>
      {historyReason && (
        <div className="tb-step-hang" style={{
          display: 'flex', alignItems: 'center', gap: 6, paddingTop: 4,
          color: flagged ? 'var(--tb-red)' : 'var(--tb-amber)', fontSize: 12,
        }}>
          <AlertIcon size={11} />
          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{historyReason}</span>
        </div>
      )}

      <div
        className={`tb-step${isError ? ' is-error' : ''}${expanded ? ' is-open' : ''}`}
        onClick={() => onToggle(node.id)}
        title={node.toolName}
      >
        <span className="lead">
          {node.status === 'pending' ? <span className="tb-spinner" />
            : isError ? <span style={{ color: 'var(--tb-red)', fontSize: 11, lineHeight: 1 }}>✕</span>
            : null}
        </span>
        <span className="verb">{text.verb}</span>
        <span className="label" style={text.mono ? { fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)', fontSize: 12 } : undefined}>
          {text.object || (node.isBatch ? `${node.count} steps` : '')}
        </span>
        <span className="meta">
          {node.count > 1 && <span>×{node.count}</span>}
          {duration && (
            <span style={{ color: (node.durationMs ?? 0) > 10_000 ? 'var(--tb-amber)' : undefined }}>{duration}</span>
          )}
        </span>
      </div>

      {/* Intent: why the agent made this call. Never clamped — the stated
          reason is the trace's most valuable line. */}
      {node.intent && !node.isBatch && (
        <div className="tb-step-hang" style={{
          margin: '-3px 0 4px',
          fontSize: 12.5, lineHeight: 1.45,
          color: 'var(--tb-text-muted)',
          overflowWrap: 'anywhere',
        }}>
          {node.intent}
        </div>
      )}

      <Collapse open={expanded}>
        <div
          className="tb-step-hang"
          style={{ paddingTop: 6, paddingBottom: 12, display: 'flex', flexDirection: 'column', gap: 8 }}
        >
          {node.isBatch && node.batchItems && (
            <div>
              {node.batchItems.map((item, i) => (
                <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '2px 0' }}>
                  <span style={{
                    width: 5, height: 5, borderRadius: '50%',
                    background: item.status === 'error' ? 'var(--tb-red)' : 'var(--tb-line)', flexShrink: 0,
                  }} />
                  <span style={{
                    fontSize: 12.5, color: 'var(--tb-text)', flex: 1, minWidth: 0,
                    overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                  }}>{item.label}</span>
                  {formatDuration(item.durationMs) && (
                    <span style={{ fontSize: 12, color: 'var(--tb-text-dim)' }}>{formatDuration(item.durationMs)}</span>
                  )}
                </div>
              ))}
            </div>
          )}

          <CuratedBody node={node} />
        </div>
      </Collapse>
    </div>
  );
}

/** What the row says: "Searched “invoice.paid”", "Read webhooks.js, plans.js +2". */
export function stepTextOf(node: TimelineNode): StepText {
  if (node.isBatch && node.batchItems?.length) {
    const d = describeSteps(node.batchItems.map((b) => describeStep(node.toolName, b.toolInput ?? {})));
    return d.verb ? d : { verb: '', object: d.object };
  }
  if (node.toolInput && Object.keys(node.toolInput).length) return describeStep(node.toolName, node.toolInput);
  const fallback = describeStep(node.toolName, {});
  return { verb: fallback.verb, object: node.label && node.label !== node.toolName ? node.label : fallback.object };
}

/**
 * Curated expanded view: a deterministic parser (payloadParser.ts) classifies
 * the call, and each category gets a purpose-built panel instead of a raw
 * JSON/log dump. The unedited payload stays one click away in the raw panel.
 */
function CuratedBody({ node }: { node: TimelineNode }) {
  const [showRaw, setShowRaw] = useState(false);
  const parsed  = parseToolPayload(node.toolName, node.toolInput, node.detail);
  const isError = node.status === 'error' && !isExpectedStumble(node);
  const hasRaw  = !!node.detail || !!(node.toolInput && Object.keys(node.toolInput).length);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      {/* ── Bash: command trace + exit pill, logs masked ── */}
      {parsed.kind === 'bash' && parsed.command && (
        <div style={{
          display: 'flex', alignItems: 'flex-start', gap: 8,
          background: 'var(--tb-code-bg)',
          border: '1px solid var(--tb-border)',
          borderRadius: 4, padding: '6px 10px',
        }}>
          {/* Compound one-liners are split at top-level &&/||/|/; so each stage
              reads on its own line instead of a break-all wall of characters. */}
          <code style={{
            fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
            fontSize: 12, color: 'var(--tb-text)',
            flex: 1, minWidth: 0,
            display: 'block',
            whiteSpace: 'pre-wrap',
            overflowWrap: 'anywhere',
          }}>
            {formatShellCommand(parsed.command).map((line, i) => (
              <div key={i} style={{ paddingLeft: i === 0 ? 0 : 14 }}>
                {i === 0 && <span style={{ color: 'var(--tb-text-muted)', userSelect: 'none' }}>$ </span>}
                {line}
              </div>
            ))}
          </code>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
            <CopyBtn getText={() => parsed.command ?? ''} title="copy command" />
            <Pill color={isError ? '#f85149' : '#3fb950'}>
              {isError ? 'failed' : 'exit 0'}
            </Pill>
          </div>
        </div>
      )}

      {/* ── AskUserQuestion: the question(s) asked + the option picked ── */}
      {parsed.kind === 'askuser' && parsed.questions && parsed.questions.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {parsed.questions.map((q, qi) => (
            <div key={qi} style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                {q.header && (
                  <span style={{
                    fontSize: 11, fontWeight: 600,
                    color: 'var(--tb-text-dim)', background: 'var(--tb-surface-2)',
                    border: '1px solid var(--tb-border)', borderRadius: 3, padding: '1px 5px',
                  }}>{q.header}</span>
                )}
                <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--tb-text)' }}>{q.question}</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                {q.options.map((opt, oi) => {
                  const picked = q.chosen === opt;
                  return (
                    <div key={oi} style={{
                      display: 'flex', alignItems: 'baseline', gap: 6,
                      fontSize: 11.5, lineHeight: 1.4,
                      color: picked ? 'var(--tb-green)' : 'var(--tb-text-muted)',
                      fontWeight: picked ? 600 : 400,
                    }}>
                      <span style={{ flexShrink: 0, userSelect: 'none', width: 10 }}>{picked ? '✓' : '·'}</span>
                      <span>{opt}</span>
                    </div>
                  );
                })}
                {/* User typed a custom answer ("Other") that isn't in the option list. */}
                {q.chosen && !q.options.includes(q.chosen) && (
                  <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, fontSize: 11.5, lineHeight: 1.4, color: 'var(--tb-green)', fontWeight: 600 }}>
                    <span style={{ flexShrink: 0, userSelect: 'none', width: 10 }}>✓</span>
                    <span>{q.chosen}</span>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* ── Outcome: deterministic one-line "what happened" ── */}
      {(() => {
        // Raw status here, not the display flag: a benign stumble still needs
        // its "path is a directory" explanation, just without the red paint.
        const outcome = summarizeOutput(node.detail, node.status === 'error', node);
        if (!outcome) return null;
        return (
          <div style={{
            display: 'flex', alignItems: 'baseline', gap: 6,
            fontSize: 11.5, lineHeight: 1.45,
            color: isError ? '#ffa198' : 'var(--tb-text)',
            wordBreak: 'break-word',
          }}>
            <span style={{ color: 'var(--tb-text-dim)', flexShrink: 0, userSelect: 'none' }}>→</span>
            <span>{outcome}</span>
          </div>
        );
      })()}

      {/* ── File read: path + size metrics, contents masked ── */}
      {parsed.kind === 'file-read' && (
        <FileRow icon={<FileIcon size={11} />} path={parsed.filePath} verb="read"
                 lines={parsed.lines} bytes={parsed.bytes} />
      )}

      {/* ── File write/edit: metrics + the diff (the curated view for mods) ── */}
      {parsed.kind === 'file-write' && (
        <>
          {renderDiff(node) ?? (
            <FileRow icon={<PencilIcon size={11} />} path={parsed.filePath} verb="written"
                     lines={parsed.lines} bytes={parsed.bytes} />
          )}
        </>
      )}

      {/* ── Web: query / domain chips ── */}
      {parsed.kind === 'web' && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {parsed.query  && <Chip>⌕ {parsed.query}</Chip>}
          {parsed.domain && <Chip>↗ {parsed.domain}</Chip>}
          {!parsed.query && !parsed.domain && parsed.url && <Chip>↗ {parsed.url}</Chip>}
        </div>
      )}

      {parsed.kind === 'generic' && !hasRaw && (
        <span style={{ fontSize: 11.5, color: 'var(--tb-text-dim)' }}>
          no recorded input/output for this step
        </span>
      )}

      {/* ── Raw panel fallback ── */}
      {hasRaw && (
        <div>
          <div style={{ display: 'flex', gap: 5 }}>
            <button
              className="tb-btn"
              aria-pressed={showRaw}
              onClick={() => setShowRaw((v) => !v)}
              style={{ height: 24, padding: '0 8px', fontSize: 11.5, marginLeft: -8 }}
            >
              {showRaw ? 'Hide raw output' : 'Raw output'}
            </button>
            <CopyBtn getText={() => rawText(node)} title="copy raw input/output" label="Copy" />
          </div>

          <Collapse open={showRaw}>
            <pre style={{
              margin: '6px 0 0',
              background: 'var(--tb-code-bg)',
              border: '1px solid var(--tb-border)',
              borderRadius: 4,
              padding: 8,
              fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
              fontSize: 11,
              lineHeight: 1.5,
              color: 'var(--tb-text-muted)',
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-word',
              maxHeight: 144,
              overflowY: 'auto',
            }}>
              {rawText(node)}
            </pre>
          </Collapse>
        </div>
      )}
    </div>
  );
}

function rawText(node: TimelineNode): string {
  let out = '';
  if (node.toolInput && Object.keys(node.toolInput).length > 0) {
    out += `── arguments ──\n${JSON.stringify(node.toolInput, null, 2)}\n\n`;
  }
  if (node.detail) out += `── output ──\n${node.detail}`;
  return out;
}

/** Small copy button with transient ✓ feedback. */
function CopyBtn({ getText, title, label }: {
  getText: () => string; title: string; label?: string;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      title={title}
      onClick={async (e) => {
        e.stopPropagation();
        if (await copyText(getText())) {
          setCopied(true);
          setTimeout(() => setCopied(false), 1200);
        }
      }}
      className="tb-btn"
      style={{
        height: 24, padding: '0 8px', fontSize: 11.5,
        color: copied ? 'var(--tb-green)' : undefined,
        flexShrink: 0,
      }}
    >
      {copied
        ? <CheckIcon size={10} />
        : <>{label ? <>{label}</> : null}<CopyIcon size={10} /></>}
    </button>
  );
}

function renderDiff(node: TimelineNode) {
  const input = node.toolInput;
  if (!input) return null;
  const filePath = (input.file_path ?? input.path) as string | undefined;

  if (node.toolName === 'Edit' &&
      typeof input.old_string === 'string' && typeof input.new_string === 'string') {
    return <DiffViewer oldText={input.old_string} newText={input.new_string} filePath={filePath} />;
  }
  if ((node.toolName === 'Write' || node.toolName === 'FileWrite' || node.toolName === 'NotebookEdit') &&
      typeof input.content === 'string') {
    return <DiffViewer oldText="" newText={input.content} filePath={filePath} />;
  }
  if (node.toolName === 'MultiEdit' && Array.isArray(input.edits)) {
    const edits = input.edits as { old_string?: string; new_string?: string }[];
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {edits.map((e, i) => (
          <DiffViewer key={i} oldText={e.old_string ?? ''} newText={e.new_string ?? ''}
                      filePath={i === 0 ? filePath : undefined} />
        ))}
      </div>
    );
  }
  return null;
}

function FileRow({ icon, path, verb, lines, bytes }: {
  icon: React.ReactNode; path?: string; verb: string; lines?: number; bytes?: number;
}) {
  const metrics = [
    lines !== undefined ? `${lines} lines` : null,
    formatBytes(bytes),
  ].filter(Boolean).join(' · ');

  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 7,
      background: 'var(--tb-surface-2)',
      border: '1px solid var(--tb-border)',
      borderRadius: 4, padding: '5px 10px',
    }}>
      <span style={{ flexShrink: 0, display: 'flex', color: 'var(--tb-text-muted)' }}>{icon}</span>
      <span style={{
        fontSize: 11.5,
        fontFamily: 'var(--tb-mono-font, ui-monospace, monospace)',
        color: 'var(--tb-text)',
        flex: 1, minWidth: 0,
        overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
        direction: 'rtl', textAlign: 'left',
      }}>
        {path ? '\u200E' + path + '\u200E' : 'unknown file'}
      </span>
      {metrics && (
        <span style={{ fontSize: 10.5, color: 'var(--tb-text-muted)', flexShrink: 0 }}>
          {metrics} {verb}
        </span>
      )}
    </div>
  );
}

function Pill({ color, children }: { color: string; children: React.ReactNode }) {
  return (
    <span style={{
      flexShrink: 0,
      fontSize: 10, fontWeight: 600,
      color,
      background: `${color}18`,
      border: `1px solid ${color}40`,
      borderRadius: 3,
      padding: '1px 6px',
      lineHeight: '14px',
    }}>
      {children}
    </span>
  );
}

function Chip({ children }: { children: React.ReactNode }) {
  return (
    <span style={{
      fontSize: 11,
      color: 'var(--tb-text)',
      background: 'var(--tb-surface-2)',
      border: '1px solid var(--tb-border)',
      borderRadius: 10,
      padding: '2px 9px',
      maxWidth: '100%',
      overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
    }}>
      {children}
    </span>
  );
}

export default memo(TimelineCard);
