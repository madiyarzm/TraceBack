/**
 * Prompt text cleanup. Pure (no vscode import) so the webview bundles it too.
 *
 * Claude Code's UserPromptSubmit `prompt` is not always what the user typed:
 *  - the VS Code extension prefixes IDE context blocks
 *    (`<ide_opened_file>…</ide_opened_file>`, `<ide_selection>…</ide_selection>`),
 *  - pasted text can arrive wrapped in `<pasted_content id="…">…</pasted_content>`,
 *  - the harness injects non-user turns as "prompts" (background task
 *    notifications, subagent hand-backs, `!` bash-mode output).
 * Shown verbatim, the boilerplate eats every truncated label and the injected
 * turns become fake chapters. parsePrompt separates them.
 */

export interface PromptFileRef {
  path:   string;
  /** "12-40" when the IDE context was a selection. */
  lines?: string;
}

export type PromptSegment =
  | { type: 'text';   text: string }
  | { type: 'pasted'; text: string; lines: number };

export interface ParsedPrompt {
  /** 'system' = injected by the harness, not typed by the user. */
  kind:     'user' | 'system';
  /** Clean one-string form: IDE blocks removed, pasted blocks as placeholders. */
  text:     string;
  /** Typed text and pasted blocks in order — for inline chips. */
  segments: PromptSegment[];
  /** Files the IDE attached as context (opened file / selection). */
  files:    PromptFileRef[];
  /** Short human description for system turns. */
  systemLabel?: string;
}

const IDE_BLOCK = /<(ide_[a-z_]+)>([\s\S]*?)<\/\1>/g;
const PASTED    = /<pasted_content\b[^>]*>([\s\S]*?)<\/pasted_content\b[^>]*>/g;
const SYSTEM_TAGS = [
  'task-notification', 'agent-message', 'bash-input', 'bash-stdout', 'bash-stderr',
  'local-command-stdout', 'local-command-stderr', 'command-name', 'command-message',
  'system-reminder',
];

function tagText(raw: string, tag: string): string | undefined {
  const m = raw.match(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`));
  return m ? m[1].trim() : undefined;
}

function systemLabelFor(tag: string, raw: string): string {
  switch (tag) {
    case 'task-notification': {
      const summary = tagText(raw, 'summary');
      const status  = tagText(raw, 'status');
      return summary ?? `Background task ${status ?? 'finished'}`;
    }
    case 'agent-message':  return 'Subagent report returned';
    case 'bash-input':     return `Shell: ${tagText(raw, 'bash-input') ?? ''}`.trim();
    case 'bash-stdout':
    case 'bash-stderr':    return 'Shell output';
    case 'command-name':
    case 'command-message': return `Command ${tagText(raw, 'command-name') ?? ''}`.trim();
    default:               return 'System message';
  }
}

function fileRefFrom(tag: string, body: string): PromptFileRef | null {
  if (tag === 'ide_opened_file') {
    const m = body.match(/opened the file (.+?) in the IDE/);
    return m ? { path: m[1] } : null;
  }
  if (tag === 'ide_selection') {
    const m = body.match(/selected the lines (\d+) to (\d+) from (.+?):/);
    return m ? { path: m[3], lines: `${m[1]}-${m[2]}` } : null;
  }
  return null;
}

export function parsePrompt(raw: string): ParsedPrompt {
  const files: PromptFileRef[] = [];
  let rest = (raw ?? '').replace(IDE_BLOCK, (_m, tag: string, body: string) => {
    const ref = fileRefFrom(tag, body);
    if (ref && !files.some((f) => f.path === ref.path && f.lines === ref.lines)) files.push(ref);
    return '';
  });

  const lead = rest.trimStart().match(/^<([a-z][a-z_-]*)/);
  if (lead && SYSTEM_TAGS.includes(lead[1])) {
    const label = systemLabelFor(lead[1], rest);
    return { kind: 'system', text: label, segments: [{ type: 'text', text: label }], files, systemLabel: label };
  }

  const segments: PromptSegment[] = [];
  let last = 0;
  rest = rest.replace(/\r\n/g, '\n');
  for (const m of rest.matchAll(PASTED)) {
    const before = rest.slice(last, m.index).trim();
    if (before) segments.push({ type: 'text', text: before });
    const body = m[1].replace(/^\n+|\s+$/g, '');
    segments.push({ type: 'pasted', text: body, lines: body ? body.split('\n').length : 0 });
    last = (m.index ?? 0) + m[0].length;
  }
  const tail = rest.slice(last).trim();
  if (tail) segments.push({ type: 'text', text: tail });

  const text = segments
    .map((s) => s.type === 'text' ? s.text : `[pasted · ${s.lines} line${s.lines === 1 ? '' : 's'}]`)
    .join('\n\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  return { kind: 'user', text, segments, files };
}

/** Clean one-line-able text for labels (system turns yield their label). */
export function cleanPromptText(raw: string): string {
  return parsePrompt(raw).text;
}

/**
 * A session's title is what the user asked for — the way Claude Code's
 * /resume list, Cursor, ChatGPT and agent dashboards label runs. First real
 * user prompt (not a system turn or /command), first line, cut on a word.
 */
export function sessionTitle(
  nodes: { toolName: string; detail?: string; label: string }[],
  max = 72,
): string | null {
  for (const n of nodes) {
    if (n.toolName !== '__prompt__') continue;
    const p = parsePrompt(n.detail ?? n.label);
    if (p.kind !== 'user') continue;
    const firstText = p.segments.find((s) => s.type === 'text')?.text.trim() ?? '';
    if (firstText.startsWith('/')) continue;
    let line = firstText.split('\n').map((l) => l.trim()).find(Boolean) ?? '';
    if (!line) {
      const paste = p.segments.find((s) => s.type === 'pasted');
      if (paste && paste.type === 'pasted') return `Pasted text (${paste.lines} lines)`;
      continue;
    }
    line = line.replace(/\s+/g, ' ');
    if (line.length <= max) return line;
    const cut = line.slice(0, max);
    const space = cut.lastIndexOf(' ');
    return `${(space > max * 0.6 ? cut.slice(0, space) : cut).replace(/[\s,.;:—-]+$/, '')}…`;
  }
  return null;
}

/** Short, stable handle for a session — like a git short SHA. */
export function shortId(id: string): string {
  return id.replace(/[^a-zA-Z0-9]/g, '').slice(0, 6).toLowerCase();
}
