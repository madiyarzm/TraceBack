import { describe, expect, it } from 'vitest';
import { cleanPromptText, parsePrompt, sessionTitle, shortId } from '../src/promptText';
import { computeChapters } from '../webview/src/chapters';
import type { TimelineNode } from '../webview/src/components/TimelineCard';

const IDE = '<ide_opened_file>The user opened the file /Users/me/app/pipeline/relevance.py in the IDE. This may or may not be related to the current task.</ide_opened_file>';

describe('parsePrompt', () => {
  it('strips the VS Code IDE prefix and keeps the file as context', () => {
    const p = parsePrompt(`${IDE}\nwhy do we do keyword filter -> embedding?`);
    expect(p.kind).toBe('user');
    expect(p.text).toBe('why do we do keyword filter -> embedding?');
    expect(p.files).toEqual([{ path: '/Users/me/app/pipeline/relevance.py' }]);
  });

  it('extracts selections with their line range', () => {
    const sel = '<ide_selection>The user selected the lines 12 to 40 from /a/b.ts:\nconst x = 1;\n\nThis may or may not be related to the current task.</ide_selection>';
    const p = parsePrompt(`${sel}\nrefactor this`);
    expect(p.text).toBe('refactor this');
    expect(p.files).toEqual([{ path: '/a/b.ts', lines: '12-40' }]);
  });

  it('turns pasted blocks into segments and a short placeholder', () => {
    const p = parsePrompt('polish these\n\n<pasted_content id="25d1">\nline one\nline two\n</pasted_content id="25d1">\n\nthanks');
    expect(p.segments.map((s) => s.type)).toEqual(['text', 'pasted', 'text']);
    expect(p.segments[1]).toMatchObject({ type: 'pasted', lines: 2, text: 'line one\nline two' });
    expect(p.text).toBe('polish these\n\n[pasted · 2 lines]\n\nthanks');
  });

  it('classifies background-task notifications as system turns', () => {
    const raw = '<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n<summary>Background command "Wait for re-runs" completed (exit code 0)</summary>\n</task-notification>';
    const p = parsePrompt(raw);
    expect(p.kind).toBe('system');
    expect(p.systemLabel).toBe('Background command "Wait for re-runs" completed (exit code 0)');
  });

  it('classifies subagent hand-backs as system turns, even after IDE context', () => {
    expect(parsePrompt(`${IDE}\n<agent-message from="abc">report…</agent-message>`).kind).toBe('system');
  });

  it('leaves plain CLI prompts untouched', () => {
    expect(cleanPromptText('  fix the <div> alignment  ')).toBe('fix the <div> alignment');
  });
});

describe('computeChapters with IDE prompts', () => {
  const node = (id: string, toolName: string, detail?: string, ts = 0): TimelineNode =>
    ({ id, toolName, status: 'success', label: detail ?? toolName, detail, count: 1, timestamp: ts });

  it('titles chapters with the typed text and skips system turns', () => {
    const chapters = computeChapters([
      node('p1', '__prompt__', `${IDE}\nadd a test`, 1),
      node('a1', 'Read', undefined, 2),
      node('p2', '__prompt__', '<task-notification><summary>done</summary></task-notification>', 3),
      node('a2', 'Edit', undefined, 4),
    ]);
    expect(chapters).toHaveLength(1);
    expect(chapters[0].text).toBe('add a test');
    expect(chapters[0].prompt?.files[0].path).toContain('relevance.py');
    expect(chapters[0].actionCount).toBe(2);
  });
});

describe('sessionTitle / shortId', () => {
  const p = (detail: string) => ({ toolName: '__prompt__', label: detail, detail });

  it('titles a session by its first real user prompt, without IDE context', () => {
    expect(sessionTitle([
      p('<task-notification><summary>x</summary></task-notification>'),
      p('/clear'),
      p(`${IDE}\nMake short codes collision-free\nand add a test`),
    ])).toBe('Make short codes collision-free');
  });

  it('cuts long titles on a word boundary', () => {
    const t = sessionTitle([p('okay so the dashboard loads slowly when there are many projects and I think it is the query')], 40)!;
    expect(t.endsWith('…')).toBe(true);
    expect(t.length).toBeLessThanOrEqual(41);
    expect(t).not.toMatch(/\s…$/);
  });

  it('falls back to the paste size when the prompt is only pasted text', () => {
    expect(sessionTitle([p('<pasted_content id="a">\na\nb\nc\n</pasted_content id="a">')])).toBe('Pasted text (3 lines)');
  });

  it('returns null when there is no user prompt', () => {
    expect(sessionTitle([{ toolName: 'Read', label: 'x' }])).toBeNull();
  });

  it('shortId is a stable 6-char handle', () => {
    expect(shortId('839F2C1A-0000-4000-8000-000000000000')).toBe('839f2c');
  });
});
