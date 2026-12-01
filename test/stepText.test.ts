import { describe, expect, it } from 'vitest';
import { describeStep, describeSteps } from '../src/stepText';

const t = (name: string, input: Record<string, unknown> = {}) => {
  const s = describeStep(name, input);
  return `${s.verb} ${s.object}`.trim();
};

describe('describeStep: plain language, never raw tool ids', () => {
  it.each([
    ['Grep', { pattern: 'Math.random', path: '/p' }, 'Searched “Math.random”'],
    ['Grep', { pattern: 'TODO', glob: '*.ts' }, 'Searched “TODO” in *.ts'],
    ['Read', { file_path: '/p/src/billing/webhooks.js' }, 'Read webhooks.js'],
    ['Edit', { file_path: '/p/src/db.js' }, 'Edited db.js'],
    ['Bash', { command: 'npm test 2>&1 | tail -40', description: 'Run the test suite' }, 'Ran the test suite'],
    ['Bash', { command: 'npm test 2>&1 | tail -40' }, 'Ran the tests'],
    ['Bash', { command: 'git status --short' }, 'Checked git status'],
    ['Bash', { command: 'git log --oneline -5' }, 'Read git history'],
    ['Bash', { command: 'node -e "console.log(1)"' }, 'Ran a Node snippet'],
    ['Bash', { command: 'cd web && npm install zod' }, 'Installed zod'],
    ['Bash', { command: 'python3 - <<EOF\nprint(1)\nEOF' }, 'Ran a Python snippet'],
    ['mcp__docs__search', { query: 'birthday paradox collision probability' }, 'Searched docs “birthday paradox collision probability”'],
    ['mcp__claude_ai_Notion__notion-create-pages', { title: 'Plan' }, 'Created Notion pages “Plan”'],
    ['mcp__github__list_issues', { repo: 'a/b' }, 'Listed github issues “a/b”'],
    ['WebSearch', { query: 'stripe webhook retries' }, 'Searched the web “stripe webhook retries”'],
    ['AskUserQuestion', { questions: [{ question: 'Which strategy?' }] }, 'Asked you Which strategy?'],
  ])('%s %j → %s', (name, input, out) => expect(t(name, input)).toBe(out));
});

describe('describeSteps', () => {
  it('shares one verb when every step has it', () => {
    expect(describeSteps(['a.js', 'b.js', 'c.js', 'd.js'].map((f) => describeStep('Read', { file_path: `/p/${f}` }))))
      .toEqual({ verb: 'Read', object: 'a.js, b.js, c.js +1' });
  });
  it('reads as a sentence when verbs differ', () => {
    expect(describeSteps([describeStep('Bash', { command: 'git status' }), describeStep('Bash', { command: 'git log' })]))
      .toEqual({ verb: '', object: 'Checked git status, read git history' });
  });
});
