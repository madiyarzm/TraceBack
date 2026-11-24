# Changelog

## 0.6.0

### New
- **Copy as PR description** (Export → PR description): what was asked, every changed file with how it was checked, what's worth a reviewer's look, and which checks ran — written from what the agent actually ran, not from its summary.
- **Line-level verification from coverage**: if your test run writes a coverage report (`coverage/coverage-final.json`, `lcov.info`, or coverage.py's `coverage.json`), changed files show how many of the edited lines actually ran — "tested · 19/23 edited lines ran" — or warn "tests ran, edited lines never executed". No setup beyond the report your tests already write.

### Changed
- **Decisions are now precise instead of noisy.** Only sentences the agent writes while working (followed by a tool call), in its own voice, with an action ("I'll use…", "Rather than copy them, I'll move…") count. Explanations in final answers, quoted phrases and "I'll wait for…" chatter no longer appear. On real transcripts precision went from about 20% to all kept items being real decisions; there are fewer of them, and they stay in the folded Notes section.
- Removed the last of the old Matrix-themed code.

## 0.5.0

**Review what your agent did, in about 20 seconds.** Each prompt now opens as a review instead of a timeline.

### New
- **Verdict line** per prompt: files changed, how many were tested after their last edit, and how many things are worth a look.
- **Worth a look**: deterministic findings, each linked to the step that shows it:
  - says "tests pass" / "it works" while changed code was never checked after the last edit, or the last check failed
  - weakened checks: skipped or isolated tests, blanket lint/type suppressions, removed assertions, snapshot updates, `|| true`, `--no-verify`
  - tests or build left failing at the end; failures that were fixed along the way
  - unfinished markers (TODO, "not implemented"), special-casing the test environment
  - new dependencies, CI/config changes, deleted files, discarded uncommitted changes
  - changes to files the prompt said not to touch; another agent editing the same file
- **Changes**: this prompt's files with real verification: "tested by store.test.ts", "tests ran, none import it", "lint only", "not checked since edit". Failures hidden by a pipe (`npm test | tail`) are read from the printed summary.
- **Verify before done** (opt-in, `traceback.verifyBeforeStop`): if Claude tries to finish with unchecked or failing code, it is sent back to run the checks and report.
- **Review changes works in History**: the net change of each turn is saved with the session.

### Changed
- Steps (the timeline) are open while the agent runs and fold away when it finishes. Decisions moved to a folded Notes section. Guards moved to its own view in the top bar; the right-hand panel is gone.
- `traceback.promptNudge` (default `narration`): TraceBack no longer asks Claude for a todo list on every substantial prompt, only for a one-sentence "what I'm about to do" before each tool call. Set `plan` for the old behavior or `off` for nothing.
- Results of parallel tool calls are matched to the right step.

## 0.4.0

**Works properly with Claude Code in VS Code, stays out of your way, and looks native.**

### Fixed
- Prompts from the Claude Code VS Code extension no longer show IDE boilerplate (`<ide_opened_file>…`) or get cut off. The opened file appears as a small chip; pasted text collapses into a "Pasted text · N lines" chip.
- Background-task notices and subagent hand-backs no longer appear as fake prompts.
- Intent ("why" lines under actions): parallel tool calls now get their sentence, the previous answer no longer leaks into the next prompt, and screenshot-heavy runs no longer lose the sentence. On real sessions, intent recall went from 70% to 100%.
- Actions are no longer filed under a task that was already completed.

### Changed
- The Action Map no longer opens by itself. A status-bar item shows what the agent is doing; click it to open the map. New setting `traceback.autoOpen` (`never` by default, or `onAnomaly`, `firstSession`, `everySession`); it always opens beside your editor without taking focus. `traceback.autoOpenMap` is deprecated.
- New look that follows your VS Code theme (light themes work), with a single top bar for all actions, a cleaner step list, smooth expand/collapse, and files grouped by folder.
- Sessions are titled by what you asked instead of agent codenames.
- The F5 development build runs side by side with the installed extension (port 7778) and never touches your Claude Code hooks.

### For contributors
- `npm run preview` (browser preview with sample sessions), `npm run demo` (seeded sessions), `npm run demo:live` (real headless Haiku run), `npm run eval` (intent/task accuracy against your own transcripts). See `demo/README.md` and `eval/README.md`.
