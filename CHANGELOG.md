# Changelog

## 0.7.1

### Fixed
- **No more "hook failed" noise when TraceBack isn't running.** With VS Code closed (or TraceBack disabled), Claude Code showed `PreToolUse:Bash hook failed` and `PostToolUse:Bash hook failed` on every tool call, because TraceBack's hook couldn't reach it. The hook now exits quietly when nothing is listening. Existing hooks are updated the next time TraceBack starts.

### Changed
- Sessions started by automated tools (`WEAVE_PROMPT_INITIATOR=automation`, e.g. Weave Checks reviews) are left alone: not recorded, nudged, held for approval or paused. Never-allowed rules still apply.

## 0.7.0

**A control panel for the person in charge of the agents.** You direct and verify; the agents do the work. TraceBack now tells you, per request and per agent, whether the work can be trusted, and lets you step in.

### New
- **One verdict per request**: Looks good, Worth a check, Needs fixing, Answered, or Working. Requests and agents in the sidebar show it at a glance, with counts of earlier requests still to fix or review.
- **Two-pane review**: the request, what needs your OK, checks, decisions and changes on the left; whatever you pick (a finding, a file's edits, a step's output) on the right, with **Open in editor** landing on the exact line.
- **Checks**: about ten things TraceBack verified for every request, shown even when they pass: tests ran after the last change, new code actually ran, tests pass at the end, tests weren't weakened, your limits were respected, the summary matches what happened, no loops, nothing half-done, no new packages, nothing deleted, no clash with other agents.
- **Needs your OK, in plain words**: "Made the tests pass by changing a test, not the code", "Edited db.js, which you said not to touch", "decodeCursor() was never tested", "Got stuck repeating the same step". Each comes with the code and a ready **message for Claude** to paste back.
- **Ask me first** (Rules): installing packages, pushing, migrations, deleting files. The agent pauses at that step until you approve or deny it (with a note it reads), from the panel, the sidebar, or a VS Code notification. Works across every agent at once.
- **Revert changes**: undo exactly what one request changed, after a confirmation. Anything changed since is skipped; Cmd+Z brings it back.
- **Decided without asking you**: the decisions the agent made on its own during the request.
- **Mark reviewed**, and real token use per request (read and written) from the transcript.
- **Try it with a demo**: one click in the empty panel plays three agents working on a small startup API, inside VS Code, with no terminal or setup. The install step really waits for your approval; deny it and the agent takes another path.
- **Inbox in the status bar**: "2 need your OK · 1 to fix · 3 to review", and one notification when a request finishes needing attention.
- **Keyboard**: `j`/`k` requests, `↑`/`↓` findings, `o` open at the line, `c` copy the message, `a`/`d` approve or deny, `r` reviewed, `?` for the list.
- **Developers**: `npm run demo:capture` records the demo with real edits, test runs and coverage; `npm run demo:film` renders the product video; `npm run eval` now also audits every report over your own past sessions.

### Changed
- Rules replace Guards: Ask me first, Before saying done (re-check changed code), and Never allowed.
- Steps read as plain sentences ("Searched “invoice.paid”", "Ran the test suite") instead of tool ids.
- The agent's own reply is no longer repeated; it is only checked against what happened.

### Fixed
- Two different edits in a row to the same file were merged, and the second edit disappeared from review and checks.
- "Outside the project" warnings judged by the folder a session started in, not the repository: most were false. Reading many files to answer a question, and several edits to one file, are no longer called loops.
- A file checked only by a build or lint is no longer called "tested"; config and docs files no longer show "not tested".
- A package install you denied is no longer reported as added.
- Node's spec test reporter (`ℹ fail 1`) is now read correctly.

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
