# Changelog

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
