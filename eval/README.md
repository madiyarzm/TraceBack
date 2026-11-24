# TraceBack evals: intent and task attribution

Two TraceBack features infer something the agent never states directly:

| Feature | What the user sees | Inferred from | Code |
|---|---|---|---|
| **Intent** | the "why" line under an action ("Let me read the generator before changing anything.") | the assistant text written right before the tool call, read from the Claude Code transcript | `src/tokenReader.ts` → `extractIntentForTool`, `src/traceStore.ts` → `_attachIntent` |
| **Task** | which plan task an action is filed under | the plan item marked `in_progress` (TodoWrite / TaskCreate / TaskUpdate) when the action ran | `src/traceStore.ts` → `buildNodes` (`objective`) |

These evals check both against **ground truth taken from Claude Code's own transcript**, which records the exact text and plan-tool calls in order, independently of the hook stream TraceBack listens to.

## How to run

```bash
npm test        # includes the golden suite (test/inference.golden.test.ts), runs in CI
npm run eval    # real-session eval over your local data → eval/results/latest.md
```

`npm run eval` options (environment variables):

| Variable | Default | Use |
|---|---|---|
| `TB_ARCHIVE_DIR` | the installed build's archive (`…/globalStorage/madiyarzhunussov.traceback-ai/sessions`) | point at `…/sessions-dev` to grade what the **F5 dev build captured live** (e.g. after `npm run demo:live`) |

The report is gitignored: it quotes your prompts and agent text.

## What each eval does

### 1. Golden suite: `test/inference.golden.test.ts` (deterministic, in CI)
Tiny synthetic transcripts with hand-labeled expectations, one per behavior that matters or has broken before:

- each call gets the sentence written right before it
- **parallel calls**: only the group's first call carries the sentence, even when results arrive out of order
- **turn boundary**: the previous answer's closing summary never becomes the next prompt's first intent
- **large tool results**: image reads (base64 screenshots) don't push the sentence out of the read window
- reaction openers ("Perfect! …") are stripped, subagent (sidechain) lines are ignored
- tasks: actions go to the `in_progress` task; nothing in progress means **no task**, not the last finished one; TaskCreate/TaskUpdate with conversation-wide ids (`#18`)

### 2. Real-session eval: `eval/realSessions.eval.ts`
For every archived session whose transcript still exists in `~/.claude/projects` (Claude Code deletes transcripts after about 30 days):

1. **Reference**: `buildReference()` walks the transcript and computes, per tool call, the true intent (same rule TraceBack uses: the directly preceding text block, run through `meaningfulIntent`) and the true task.
2. **Current code**: `replay()` feeds the transcript through the real `traceStore` as hook events: PreToolUse for every call in a message, then PostToolUse in result order, growing the transcript file step by step as a live session does.
3. **Installed build**: what the archive actually recorded live, aligned to the reference by tool name and identical input.
4. **Scoring**: `score()` classifies every non-plan action.

## Metrics

| Metric | Definition |
|---|---|
| intent recall | correct ÷ actions whose reference has an intent |
| intent precision | correct ÷ actions where TraceBack showed an intent |
| task accuracy | (correct + correctly none) ÷ actions |

Failure classes in the report:

| Class | Meaning | Typical cause |
|---|---|---|
| `intent:missed` | the agent explained the call, TraceBack showed nothing | wrong card matched, text outside the read window |
| `intent:shifted` | showed a neighboring call's sentence | position counting drifted |
| `intent:spurious` | showed a sentence where none applies | text crossed a turn boundary |
| `task:stale` | filed under a task that was no longer in progress | objective not cleared after completion |
| `task:missed` / `task:wrong` | missing or different task | plan replay or id parsing |
| `siblingGap` (info) | no reason shown because a sibling in the same burst carries it | by design: one sentence per burst |

### 3. Signals audit: `eval/signals.eval.ts`
Runs every review signal (`src/signals.ts`) over each prompt of every archived session, using the closing message from the transcript when it still exists. Signals have no ground-truth labels, so the report (`eval/results/signals.md`) lists every fired signal with its evidence and a checkbox: read them and tick the real "worth a look" ones; precision = ticked ÷ total. Each false positive found this way becomes a golden test in `test/signals.test.ts` ("audit regressions").

2026-11-24 audit: 120 prompts, 14 with signals, 0 high-severity false positives after fixes for heredoc text, node-path tool invocations, rule-specific suppressions (`# noqa: E402`), multi-line installs, and build-output deletions.

### 4. Decisions audit: `eval/decisions.eval.ts`
Runs the decision/assumption miner (`decisionsFromTranscript`) over the full text of every local transcript and lists what it keeps (`eval/results/decisions.md`) for ticking. 2026-11-24: the old miner's archive held 146 items, about 20% real (sampled 25); the new rules keep 6 items across 17 transcripts, all real decisions made while working. Recall is low by nature — agents rarely phrase decisions with explicit markers — which is why decisions live in the folded Notes section and signals carry the review.

## Results log

| Date | Data | Intent recall | Intent precision | Task accuracy | Notes |
|---|---|---|---|---|---|
| 2026-11-24 | 6 real sessions, 1,010 actions | 70.3% (installed v0.3.1, live) | 86.7% | 100% | no session used a task plan, so task accuracy is uninformative |
| 2026-11-24 | same, current code before fixes | 93.6% | 95.5% | 100% | 16 missed (parallel calls), 11 spurious (turn bleed) |
| 2026-11-24 | same, after fixes | **100%** | **100%** | 100% | fixed: parallel-call matching, turn boundary, adaptive read window, stale task |

## Known limits

- **Replay timing is ideal.** The replay writes each assistant message fully before its PostToolUse hooks fire. Live, a hook can fire before Claude Code flushes the transcript. To measure live capture, run the dev build (F5), generate sessions (`npm run demo:live`), then `TB_ARCHIVE_DIR=…/sessions-dev npm run eval`.
- **Task ground truth needs plans.** If the agent never marks a task `in_progress`, every action is correctly unattributed and the metric says nothing. The golden suite covers the plan logic; the real-session table reports how many tasks were never marked in progress.
- **Recent sessions contain no plan tools at all.** As of Claude Code 2.1.3xx, none of the six real sessions used TodoWrite/TaskCreate, so task grouping falls back to phase grouping in practice.
