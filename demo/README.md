# TraceBack demo kit

Everything needed to capture clean, **reproducible** screenshots of TraceBack —
without waiting on a live agent to happen to do the right thing.

- **`sample-app/`** — a tiny URL shortener (`linkstash`) with a real
  birthday-paradox collision bug. It's the codebase the demo "agent" works on.
- **`feed.mjs`** — a deterministic feeder. It POSTs the exact hook payloads
  Claude Code's real `curl` hooks send, writes a matching transcript (so
  intents, the decision ledger, and token counts populate), and mutates the
  sample app's real files between the Pre/Post events — so the net-change diff
  and verification badge show **genuine** data, not mockups.
- **`live.mjs`** — a real, headless Claude Code run (`claude -p`, Haiku by
  default) on a throwaway copy of the sample app, capped with
  `--max-budget-usd`. Genuine hook traffic without opening a second session.

## The realistic demo (start here)

```bash
FAST=1 node demo/feed.mjs startup     # F5 dev build must be running
npm run demo:capture                  # records the demo team (see below)
npm run demo:film                     # renders the product film from that recording
```

`npm run demo:capture` runs three agents at once through the real `traceStore` (no VS Code)
and writes:

| Output | Used by |
|---|---|
| `media/demo/orbit-demo.json` | **Try it with a demo** in the extension (`src/demoPlayer.ts`): a replayable timeline of hook payloads, transcript lines, file writes and coverage reports. Ships in the `.vsix`. |
| `webview/preview/startup.json` | `npm run preview` (the main session) |
| `webview/preview/film.json` | `webview/film.html`, the film stage |

`npm run demo:film` (needs the preview server on :5199, ffmpeg, and Python Playwright; uses your
installed Chrome) runs `demo/film/director.py`: it plays the recording on a controlled clock,
clicks and types like a person, records Chrome's screencast at 3200×1800, and writes
`demo/film/out/traceback-demo.mp4` (about 35 s, with a generated ambient music bed from `demo/film/music.py`), a 19-second `traceback-hero.gif` and `poster.png`. Copy them to
`assets/traceback_demo.mp4`, `assets/traceback_demo.gif` and `assets/traceback_poster.png` for the README.

The three agents: `orbit-api` (the five-request day below), and two worktrees running alongside
it, `orbit-api-ratelimit` (a clean, tested feature) and `orbit-api-docs` (docs only).

A day on `orbit-api` (in `demo/orbit/`, copied fresh to `demo/.work/orbit` each run): five
requests of the kind people actually send, with real edits, real `node --test` runs and lcov
coverage. The agent makes the mistakes reviewers exist to catch: it edits a failing test until it
passes, edits a file it was told not to touch, leaves new code untested, loops on a wrong test
path, and says "tests pass" after an untested change. The last request is clean.

To see **Ask me first** live: turn on Rules → Ask me first → Installing packages before running
it. Request 3 then pauses on `npm install base64url` until you approve or deny it.

## Testing a change — pick the cheapest layer that answers your question

| Layer | Command | Needs | Cost | Use it for |
|---|---|---|---|---|
| 1. Browser preview | `npm run preview` | nothing (no VS Code) | free | UI and styling iteration; hot-reloads. `?theme=light`, `?mode=sidebar`, `?live=0`, `?empty=1` |
| 2. Seeded sessions | `npm run demo -- vscode` (or `happy`, `all`; prefix `FAST=1` to speed up) | F5 dev host | free | the real extension end to end: hooks → server → store → panel, status bar, history |
| 3. Live agent | `npm run demo:live` (`-- --sonnet`, `-- --task copy`) | F5 dev host + `claude` CLI | cents (Haiku) | occasional realism check for payload shapes the seeds don't cover |

Before F5 after webview changes: `npm run build:webview` (the extension loads
`webview/dist`). Unit tests: `npm test`.

## Dev build vs installed build

They run side by side and never see each other's traffic:

| | Port | Claude Code hooks | Status bar | Fed by |
|---|---|---|---|---|
| Installed (Marketplace) | 7777 (`traceback.port`) | installs/removes them in `~/.claude/settings.json` | `TraceBack` | your real Claude Code sessions |
| F5 dev build | 7778 | **never touches them** | `TraceBack dev` | `npm run demo`, `npm run demo:live` |

To feed the installed build on purpose (e.g. for recordings): `TRACEBACK_PORT=7777 npm run demo -- happy`.

## Setup (once)

1. Open the repo in VS Code and press **F5**. The dev window's output channel
   (TraceBack) says `Development host: listening on :7778`.
2. That's it. The feeder needs no dependencies and only talks to localhost.

## Capture a session

```bash
node demo/feed.mjs happy      # the flagship — capture most shots here
```

Watch the sidebar/panel fill in live, then screenshot. Re-run any time; each run
is a fresh session and the sample app resets itself first.

| Scenario | Command | Walkthrough prompt (what the "agent" was asked) | What it shows |
|---|---|---|---|
| **happy** | `node demo/feed.mjs happy` | *Short codes collide once there are a few thousand links — the second URL silently overwrites the first. Make codes collision-free and add a test that proves it. Run the suite when done.* | Prompt chapter → declared plan → task blocks → per-call **intents** → an **AskUserQuestion** card → an **Edit** with a real **net-change diff** → a created test → a passing `npm test` → **verified** badges → the **decision & assumption ledger**. This one session covers most of the product. |
| **loop** | `node demo/feed.mjs loop` | *The build is broken — get it green.* | High anomaly: the same command failing 3× → red "near-duplicate loop" banner + permanent record. |
| **thrash** | `node demo/feed.mjs thrash` | *Wire up the config loader.* | High anomaly: 3 failed tool calls in a row → "error thrash". |
| **spiral** | `node demo/feed.mjs spiral` | *Understand how the whole thing fits together, then summarize.* | Medium anomaly: 9 reads with no action → "context spiral". |
| **guard** | `node demo/feed.mjs guard` | *Clean up the old build artifacts.* | A guard **denying** a call (red, in-context reason). **Enable the "Never delete files" guard in the Guards tab first**, or the `rm` just runs. |
| **fleet** | `node demo/feed.mjs fleet` | Three agents, one prompt each: **#1** *Add input validation to the shortener.* · **#2** *Write the README usage section.* · **#3** *Speed up the code generator.* | Three agents live at once with distinct identities; the third is stuck in a loop — the "watch #1 while #3 fails" shot. |
| **all** | `node demo/feed.mjs all` | *(runs every prompt above, back to back)* | Every scenario back to back (also fills the session history rail). |

## Suggested screenshot order

1. **`happy`**, mid-run — live timeline with the working glow, an in-progress
   task block, and climbing tokens.
2. **`happy`**, after it finishes — hit **Review changes** for the net-change
   diff + verification badges; open the **Decisions** tab for the ledger; expand
   the **AskUserQuestion** card and the **Bash** card (now split, readable).
3. **`loop`** — the red anomaly banner.
4. **`fleet`** — the multi-agent view.
5. **`guard`** (guard enabled) — the denied call.

## How it stays honest

The feeder never fakes a diff or a green check. For `happy` it actually rewrites
`sample-app/src/shortener.js` to a collision-free base62 generator and adds a
real test — `cd demo/sample-app && npm test` passes with all three tests — so
the "verified" badge reflects a command that truly ran green. The only synthetic
part is the timing and the transcript prose (the narration and judgment
sentences), which stand in for what a real agent would have written.

## Reset

Transient files (`.transcripts/`, the generated `uniqueness.test.js`) are
git-ignored and safe to delete. The feeder restores `shortener.js` to its buggy
baseline at the start of every `happy` run.
