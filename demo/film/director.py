#!/usr/bin/env python3
"""
Director for the TraceBack product film (`npm run demo:film`).

Opens webview/film.html in your installed Chrome (headless), plays the
captured three-agent session, moves a drawn cursor, clicks and types like a
person, records Chrome's screencast frames at 2x, and encodes:

  demo/film/out/traceback-demo.mp4   ~60 s, 2560x1440, for X / YouTube
  demo/film/out/traceback-hero.gif   ~20 s cut, 1200 px wide, for the Marketplace README
  demo/film/out/poster.png           a still for the README / link previews

Needs: the preview server (`cd webview && npx vite --port 5199`), ffmpeg,
Python Playwright (uses system Chrome, no browser download).
"""
import asyncio
import base64
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5199") + "/film.html?s=2"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FRAMES = OUT / "frames"
# The stage is 1600x900 design pixels drawn at 2x, so frames are 3200x1800.
W, H, DPR = 3200, 1800, 1


async def main() -> None:
    shutil.rmtree(FRAMES, ignore_errors=True)
    FRAMES.mkdir(parents=True)
    frames: list[tuple[float, Path]] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True, args=[f"--window-size={W},{H}", "--hide-scrollbars"])
        page = await browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=DPR)
        await page.goto(URL)
        app = page.frame_locator("#app")
        frame = page.frame(url=lambda u: "preview.html" in u)
        await page.wait_for_timeout(1500)
        frame = frame or [f for f in page.frames if "preview.html" in f.url][0]

        cdp = await page.context.new_cdp_session(page)
        # Pin the device metrics: headless screencasts otherwise report a
        # smaller visible area than the viewport.
        await cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": W, "height": H, "deviceScaleFactor": DPR, "mobile": False, "screenWidth": W, "screenHeight": H})

        def on_frame(params: dict) -> None:
            path = FRAMES / f"{len(frames):05d}.jpg"
            path.write_bytes(base64.b64decode(params["data"]))
            frames.append((params["metadata"]["timestamp"], path))
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

        cdp.on("Page.screencastFrame", on_frame)

        stage = lambda js: page.evaluate(js)
        film = lambda js: frame.evaluate(js)

        async def caption(title: str = "", sub: str = "") -> None:
            await page.evaluate("([t, s]) => __stage.caption(t, s)", [title, sub])

        async def move_to(locator, ms: int = 750, dx: float = 0.5, dy: float = 0.5):
            # A target below the fold (the last request in the rail) is
            # scrolled into view first, as a person would.
            await locator.scroll_into_view_if_needed()
            await page.wait_for_timeout(200)
            box = await locator.bounding_box()
            x, y = box["x"] + box["width"] * dx, box["y"] + box["height"] * dy
            await page.evaluate("([x, y, ms]) => __stage.cursor(x, y, ms)", [x, y, ms])
            return x, y

        async def click(locator, ms: int = 750, dx: float = 0.5, dy: float = 0.5) -> None:
            x, y = await move_to(locator, ms, dx, dy)
            await page.wait_for_timeout(120)
            await page.evaluate("() => __stage.ripple()")
            await page.mouse.click(x, y)

        async def hold(ms: int) -> None:
            await page.wait_for_timeout(ms)

        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": W * DPR, "maxHeight": H * DPR, "everyNthFrame": 1})

        # ── 0. Title ─────────────────────────────────────────────────────────
        await stage("__stage.hideCursor(true)")
        await stage("__stage.card('TraceBack', 'The control panel for your coding agents.')")
        await hold(2600)
        await stage("__stage.card('')")
        await stage("__stage.hideCursor(false)")
        await hold(500)

        # ── 1. Three agents at once ──────────────────────────────────────────
        await caption("Three coding agents working at once.", "TraceBack follows every step of every agent, locally in VS Code.")
        await film("__film.run(0.95)")
        await film("__film.until(5.2)")
        await move_to(app.locator(".tb-rail").get_by_text("orbit-api-ratelimit").first, 900)
        await hold(900)

        # ── 2. A risky step waits for you ────────────────────────────────────
        await page.wait_for_function("() => document.getElementById('app').contentWindow.__film.holding()", timeout=30000)
        await caption("Risky steps wait for your OK.", "This agent wants to add a package. You decide.")
        await hold(900)
        await click(app.get_by_text("Wants to install base64url").first)
        await hold(700)
        await click(app.locator("textarea.tb-input"), 650, 0.3, 0.5)
        await page.keyboard.type("use the built-in Buffer", delay=55)
        await hold(400)
        await caption("Deny it with a note the agent reads.")
        await hold(700)
        await click(app.get_by_role("button", name="Deny with note"))
        await hold(900)

        # ── 3. What the summary hid ──────────────────────────────────────────
        await caption("Then review what each request really did.")
        await click(app.locator(".tb-rail").get_by_text("ok this is happening in prod").last, 900)
        await hold(1100)
        await caption("It made the tests pass by changing the test, not the code.", "TraceBack checks what happened, not what the agent says.")
        await move_to(app.locator(".tb-inspector .tb-code").first, 900)
        await stage("__stage.zoom(1.32, 78, 22)")
        await hold(3400)
        await stage("__stage.zoom(1)")
        await hold(700)
        await caption("Send it back with one click.")
        await click(app.get_by_role("button", name="Copy message for Claude"))
        await hold(1800)

        # ── 4. Loops, untested edits, claims ─────────────────────────────────
        await film("__film.untilMain(14.6)")
        await click(app.locator(".tb-rail").get_by_text("people are getting logged out").last, 900)
        await hold(900)
        await caption("Loops, untested edits, claims that don't hold up.")
        await move_to(app.get_by_text("Got stuck repeating the same step").first, 800)
        await hold(1600)
        await caption("Ten checks on every request.", "Tests re-run, new code executed, your limits respected, claims match.")
        await move_to(app.locator(".tb-checks").first, 900, 0.25, 0.3)
        await stage("__stage.zoom(1.28, 26, 62)")
        await hold(3000)
        await stage("__stage.zoom(1)")
        await hold(600)

        # ── 5. What's safe ───────────────────────────────────────────────────
        await film("__film.untilMain(17.9)")
        await click(app.locator(".tb-rail").get_by_text("add seatsUsed").last, 900)
        await hold(900)
        await caption("And what's safe to merge.")
        await hold(1200)
        await click(app.get_by_role("button", name="Mark reviewed"), 800)
        await hold(1700)
        await page.screenshot(path=str(OUT / "poster.png"))

        # ── End card ─────────────────────────────────────────────────────────
        await caption("")
        await stage("__stage.hideCursor(true)")
        await stage("__stage.card('TraceBack', 'Approve risky steps. Catch what the summary hides. Review every change down to the line.', 'Free on the VS Code Marketplace · runs locally')")
        await hold(4200)

        stopped_at = time.time()
        await cdp.send("Page.stopScreencast")
        await browser.close()

    first = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(frames[0][1])], capture_output=True, text=True).stdout.strip()
    if first != f"{W * DPR},{H * DPR}":
        sys.exit(f"frames are {first}, expected {W * DPR}x{H * DPR}; not encoding a distorted film")
    encode(frames, stopped_at)


def encode(frames: list[tuple[float, Path]], stopped_at: float) -> None:
    # Screencast frames arrive only when something changes: hold each one
    # until the next, then resample to a steady 30 fps.
    concat = OUT / "frames.txt"
    lines = []
    for i, (ts, path) in enumerate(frames):
        # The last frame (a static end card) is held until recording stopped.
        nxt = frames[i + 1][0] if i + 1 < len(frames) else min(stopped_at, ts + 10)
        lines.append(f"file '{path}'\nduration {max(nxt - ts, 1 / 120):.4f}")
    lines.append(f"file '{frames[-1][1]}'")
    concat.write_text("\n".join(lines))
    mp4 = OUT / "traceback-demo.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", "fps=30,scale=2560:1440:flags=lanczos,format=yuv420p",
         "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-movflags", "+faststart", str(mp4)])
    # Marketplace hero: the approval and the caught test edit, small and looping.
    gif = OUT / "traceback-hero.gif"
    palette = OUT / "palette.png"
    cut = ["-ss", "10", "-t", "21", "-i", str(mp4)]
    vf = "fps=15,scale=1200:-1:flags=lanczos"
    run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-vf", f"{vf},palettegen=stats_mode=diff", str(palette)])
    run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-i", str(palette),
         "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle", str(gif)])
    for f in (mp4, gif, OUT / "poster.png"):
        print(f"✓ {f.relative_to(HERE.parent.parent)}  {f.stat().st_size / 1e6:.1f} MB")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    asyncio.run(main())
