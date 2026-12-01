#!/usr/bin/env python3
"""
Director for the TraceBack product film (`npm run demo:film`).

Opens webview/film.html in your installed Chrome (headless), plays the
captured three-agent session, moves a camera and a drawn cursor, clicks and
types like a person, records Chrome's screencast, and encodes:

  demo/film/out/traceback-demo.mp4   ~35 s, 2560x1440, with an ambient music bed, for X / YouTube
  demo/film/out/traceback-hero.gif   ~20 s silent cut, 1200 px wide, for the Marketplace README
  demo/film/out/poster.png           a still for the README / link previews

Needs: the preview server (`cd webview && npx vite --port 5199`), ffmpeg,
Python Playwright (uses system Chrome, no browser download), numpy + scipy.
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
W, H, SCALE = 3200, 1800, 2


class Director:
    def __init__(self, page, frame):
        self.page, self.frame = page, frame
        self.app = page.frame_locator("#app")
        self.rail = self.app.locator(".tb-rail")

    async def film(self, js: str):
        return await self.frame.evaluate(js)

    async def caption(self, title: str = "", sub: str = "") -> None:
        await self.page.evaluate("([t, s]) => __stage.caption(t, s)", [title, sub])

    async def hold(self, ms: int) -> None:
        await self.page.wait_for_timeout(ms)

    async def local(self, locator, dx: float = 0.5, dy: float = 0.5) -> tuple[float, float]:
        """A point on the element in app (iframe) pixels, which the camera doesn't change."""
        await locator.scroll_into_view_if_needed()
        r = await locator.evaluate("e => { const b = e.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; }")
        return r[0] + r[2] * dx, r[1] + r[3] * dy

    async def camera(self, locator=None, k: float = 1.0, ms: int = 800, dx: float = 0.5, dy: float = 0.5) -> None:
        if locator is None:
            await self.page.evaluate("([ms]) => __stage.camera(null, 0, 1, ms)", [ms])
        else:
            x, y = await self.local(locator, dx, dy)
            await self.page.evaluate("([x, y, k, ms]) => __stage.camera(x, y, k, ms)", [x, y, k, ms])
        await self.hold(ms + 40)

    async def move_to(self, locator, ms: int = 420, dx: float = 0.5, dy: float = 0.5) -> tuple[float, float]:
        x, y = await self.local(locator, dx, dy)
        sx, sy = await self.page.evaluate("([x, y]) => __stage.screen(x, y)", [x, y])
        await self.page.evaluate("([x, y, ms]) => __stage.cursor(x, y, ms)", [sx, sy, ms])
        return sx, sy

    async def click(self, locator, ms: int = 420, dx: float = 0.5, dy: float = 0.5) -> None:
        sx, sy = await self.move_to(locator, ms, dx, dy)
        await self.hold(70)
        await self.page.evaluate("() => __stage.ripple()")
        await self.page.mouse.click(sx * SCALE, sy * SCALE)

    async def scenes(self) -> None:
        app, rail = self.app, self.rail

        # 1. Three agents, already working (no title card)
        await self.film("__film.run(1.7)")
        await self.camera(rail, 1.22, 1400, 0.9, 0.22)
        await self.caption("Three coding agents. One of you.")
        await self.film("__film.until(4.0)")

        # 2. A risky step waits for you
        await self.page.wait_for_function("() => document.getElementById('app').contentWindow.__film.holding()", timeout=30000)
        await self.camera(app.locator(".tb-inspector"), 1.32, 750, 0.5, 0.22)
        await self.caption("Risky steps wait for your OK.")
        await self.click(app.locator("textarea.tb-input"), 480, 0.25, 0.5)
        await self.page.keyboard.type("use the built-in Buffer", delay=32)
        await self.caption("Deny it with a note the agent reads.")
        await self.hold(250)
        await self.click(app.get_by_role("button", name="Deny with note"), 380)
        await self.hold(650)

        # 3. What the summary hid
        await self.camera(None, 1, 650)
        await self.click(rail.get_by_text("ok this is happening in prod").last, 480)
        await self.hold(350)
        await self.camera(app.locator(".tb-inspector .tb-code").first, 1.62, 900, 0.42, 0.5)
        await self.caption("Caught: it edited the test, not the code.")
        await self.hold(2300)
        copy = app.get_by_role("button", name="Copy message for Claude")
        await self.camera(copy, 1.4, 650, 1.6, 0.5)
        await self.click(copy, 380)
        await self.caption("Sent back in one click.")
        await self.hold(1300)

        # 4. Loops, untested edits, claims
        await self.film("__film.untilMain(14.6)")
        await self.camera(None, 1, 600)
        await self.click(rail.get_by_text("people are getting logged out").last, 480)
        await self.hold(300)
        await self.camera(app.get_by_text("Got stuck repeating the same step").first, 1.45, 850, 0.6, 1.4)
        await self.caption("Loops. Untested edits. Claims that don't hold up.")
        await self.hold(2100)
        await self.camera(app.locator(".tb-checks").first, 1.38, 900, 0.5, 0.5)
        await self.caption("Ten checks on every request.")
        await self.hold(1900)

        # 5. What's safe
        await self.film("__film.untilMain(17.9)")
        await self.camera(None, 1, 600)
        await self.click(rail.get_by_text("add seatsUsed").last, 480)
        await self.hold(300)
        await self.camera(app.locator(".tb-verdict-line").first, 1.5, 850, 0.3, 0.5)
        await self.caption("And what's safe to merge.")
        await self.hold(1500)
        await self.click(app.get_by_role("button", name="Mark reviewed"), 420)
        await self.hold(900)
        await self.page.screenshot(path=str(OUT / "poster.png"))
        await self.camera(None, 1, 1000)
        await self.caption("TraceBack 0.7", "Free in VS Code · runs locally")
        await self.hold(2400)


async def record() -> tuple[list[tuple[float, Path]], float]:
    shutil.rmtree(FRAMES, ignore_errors=True)
    FRAMES.mkdir(parents=True)
    frames: list[tuple[float, Path]] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True, args=[f"--window-size={W},{H}", "--hide-scrollbars"])
        page = await browser.new_page(viewport={"width": W, "height": H})
        await page.goto(URL)
        await page.wait_for_timeout(1500)
        frame = [f for f in page.frames if "preview.html" in f.url][0]
        cdp = await page.context.new_cdp_session(page)
        # Pin the device metrics: headless screencasts otherwise report a smaller area.
        await cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": W, "height": H, "deviceScaleFactor": 1, "mobile": False, "screenWidth": W, "screenHeight": H})

        def on_frame(params: dict) -> None:
            path = FRAMES / f"{len(frames):05d}.jpg"
            path.write_bytes(base64.b64decode(params["data"]))
            frames.append((params["metadata"]["timestamp"], path))
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
        try:
            await Director(page, frame).scenes()
        except Exception:
            await page.screenshot(path=str(OUT / "failed.png"))
            print(f"✗ a scene failed; see {OUT / 'failed.png'}")
            raise
        stopped_at = time.time()
        await cdp.send("Page.stopScreencast")
        await browser.close()
    return frames, stopped_at


def encode(frames: list[tuple[float, Path]], stopped_at: float) -> None:
    # Screencast frames arrive only when something changes: hold each one
    # until the next (the last until recording stopped), then resample to 30 fps.
    concat = OUT / "frames.txt"
    lines = []
    for i, (ts, path) in enumerate(frames):
        nxt = frames[i + 1][0] if i + 1 < len(frames) else min(stopped_at, ts + 10)
        lines.append(f"file '{path}'\nduration {max(nxt - ts, 1 / 120):.4f}")
    lines.append(f"file '{frames[-1][1]}'")
    concat.write_text("\n".join(lines))
    silent = OUT / "video.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", "fps=30,scale=2560:1440:flags=lanczos,format=yuv420p",
         "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-movflags", "+faststart", str(silent)])
    # A calm ambient bed (music.py), normalized well below speech level.
    seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(silent)],
                                   capture_output=True, text=True).stdout)
    music = OUT / "music.wav"
    run([sys.executable, str(HERE / "music.py"), str(music), f"{seconds:.2f}"])
    mp4 = OUT / "traceback-demo.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(music),
         "-filter:a", "loudnorm=I=-22:TP=-2:LRA=7", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-shortest", "-movflags", "+faststart", str(mp4)])
    # Marketplace hero: silent, small, looping.
    gif, palette = OUT / "traceback-hero.gif", OUT / "palette.png"
    cut = ["-ss", "2", "-t", "19", "-i", str(silent)]
    vf = "fps=12,scale=1080:-1:flags=lanczos"
    run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-vf", f"{vf},palettegen=stats_mode=diff", str(palette)])
    run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-i", str(palette),
         "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle", str(gif)])
    for f in (mp4, gif, OUT / "poster.png"):
        print(f"✓ {f.relative_to(HERE.parent.parent)}  {f.stat().st_size / 1e6:.1f} MB")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, stopped_at = asyncio.run(record())
    first = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(frames[0][1])], capture_output=True, text=True).stdout.strip()
    if first != f"{W},{H}":
        sys.exit(f"frames are {first}, expected {W}x{H}; not encoding a distorted film")
    encode(frames, stopped_at)


if __name__ == "__main__":
    main()
