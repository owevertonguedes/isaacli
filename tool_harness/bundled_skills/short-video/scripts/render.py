#!/usr/bin/env python3
"""Turn a page animated with CSS into an MP4, one picture per frame.

    render.py page.html out.mp4            the video
    render.py page.html out.mp4 --check    one picture per scene, and what looks wrong

Every animation is paused and put at the time of the frame, so a slow machine
makes a slow render and never a video that stutters.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import pydeps  # noqa: E402

SIZE = """() => ['--width', '--height', '--length'].map(
  name => parseFloat(getComputedStyle(document.documentElement).getPropertyValue(name)))"""
SEEK = """ms => { for (const a of document.getAnimations()) { a.pause(); a.currentTime = ms; } }"""
# What a person would see at this moment: text not transparent and not clipped away.
SEEN = """([width, height]) => {
  const out = [], seen = [], all = [];
  for (const e of document.body.querySelectorAll('*')) {
    const own = [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    if (!own && !['IMG', 'VIDEO', 'SVG', 'CANVAS'].includes(e.tagName.toUpperCase())) continue;
    const name = (e.innerText || e.textContent || e.tagName).trim().replace(/\\s+/g, ' ').slice(0, 50);
    all.push(name);
    let shown = 1;
    for (let p = e; p; p = p.parentElement) {
      const s = getComputedStyle(p);
      const cut = /^inset\\(.*\\b100%/.test(s.clipPath) || s.overflowX === 'hidden' && p.clientWidth < 2;
      shown *= s.display === 'none' || s.visibility === 'hidden' || cut ? 0 : parseFloat(s.opacity);
    }
    if (shown < 0.15) continue;
    const range = document.createRange(); range.selectNodeContents(e);
    const r = own ? range.getBoundingClientRect() : e.getBoundingClientRect();
    seen.push(name);
    if (r.left < 0 || r.top < 0 || r.right > width || r.bottom > height) out.push(name);
  }
  return {seen, all, out};
}"""


def main():
    ask = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("page", type=Path)
    ask.add_argument("video", type=Path)
    ask.add_argument("--check", action="store_true")
    ask.add_argument("--fps", type=int, default=30)
    asked = ask.parse_args()
    if not asked.page.is_file():
        sys.exit(f"ERROR: {asked.page} does not exist")
    if not asked.check and not shutil.which("ffmpeg"):
        sys.exit("ERROR: ffmpeg is missing: sudo apt-get install -y ffmpeg")
    pydeps.activate()
    from playwright.sync_api import sync_playwright

    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(asked.page.resolve().as_uri())
        width, height, length = page.evaluate(SIZE)
        if not (width > 0 and height > 0 and length > 0):
            sys.exit("ERROR: :root needs --width, --height and --length")
        width, height = int(width), int(height)
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("document.fonts.ready.then(() => 1)")
        if asked.check:
            check(page, asked.video, width, height, length)
        else:
            render(page, asked, width, height, length)
        browser.close()


def check(page, video, width, height, length):
    empty, outside, hidden = [], {}, None
    # Four looks a second is enough to find a gap a person would notice.
    for quarter in range(1, int(length * 4)):
        at = quarter / 4
        page.evaluate(SEEK, at * 1000)
        found = page.evaluate(SEEN, [width, height])
        hidden = (set(found["all"]) if hidden is None else hidden) - set(found["seen"])
        if not found["seen"]:
            empty.append(at)
        for name in found["out"]:
            outside.setdefault(name, at)
    scenes = page.evaluate("""() => [...document.querySelectorAll('.scene')].map(e => {
        const s = getComputedStyle(e);
        return [parseFloat(s.getPropertyValue('--at')), parseFloat(s.getPropertyValue('--for'))]; })""")
    for number, (at, lasts) in enumerate(scenes, 1):
        # A value that is not a number comes back as None or as one unequal to itself.
        if at is None or lasts is None or at != at or lasts != lasts:
            print(f"PROBLEM: scene {number} needs --at and --for, both in seconds")
            continue
        page.evaluate(SEEK, (at + lasts * 0.75) * 1000)
        picture = video.with_name(f"{video.stem}-scene{number}.png")
        page.screenshot(path=str(picture))
        print(f"scene {number}, {at:g} s to {at + lasts:g} s: {picture}")
        if at + lasts > length + 0.01:
            print(f"PROBLEM: scene {number} ends after the {length:g} s of the video")
    for at in empty:
        print(f"PROBLEM: nothing on the screen at {at:g} s")
    for name, at in outside.items():
        print(f"PROBLEM: outside the screen at {at:g} s: {name}")
    for name in sorted(hidden or ()):
        print(f"PROBLEM: never on the screen, so its animation does not run: {name}. "
              "Is a unit missing, as in 0.8 instead of 0.8s?")
    if not scenes:
        print("PROBLEM: there is no element with the class `scene`")
    elif not empty and not outside and not hidden:
        print("No empty moment, no text outside the screen and none that never appears.")


def render(page, asked, width, height, length):
    frames = round(length * asked.fps)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg",
         "-framerate", str(asked.fps), "-i", "-", "-c:v", "libx264", "-crf", "18",
         "-vf", f"scale={width // 2 * 2}:{height // 2 * 2}", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(asked.video)], stdin=subprocess.PIPE)
    try:
        for frame in range(frames):
            page.evaluate(SEEK, frame * 1000 / asked.fps)
            encoder.stdin.write(page.screenshot(type="jpeg", quality=95))
            if frame % asked.fps == 0:
                print(f"{frame // asked.fps} of {length:g} s", flush=True)
    except BrokenPipeError:
        pass  # ffmpeg has already said why it stopped
    finally:
        encoder.stdin.close()
    if encoder.wait():
        sys.exit("ERROR: ffmpeg could not make the video")
    print(f"OK: {asked.video}, {length:g} s, {width}x{height}, {frames} frames")


if __name__ == "__main__":
    main()
