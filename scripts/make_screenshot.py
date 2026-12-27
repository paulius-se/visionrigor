"""Take the screenshot of the review page for the README, from the synthetic demo only.

    pip install -e ".[embeddings]" playwright==1.60.0
    python -m playwright install chromium-headless-shell
    python scripts/make_screenshot.py docs/assets/review-demo.png

Draws the demo dataset in a temporary folder, audits it, opens the real page in a new headless
browser without a profile, and judges the first images with the keyboard, as a user would. The
judgements come from the list of planted problems. Look at the new picture, then put its checksum
into APPROVED_PICTURES in scripts/check_privacy.py.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from visionrigor import annotations as an
from visionrigor.cli import main as visionrigor

WIDTH, HEIGHT, SCALE = 1180, 905, 1.5


def screenshot(page_file: Path, planted: dict[str, dict]) -> bytes:
    with sync_playwright() as play:
        browser = play.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=SCALE, color_scheme="light", locale="en-US", timezone_id="UTC")
        page.goto(page_file.as_uri())
        page.get_by_label("Scores").check()
        for position in range(2):
            card = page.locator("article").nth(position)
            truth = planted[card.locator("a").inner_text()]
            page.keyboard.press(str(an.LABELS.index(truth["annotation"]) + 1))
            if truth["corrected_class"]:
                card.get_by_label("Correct class").fill(truth["corrected_class"])
            if truth["issue"]:
                card.get_by_label("Kind of issue").select_option(truth["issue"])
            page.keyboard.press("Escape")
        page.keyboard.press("k")
        page.keyboard.press("j")  # scroll to the second image, to show a finished judgement
        page.evaluate("document.activeElement.blur()")
        data = page.screenshot()
        browser.close()
    return data


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    output = Path(sys.argv[1]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)  # so that no real path gets into the page
        if visionrigor(["demo", "demo_data"]) or visionrigor(["audit", "demo_data/train", "--output", "results/demo"]):
            return 1
        with open("demo_data/planted.csv", newline="", encoding="utf-8-sig") as handle:
            planted = {row["image_path"]: row for row in csv.DictReader(handle)}
        data = screenshot(Path("results/demo/review.html").resolve(), planted)
        os.chdir(output.parent)
    # New pixels only, so no metadata. 256 colours keep the file small.
    Image.open(io.BytesIO(data)).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(output, optimize=True)
    print(f"{output.name}: {output.stat().st_size} bytes, sha256 {hashlib.sha256(output.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
