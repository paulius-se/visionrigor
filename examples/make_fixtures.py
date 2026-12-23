"""Draw a tiny synthetic dataset to try the tool without any real images.

Writes examples/fixtures/shapes (4 classes x 5 images) and examples/fixtures/misc.
One image is mislabeled on purpose: shapes/square/005.png shows a triangle.
These drawings only demonstrate that the pipeline works. They say nothing about
accuracy on real photographs.
"""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUTPUT = Path(__file__).resolve().parent / "fixtures"
COLORS = ["crimson", "royalblue", "seagreen", "darkorange", "purple"]


def polygon(kind: str, x: float, y: float, r: float) -> list[tuple[float, float]]:
    corners = {"square": 4, "triangle": 3, "star": 10}[kind]
    start = math.pi / 4 if kind == "square" else -math.pi / 2
    points = []
    for i in range(corners):
        radius = r * 0.42 if kind == "star" and i % 2 else r
        angle = start + 2 * math.pi * i / corners
        points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
    return points


def draw(kind: str, index: int) -> Image.Image:
    rng = random.Random(f"{kind}{index}")
    image = Image.new("RGB", (640, 480), rng.choice(["white", "ivory", "lightgray"]))
    x, y, r = rng.randint(240, 400), rng.randint(200, 280), rng.randint(110, 170)
    canvas, color = ImageDraw.Draw(image), COLORS[index % len(COLORS)]
    if kind == "circle":
        canvas.ellipse((x - r, y - r, x + r, y + r), fill=color)
    else:
        canvas.polygon(polygon(kind, x, y, r), fill=color)
    return image


def main(output: Path = OUTPUT) -> None:
    for kind in ("circle", "square", "triangle", "star"):
        folder = output / "shapes" / kind
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(1, 6):
            mislabeled = (kind, index) == ("square", 5)
            image = draw("triangle", 6) if mislabeled else draw(kind, index)
            image.save(folder / f"{index:03d}.png")
    (output / "misc").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 480), "black").save(output / "misc" / "black.png")
    print(f"Wrote fixtures to {output}")


if __name__ == "__main__":
    main()
