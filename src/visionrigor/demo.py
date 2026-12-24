"""Draw a synthetic dataset with planted problems, to try the tool without any real images.

Writes train/ and test/ with one folder per shape, and planted.csv, an annotation file with
the truth about every training image. The drawings only show that everything works. They say
nothing about accuracy on photographs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

from visionrigor import annotations as an
from visionrigor.dataset import DatasetError

SIZE = 256
SHAPES = {"circle": 0, "triangle": 3, "square": 4, "star": 10, "ring": 0}
COLOURS = ["crimson", "royalblue", "seagreen", "darkorange", "purple", "teal", "goldenrod"]


def background(rng: random.Random) -> Image.Image:
    """A soft random texture."""
    base = rng.randint(150, 225)
    tiny = Image.new("RGB", (8, 8))
    tiny.putdata([tuple(max(0, min(255, base + rng.randint(-25, 25))) for _ in range(3)) for _ in range(64)])
    return tiny.resize((SIZE, SIZE), Image.Resampling.BICUBIC)


def draw(shape: str | None, rng: random.Random, occluded: bool = False) -> Image.Image:
    image = background(rng)
    canvas = ImageDraw.Draw(image)
    if shape is None:
        return image
    r, colour = rng.randint(55, 85), rng.choice(COLOURS)
    x, y = rng.randint(r + 10, SIZE - r - 10), rng.randint(r + 10, SIZE - r - 10)
    if shape == "circle":
        canvas.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    elif shape == "ring":
        canvas.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=r // 3)
    else:
        corners, turn = SHAPES[shape], rng.uniform(0, 2 * math.pi)
        radius = [r * (0.42 if shape == "star" and i % 2 else 1) for i in range(corners)]
        canvas.polygon([(x + q * math.cos(turn + 2 * math.pi * i / corners), y + q * math.sin(turn + 2 * math.pi * i / corners)) for i, q in enumerate(radius)], fill=colour)
    if occluded:
        canvas.rectangle((x - r - 8, y - r - 8, x + r + 8, y + r * 0.6), fill="dimgray")
    return image


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _recompressed(data: bytes) -> bytes:
    buffer = io.BytesIO()
    Image.open(io.BytesIO(data)).save(buffer, "JPEG", quality=75)
    return buffer.getvalue()


def make_demo(output: Path, seed: int = 42, per_class: int = 40) -> dict[str, int]:
    """Create the dataset. The same seed and Pillow version give the same files."""
    if output.exists() and any(output.iterdir()):
        raise DatasetError(f"{output} is not empty")
    rng = random.Random(seed)
    planted: list[an.Annotation] = []
    names = list(SHAPES)

    def save(split: str, shape: str, name: str, data: bytes) -> None:
        folder = output / split / shape
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)

    counts = {"wrong shape": 0, "empty": 0, "occluded": 0, "exact duplicate": 0, "recompressed duplicate": 0}
    train: dict[str, list[bytes]] = {}
    for shape in names:
        special = {1: "wrong shape", 2: "empty" if shape in ("circle", "star") else "", 3: "occluded" if shape in ("square", "ring") else ""}
        for index in range(per_class):
            kind, verdict = special.get(index, ""), {"annotation": an.CORRECT}
            if kind == "wrong shape":
                other = rng.choice([s for s in names if s != shape])
                data, verdict = _png(draw(other, rng)), {"annotation": an.INCORRECT, "corrected_class": other}
            elif kind == "empty":
                data, verdict = _png(draw(None, rng)), {"annotation": an.UNASSESSABLE, "issue": "Empty image or background"}
            elif kind == "occluded":
                data, verdict = _png(draw(shape, rng, occluded=True)), {"annotation": an.UNASSESSABLE, "issue": "Occlusion"}
            else:
                data = _png(draw(shape, rng))
            counts[kind] = counts.get(kind, 0) + 1
            name = f"{index:03d}.png"
            save("train", shape, name, data)
            train.setdefault(shape, []).append(data)
            planted.append(an.Annotation(hashlib.sha256(data).hexdigest(), "train", shape, shape, f"{shape}/{name}", source="planted", **verdict))
        for index in range(max(2, per_class // 4)):
            save("test", shape, f"{index:03d}.png", _png(draw(shape, rng)))
    for shape in names[:3]:
        save("test", shape, "copy.png", train[shape][10])
        save("test", shape, "recompressed.jpg", _recompressed(train[shape][11]))
        counts["exact duplicate"] += 1
        counts["recompressed duplicate"] += 1
    counts.pop("", None)
    an.write(output / "planted.csv", planted)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="visionrigor demo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="new directory for the images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    counts = make_demo(args.output, args.seed)
    print(f"Wrote {args.output} with planted problems: {', '.join(f'{n} {kind}' for kind, n in counts.items())}")
    print(f"\nNext:\n  visionrigor audit {args.output / 'train'} --output results/demo --download-model")
    print(f"  visionrigor evaluate results/demo --annotations {args.output / 'planted.csv'}")
    print(f"  visionrigor compare {args.output / 'train'} {args.output / 'test'}")
    return 0
