"""Static, self-contained HTML pages to judge images. No server, nothing is loaded from the network.

Notes stay in the browser until they are exported as CSV. A page contains pictures and is
therefore as private as the dataset.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import random
from pathlib import Path

from visionrigor import annotations as an
from visionrigor import consistency as cs
from visionrigor import dataset as ds
from visionrigor.runs import Run, key
from visionrigor.text import write_csv

PICTURE, SMALL = 512, 160  # longest side in pixels: judged image, similar images
TEMPLATE = Path(__file__).resolve().parent / "templates" / "review.html"
BLIND_PAGE = "blind_review.html"
SELECTION = "blind_review_selection.csv"


def picture(path: Path, size: int) -> str:
    """Base64 JPEG without metadata."""
    image, _ = ds.open_image(path.read_bytes(), size)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85 if size > SMALL else 78)
    return base64.b64encode(buffer.getvalue()).decode()


def earlier(run: Run, files: list[Path]) -> tuple[dict, an.Merged]:
    """Earlier annotations of images in this run."""
    merged = an.merge([an.read(path)[0] for path in files], run)
    return merged.annotations, merged


def select(run: Run, wanted: list[str]) -> list[dict]:
    """Rows of these classes, image paths, pair ids or content hashes (at least 8 characters)."""
    chosen = {}
    for term in wanted:
        found = [
            r for r in run.rows
            if term in (r["pair_id"], r["image_path"], r["class_id"]) or ds.normalize(term) == ds.normalize(r["assigned_class"])
            or (len(term) >= 8 and r["image_sha256"].startswith(term))
        ]  # fmt: skip
        if not found:
            raise ds.DatasetError(f"no class, image path, pair id or content hash '{term}' in this run")
        chosen |= {r["pair_id"]: r for r in found}
    return [r for r in run.order() if r["pair_id"] in chosen]


def _identity(row: dict) -> str:
    return f"{row['image_sha256']}:{row['class_id']}"


def _write(path: Path, title: str, data: dict) -> None:
    # "<" must not end the script element, whatever a file or class name contains.
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", html.escape(title)).replace("__DATA__", text)
    path.write_text(page, encoding="utf-8")


def _common(run: Run) -> dict:
    root = hashlib.sha256(str(run.root).encode()).hexdigest()[:8]
    return {
        "dataset": run.dataset, "classes": run.classes, "labels": an.LABELS, "issues": an.ISSUES, "columns": an.COLUMNS,
        # The same for every page of a dataset, so notes are still there after a new audit.
        "storage": f"visionrigor:{run.dataset}:{root}",
        "export": f"annotations_{run.dataset}_{run.directory.name}.csv",
    }  # fmt: skip


def write_review(run: Run, path: Path, *, top_k: int = 200, per_class: bool = False, rows: list[dict] | None = None, annotations: list[Path] = ()) -> int:
    """The most unusual images, or the given rows, with everything that helps to judge them."""
    if rows is None:
        rows, part = run.order(per_class=per_class)[:top_k], "most unusual"
    else:
        part = "chosen"
    # Copies of a picture within one class are one question, so they get one card.
    cards: dict = {}
    for row in rows:
        cards.setdefault(key(row), row)
    rows = list(cards.values())
    known, _ = earlier(run, list(annotations))
    neighbours, position = run.neighbours(), {r["pair_id"]: i for i, r in enumerate(run.rows)}
    pictures: dict[int, dict] = {}

    def similar(row: dict, kind: str) -> list:
        found = neighbours[kind][position[row["pair_id"]]] if neighbours else []
        for index, _ in found:
            if index not in pictures:
                other = run.rows[index]
                pictures[index] = {"class": other["assigned_class"], "path": other["image_path"], "image": picture(run.root / other["image_path"], SMALL)}
        return found

    items = []
    for row in rows:
        file, before = run.root / row["image_path"], known.get(key(row))
        items.append(
            {
                "key": _identity(row), "sha": row["image_sha256"], "class_id": row["class_id"], "class": row["assigned_class"],
                "path": row["image_path"], "file": file.resolve().as_uri(), "other": row["alternative_class"],
                "scores": {m: [float(row[m]), int(row[f"{m}_rank"]), int(row[f"{m}_rank_in_class"])] for m in run.methods},
                "same": similar(row, "same_class"), "different": similar(row, "other_class"),
                "vlm": [[m.removeprefix("vlm_"), row[m]] for m in run.models],
                "before": {"annotation": before.annotation, "comment": before.comment, "source": before.source} if before else None,
                "image": picture(file, PICTURE),
            }
        )  # fmt: skip
    data = _common(run) | {
        "blind": False, "methods": {m: cs.METHODS[m] for m in run.methods}, "start": "combined", "items": items, "pictures": pictures,
        "part": f"This page holds the {len(rows)} {part} of {len(run.rows)} images." if len(rows) < len(run.rows) else "",
    }  # fmt: skip
    _write(path, f"Review: {run.dataset}", data)
    return len(rows)


# --- Blind review ----------------------------------------------------------------


def blind_selection(run: Run, top: int, control: int, seed: int, known: dict) -> list[dict]:
    """The highest-ranked images and a uniform random sample of the others, mixed.

    Every picture appears once. Copies are recognised by content, and copies of the
    highest-ranked images are not drawn for the control group either.
    """
    seen: set[str] = set()

    def unique(rows: list[dict]) -> list[dict]:
        result = []
        for row in rows:
            if row["image_sha256"] not in seen:
                seen.add(row["image_sha256"])
                result.append(row)
        return result

    order = unique(run.order())
    chosen, rest = order[:top], sorted(order[top:], key=lambda r: (r["image_sha256"], r["class_id"]))
    if len(chosen) < top or len(rest) < control:
        raise ds.DatasetError(f"the run has only {len(order)} different images, not enough for {top} + {control}")
    generator = random.Random(f"{seed}:blind-review")
    rows = [(r, "top") for r in chosen] + [(r, "control") for r in generator.sample(rest, control)]
    generator.shuffle(rows)
    place = 0
    selection = []
    for row, group in rows:
        before = known.get(key(row))
        place += before is None
        selection.append(
            {"position": "" if before else place, "image_sha256": row["image_sha256"], "class_id": row["class_id"], "assigned_class": row["assigned_class"],
             "image_path": row["image_path"], "group": group, "combined_rank": row["combined_rank"], "previous_annotation": before.annotation if before else ""}
        )  # fmt: skip
    return selection


def write_blind_review(run: Run, directory: Path, *, top: int, control: int, seed: int, annotations: list[Path] = ()) -> tuple[int, int]:
    """Write the page and the private selection file. Returns (images to judge, judged earlier)."""
    known, _ = earlier(run, list(annotations))
    known = {k: a for k, a in known.items() if a.annotation != an.SKIP}
    selection = blind_selection(run, top, control, seed, known)
    if (directory / SELECTION).exists():
        old = (directory / SELECTION).read_text(encoding="utf-8")
        write_csv(directory / f"{SELECTION}.new", selection)
        same = (directory / f"{SELECTION}.new").read_text(encoding="utf-8") == old
        (directory / f"{SELECTION}.new").unlink()
        if not same:
            raise ds.DatasetError(f"{directory / SELECTION} holds a different selection. Finish that review first, or use another --output")
    write_csv(directory / SELECTION, selection)
    shown = [r for r in selection if not r["previous_annotation"]]
    write_blind_page(run, shown, directory / BLIND_PAGE)
    return len(shown), len(selection) - len(shown)


def write_blind_page(run: Run, rows: list[dict], path: Path) -> None:
    """These images in this order. The page holds only what the reviewer may see.

    Not even file names, which can contain the class.
    """
    items = [
        {"key": _identity(r), "sha": r["image_sha256"], "class_id": r["class_id"], "class": r["assigned_class"], "image": picture(run.root / r["image_path"], PICTURE)}
        for r in rows
    ]  # fmt: skip
    common = _common(run)
    mark = hashlib.sha256("".join(i["key"] for i in items).encode()).hexdigest()[:8]
    data = common | {"blind": True, "items": items, "pictures": {}, "part": "", "storage": f"{common['storage']}:blind:{mark}", "export": f"annotations_{run.dataset}_blind.csv"}
    _write(path, f"Blind review: {run.dataset}", data)


# --- Command line ----------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="visionrigor review", description="Write another review page for a finished audit: other images, or a blind comparison with a random control group."
    )
    add = parser.add_argument
    add("run", type=Path, help="result directory of visionrigor audit")
    add("--select", nargs="+", metavar="CLASS_OR_IMAGE", help="all images of these classes, or single images by path, pair id or content hash")
    add("--top-k", type=int, default=200, metavar="N", help="the N most unusual images (default: %(default)s)")
    add("--per-class", action="store_true", help="fill the page evenly from all classes")
    add("--blind", action="store_true", help="mix the highest-ranked images with random ones, and hide ranks, scores and suggestions")
    add("--top", type=int, default=50, metavar="N", help="highest-ranked images in a blind review (default: %(default)s)")
    add("--control", type=int, default=50, metavar="N", help="random images in a blind review (default: %(default)s)")
    add("--seed", type=int, default=42)
    add("--annotations", type=Path, nargs="+", default=[], metavar="CSV", help="earlier annotations: shown as such, and not asked again in a blind review")
    add("--output", type=Path, metavar="PATH", help="page to write, or directory for a blind review (default: in the run)")
    args = parser.parse_args(argv)
    if min(args.top_k, args.top, args.control) < 1:
        parser.error("--top-k, --top and --control must be at least 1")
    if args.blind and (args.select or args.per_class):
        parser.error("--blind makes its own selection, remove --select and --per-class")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run = Run(args.run)
    if args.blind:
        directory = args.output or args.run
        directory.mkdir(parents=True, exist_ok=True)
        count, before = write_blind_review(run, directory, top=args.top, control=args.control, seed=args.seed, annotations=args.annotations)
        print(f"Blind review of {count} images: {directory / BLIND_PAGE}")
        if before:
            print(f"{before} selected image(s) were annotated earlier. They are not asked again but count in the evaluation.")
        print(f"The groups are in {directory / SELECTION}. Do not open that file before the review is finished.")
        return 0
    rows = select(run, args.select) if args.select else None
    path = args.output or args.run / ("review_selection.html" if args.select or args.per_class or args.annotations else "review.html")
    print(f"{write_review(run, path, top_k=args.top_k, per_class=args.per_class, rows=rows, annotations=args.annotations)} images: {path}")
    return 0
