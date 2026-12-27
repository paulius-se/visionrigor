"""Look for the same or nearly the same images in two datasets, such as a train and a test split.

Finds candidates for data leakage. A high embedding similarity alone does not prove any:
photos of similar objects are similar too.
"""

from __future__ import annotations

import argparse
import html
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from visionrigor import __version__
from visionrigor import dataset as ds
from visionrigor import duplicates as dup
from visionrigor.audit import add_embedding_options, check_embedding_options, prepare_output, release_if_model_fails
from visionrigor.embeddings import MODEL, DinoEncoder, EmbeddingCache, extract, peak_memory_mb
from visionrigor.review import SMALL, picture
from visionrigor.text import duration, megabytes, next_directory, share, table, write_csv, write_json

KIND = "split_comparison"


def load(root: Path, class_map: Path | None) -> list[ds.Pair]:
    pairs, _ = ds.pairs_from_directory(root.resolve(), class_map=ds.load_class_map(class_map), max_classes=10**9, images_per_class=10**9)
    return pairs


def write_pairs_page(path: Path, rows: list[dict], roots: dict[str, Path], total: int) -> None:
    """The first pairs side by side, without scripts."""
    def cell(side: str, row: dict) -> str:
        file, name = roots[row[f"split_{side}"]] / row[f"image_{side}"], html.escape(f"{row[f'split_{side}']}/{row[f'image_{side}']}")
        return f'<figure><img src="data:image/jpeg;base64,{picture(file, 2 * SMALL)}" alt=""><figcaption><b>{html.escape(row[f"class_{side}"])}</b><br>{name}</figcaption></figure>'

    parts = []
    for number, row in enumerate(rows, start=1):
        facts = "" if row["similarity"] is None else f"similarity {row['similarity']:.3f}, "
        facts += f"pixel difference {row['pixel_difference']:.1f}"
        other = " <strong>different classes</strong>" if row["different_class"] else ""
        parts.append(f"<section><h2>{number}. {row['match_type'].replace('_', ' ')}{other}</h2><p>{facts}</p><div>{cell('a', row)}{cell('b', row)}</div></section>")
    path.write_text(
        "<!DOCTYPE html><html lang='en'><meta charset='utf-8'><meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'\">"
        "<title>Similar images in both datasets</title><style>:root{color-scheme:light dark}body{font:15px/1.45 system-ui;max-width:900px;margin:auto;padding:20px}"
        "section{border-top:1px solid #8886;padding:12px 0}h2{font-size:16px;margin:0}p{margin:2px 0 8px}div{display:flex;flex-wrap:wrap;gap:20px}"
        "figure{margin:0;width:320px;overflow-wrap:anywhere;font-size:13px}img{max-width:100%;border-radius:6px}</style>"
        f"<h1>Similar images in both datasets</h1><p>The first {len(rows)} of {total} candidate pairs, most certain first. "
        "“Very similar” pairs are often just two photos of similar objects. This page contains pictures of the dataset: treat it as private.</p>"
        + "".join(parts) + "</html>",
        encoding="utf-8",
    )  # fmt: skip


def build_summary(names: tuple[str, str], totals: tuple[int, int], rows: list[dict], timings: dict, config: dict, notes: list[str]) -> str:
    a, b = names
    certain = {r["image_b"] for r in rows if r["match_type"] in ("exact_file", "identical_pixels")}
    near = {r["image_b"] for r in rows if r["match_type"] == "near_identical"} - certain
    out = [
        f"# {a} compared with {b}", "",
        f"- {a}: {totals[0]} images. {b}: {totals[1]} images.",
        f"- {share(len(certain), totals[1])} of the images in {b} are also in {a}, as the same file or the same picture.",
        f"- {share(len(near), totals[1])} more have an almost identical picture there.",
        "", "*Contains file names of the datasets. Treat it as private.*", "",
    ]  # fmt: skip
    out += table(["Match", "Pairs", f"Images of {b}", "With different classes"], dup.count_types(rows, totals[1]))
    out += ["- `exact_file`: the same bytes. `identical_pixels`: another file, the same decoded picture. Both are certain.",
            "- `near_identical`: almost the same colours in every part of the picture. Candidates for a quick look.",
            f"- `very_similar`: embedding similarity of at least {config['min_similarity']}, but the pixels differ. **This is no proof of leakage.** Photos of similar "
            "objects taken with the same camera are often this close. At most one pair per image is listed, plus one with another class.", "",
            "All pairs are in `pairs.csv`, the first ones with pictures in `pairs.html`.", ""]  # fmt: skip
    classes = Counter((r["class_a"], r["class_b"]) for r in rows if r["different_class"])
    if classes:
        out += ["## Similar images with different classes", "", "At least one label may be wrong, or the classes look alike.", ""]
        out += table([f"Class in {a}", f"Class in {b}", "Pairs"], [[x, y, n] for (x, y), n in classes.most_common(15)])
    out += ["## Measured time", ""] + table(["Step", "Time"], [[k, duration(v)] for k, v in timings.items()])
    out += [f"Peak process memory: {megabytes(config['peak_process_memory_mb'])}.", ""]
    if notes:
        out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="visionrigor compare", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("a", type=Path, help="first dataset, for example train")
    add("b", type=Path, help="second dataset, for example test")
    add("--output", type=Path, help="result directory (default: the next results/compare_NNN)")
    add("--class-map", type=Path, metavar="CSV", help="class_id,description: readable names for the class folders")
    add("--no-embeddings", action="store_true", help="only identical and nearly identical pictures. Needs no embedding model")
    add("--min-similarity", type=float, default=dup.VERY_SIMILAR, metavar="0-1", help="embedding similarity for very similar pairs (default: %(default)s)")
    add("--show", type=int, default=100, metavar="N", help="pairs with pictures in pairs.html (default: %(default)s)")
    add_embedding_options(parser)
    args = parser.parse_args(argv)
    check_embedding_options(parser, args)
    if not 0 < args.min_similarity <= 1:
        parser.error("--min-similarity must be between 0 and 1")
    return args


def run(args: argparse.Namespace, make_encoder=None) -> int:
    began, deadline = time.perf_counter(), time.monotonic() + args.max_runtime * 60
    timings, clock = {}, began

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name], clock = round(now - clock, 3), now

    if args.a.resolve() == args.b.resolve():
        raise ds.DatasetError("both datasets are the same directory. For duplicates within a dataset use visionrigor audit")
    sides = [load(args.a, args.class_map), load(args.b, args.class_map)]
    notes = [f"{p.image_path} was left out: {p.image_error}" for pairs in sides for p in pairs if p.image_error]
    sides = [[p for p in pairs if not p.image_error] for pairs in sides]
    roots = [args.a.resolve(), args.b.resolve()]
    names = [r.name if roots[0].name != roots[1].name else f"{r.parent.name}/{r.name}" for r in roots]
    if names[0] == names[1]:
        names = [f"{name} ({letter})" for name, letter in zip(names, "AB")]
    lap("Dataset discovery and hashing")
    directory = prepare_output(args.output or next_directory(Path("results"), "compare"), {"side_a": str(roots[0]), "side_b": str(roots[1])}, KIND)
    print(f"{names[0]}: {len(sides[0])} images, {names[1]}: {len(sides[1])} images")
    config = {"kind": KIND, "version": __version__, "side_a": str(roots[0]), "side_b": str(roots[1]), "created": datetime.now(UTC).isoformat(timespec="seconds"),
              "no_embeddings": args.no_embeddings, "min_similarity": args.min_similarity, "embedding_model": None if args.no_embeddings else MODEL,
              "near_identical_pixel_difference": dup.NEAR_IDENTICAL, "complete": False}  # fmt: skip
    write_json(directory / "config.json", config)

    files = {p.image_sha256: root / p.image_path for root, pairs in zip(roots, sides) for p in pairs}
    store = args.cache or directory.parent / "embedding_cache"
    prints, vectors = dup.FingerprintCache(store), None
    if not args.no_embeddings:
        cache = EmbeddingCache(store)
        with release_if_model_fails(directory):
            errors, complete = extract(files, cache, make_encoder or (lambda: DinoEncoder(args.device, args.download_model)),
                                       batch_size=args.batch_size, cooldown=args.cooldown, deadline=deadline, prints=prints)  # fmt: skip
        notes += [f"{files[sha].name} was left out: {error}" for sha, error in errors.items()]
        lap("Loading or computing embeddings")
        if not complete:
            print("Time limit reached. Embeddings are cached, so running the same command with this --output continues.")
            return 1
        vectors = cache.vectors
        sides = [[p for p in pairs if p.image_sha256 in vectors] for pairs in sides]
    notes += [f"{files[sha].name} could not be decoded: {error}" for sha, error in prints.fill(files).items()]
    lap("Fingerprints")
    first, second = (
        dup.Side(name, [p.image_path for p in pairs], [p.original_label for p in pairs], [p.image_sha256 for p in pairs],
                 np.stack([vectors[p.image_sha256] for p in pairs]) if vectors else None, prints)
        for name, pairs in zip(names, sides)
    )  # fmt: skip
    rows = dup.find_matches(first, second, args.min_similarity)
    lap("Search for matches")
    write_csv(directory / "pairs.csv", rows, dup.COLUMNS)
    write_pairs_page(directory / "pairs.html", rows[: args.show], dict(zip(names, roots)), len(rows))
    lap("Pages and tables")
    config |= {"complete": True, "total_s": round(time.perf_counter() - began, 1), "timings_s": timings, "peak_process_memory_mb": peak_memory_mb()}
    write_json(directory / "config.json", config)
    (directory / "summary.md").write_text(build_summary(tuple(names), (len(sides[0]), len(sides[1])), rows, timings, config, notes), encoding="utf-8")
    print()
    for kind, pairs, images, different in dup.count_types(rows, len(sides[1])):
        print(f"  {kind.replace('_', ' '):<17}{pairs:>6} pairs, {images} images of {names[1]}, {different} with different classes")
    print(f"\nReport: {directory / 'summary.md'}\nPairs:  {directory / 'pairs.html'}  (open in a browser)")
    print("Very similar pairs are candidates to look at, not proven leakage.")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))
