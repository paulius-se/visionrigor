"""Rank images that look unusual for their class, using image embeddings.

Works on a directory with one folder per class. Given a finished experiment of
`visionrigor vlm run` instead, it uses the same images and also simulates what an embedding
filter would have meant for the stored model answers. Never makes model requests.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from collections import Counter
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from visionrigor import __version__, corruption
from visionrigor import consistency as cs
from visionrigor import dataset as ds
from visionrigor import duplicates as dup
from visionrigor.embeddings import MODEL, DinoEncoder, EmbeddingCache, EmbeddingError, extract, peak_memory_mb
from visionrigor.review import write_review
from visionrigor.runs import KIND, NEIGHBOURS, SCORES, Run
from visionrigor.text import duration, megabytes, next_directory, share, table, write_csv, write_json

TOP_SHARES = (0.01, 0.02, 0.05, 0.10)
SCALES = (1_000, 10_000, 50_000, 100_000)


class OutOfTime(Exception):
    """The execution budget is used up. Everything finished so far is saved."""


# --- Input -----------------------------------------------------------------------


class Source:
    """Images and labels of a class-folder directory or a finished experiment. Read only."""

    def __init__(self, path: Path, class_map: Path | None = None, images_per_class: int | None = None, seed: int = 42):
        self.is_experiment = (path / "config.json").is_file()
        config, records = {}, []
        if self.is_experiment:
            from visionrigor.vlm import evaluate as ev

            if class_map or images_per_class:
                raise ds.DatasetError("--class-map and --images-per-class are for image directories, not for experiments")
            config, pairs, records = ev.load_experiment(path)
            if "source" not in config:
                raise ds.DatasetError(f"{path} is not an experiment of visionrigor vlm run")
            self.root, self.name = Path(config["source"]["root"]), path.name
            self.identity = {"source_experiment": self.name}
        else:
            self.root = path.resolve()
            self.name = self.root.name
            limits = {"max_classes": sys.maxsize, "images_per_class": images_per_class or sys.maxsize, "seed": seed}
            pairs, _ = ds.pairs_from_directory(self.root, class_map=ds.load_class_map(class_map), **limits)
            self.identity = {"source_directory": str(self.root)}
            if images_per_class:
                self.identity |= {"images_per_class": images_per_class, "seed": seed}
        originals = [p for p in pairs if p.pair_type in (ds.ORIGINAL, ds.HUMAN)]
        self.unreadable = [p for p in originals if p.image_error]
        self.pairs = [p for p in originals if not p.image_error]
        self.negatives = [p for p in pairs if p.pair_type == ds.NEGATIVE_RANDOM and not p.image_error]
        self.names = sorted({p.original_label for p in self.pairs})
        if len(self.names) < 2 or len(self.pairs) < 12:
            raise ds.DatasetError(f"{path}: needs at least 2 classes and 12 readable images")
        number = {name: i for i, name in enumerate(self.names)}
        self.labels = np.array([number[p.original_label] for p in self.pairs])
        self.tiebreak = np.argsort(np.argsort([p.image_sha256 + p.pair_id for p in self.pairs]))
        self.answers: dict[str, dict[str, str]] = {}
        self.models: list[str] = []
        if self.is_experiment:
            from visionrigor.vlm.simulation import load_answers

            load_answers(self, config, pairs, records)

    def files(self) -> dict[str, Path]:
        return {p.image_sha256: self.root / p.image_path for p in self.pairs}

    def keep(self, known) -> None:
        """Leave out images without an embedding."""
        kept = [i for i, p in enumerate(self.pairs) if p.image_sha256 in known]
        if len(kept) < len(self.pairs):
            self.pairs = [self.pairs[i] for i in kept]
            self.labels, self.tiebreak = self.labels[kept], self.tiebreak[kept]


# --- Tables ----------------------------------------------------------------------


def rankings(source: Source, scores: dict[str, np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    result = {}
    for method in cs.METHODS:
        result[method, "global"] = cs.rank_global(scores[method], source.tiebreak)
        result[method, "per class"] = cs.rank_per_class(scores[method], source.labels, source.tiebreak)
    return result


def positions(order: np.ndarray) -> np.ndarray:
    """1-based rank of every image."""
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def score_table(source: Source, scores: dict, ranked: dict) -> list[dict]:
    place, in_class = {}, {}
    for method in cs.METHODS:
        order = ranked[method, "global"]
        place[method], ranks = positions(order), np.empty(len(order), dtype=int)
        for c in range(len(source.names)):
            members = order[source.labels[order] == c]
            ranks[members] = np.arange(1, len(members) + 1)
        in_class[method] = ranks
    rows = []
    for i, pair in enumerate(source.pairs):
        row = {
            "pair_id": pair.pair_id, "image_path": pair.image_path, "image_sha256": pair.image_sha256, "class_id": pair.class_id,
            "assigned_class": pair.original_label, "alternative_class": source.names[scores["alternative"][i]],
        }  # fmt: skip
        for method in cs.METHODS:
            row |= {method: round(float(scores[method][i]), 5), f"{method}_rank": int(place[method][i]),
                    f"{method}_rank_in_class": int(in_class[method][i])}  # fmt: skip
        row |= {f"vlm_{m.split(':')[0]}": source.answers[pair.pair_id][m] for m in source.models}
        rows.append(row)
    return rows


def class_summary(source: Source, scores: dict, rows: list[dict]) -> list[dict]:
    result, total = [], len(rows)
    for c, name in enumerate(source.names):
        members = np.flatnonzero(source.labels == c)
        closer = members[scores["margin"][members] > 0]
        nearest = Counter(source.names[scores["alternative"][i]] for i in closer).most_common(1)
        ranks = np.array([rows[i]["combined_rank"] for i in members])
        entry = {
            "assigned_class": name, "class_ids": " ".join(sorted({source.pairs[i].class_id for i in members})), "images": len(members),
            "median_centroid_distance": round(float(np.median(scores["centroid"][members])), 4),
            "closer_to_another_class": len(closer), "closer_to_another_class_share": round(len(closer) / len(members), 4),
            "most_common_closer_class": nearest[0][0] if nearest else "", "most_common_closer_class_images": nearest[0][1] if nearest else 0,
        }  # fmt: skip
        entry |= {f"in_top_{s:.0%}": int((ranks <= max(1, round(s * total))).sum()) for s in TOP_SHARES}
        result.append(entry)
    return result


def confusions(source: Source, scores: dict) -> list[dict]:
    """Assigned class against the class whose centre is closer."""
    pairs = Counter(
        (source.names[source.labels[i]], source.names[scores["alternative"][i]]) for i in np.flatnonzero(scores["margin"] > 0)
    )
    size = Counter(source.names[c] for c in source.labels)
    return [{"assigned_class": a, "closer_class": b, "images": n, "share_of_class": round(n / size[a], 4)} for (a, b), n in pairs.most_common()]


def time_ranking(source: Source, X: np.ndarray, neighbour_s: float, ranking_s: float) -> list[dict]:
    """Neighbour searches grow quadratically, everything else linearly."""
    return [{"images": n, "neighbours_s": neighbour_s * (n / len(X)) ** 2, "ranking_s": ranking_s * n / len(X)} for n in SCALES]


# --- Summary ---------------------------------------------------------------------


def build_summary(source: Source, data: dict, config: dict) -> str:
    """Only contains phases that were completed."""
    n, section = len(source.pairs), itertools.count(1)
    out = [
        f"# Audit of {source.name}", "",
        f"- {n} images, {len(source.names)} classes. Labels come from the {'experiment' if source.is_experiment else 'directory names'}.",
        f"- Embedding model: {MODEL['model']}, revision {MODEL['revision'][:10]}, {MODEL['pooling']}, {MODEL['preprocessing']}",
        "",
        "**The labels are not verified, and neither are the results.** A high rank means that an image looks unusual for its class. "
        "Only a person can say whether its label is wrong. Classes that look alike, and classes with mostly wrong labels, are blind spots.", "",
        "*This report and the pages next to it contain file names and pictures of the dataset. Treat them as private.*", "",
    ]  # fmt: skip

    if "rows" in data:
        rows = sorted(data["rows"], key=lambda r: r["combined_rank"])
        out += [f"## {next(section)}. Most unusual images", "", f"The combined rank is the mean percentile rank of {', '.join(cs.COMBINED)}, with equal weights.", ""]
        out += table(["Rank", "Image", "Assigned class", "Closest other class"],
                     [[r["combined_rank"], r["image_path"], r["assigned_class"], r["alternative_class"]] for r in rows[:20]])  # fmt: skip
        out += [f"All images are in `{SCORES}`.", ""]

        out += [f"## {next(section)}. Classes", ""]
        closer = sum(r["closer_to_another_class"] for r in data["classes"])
        out += [f"{share(closer, n)} of the images are closer to the centre of another class than to their own.", ""]
        body = sorted(data["classes"], key=lambda r: -r["in_top_2%"])
        out += table(["Class", "Images", "In the top 2%", "In the top 10%", "Closer to another class", "Mostly to"],
                     [[r["assigned_class"], r["images"], r["in_top_2%"], r["in_top_10%"], r["closer_to_another_class"], r["most_common_closer_class"]] for r in body])  # fmt: skip
        if data["confusions"]:
            out += ["Most frequent confusions:", ""]
            out += table(["Assigned class", "Closer class", "Images"], [[r["assigned_class"], r["closer_class"], r["images"]] for r in data["confusions"][:10]])

    if "duplicates" in data:
        rows = data["duplicates"]
        out += [f"## {next(section)}. Duplicates within the dataset", ""]
        out += table(["Match", "Pairs", "Images concerned", "With different classes"], dup.count_types(rows, n))
        out += ["`very_similar` only means that the embeddings are close. For photos of similar objects that is normal, so these pairs "
                "are not duplicates until a person says so. See `duplicates.csv`.", ""]  # fmt: skip

    if "vlm" in data:
        from visionrigor.vlm import simulation

        out += simulation.summary(source, data["vlm"], section)

    if data.get("known"):
        names = [t.split(".")[0] + (m[5:] if m.startswith("agree") else "") for m, t in cs.METHODS.items()]
        out += [f"## {next(section)}. Known examples", "", f"Cases named by the user, never used for scoring. Rank of {n}, then rank within the class.", ""]
        out += table(["Image", "Class", "Closest other class"] + names,
                     [[r["pair_id"], r["assigned_class"], r["alternative_class"]] + [f"{r[f'{m}_rank']} ({r[f'{m}_rank_in_class']})" for m in cs.METHODS]
                      for r in data["known"]])  # fmt: skip

    if data.get("corruption"):
        out += corruption.summary(data["corruption"], section)

    out += [f"## {next(section)}. Measured time", ""]
    out += table(["Step", "Time"], [[name, duration(seconds)] for name, seconds in data["timings"].items()])
    if data.get("extraction"):
        r = data["extraction"]
        out += [f"Extraction in this run: {r['images']} images at {r['images_per_s']} images/s on {r['device']}, batch size {r['batch_size']}. "
                f"GPU memory: {megabytes(r['gpu_memory_mb'])}.", ""]  # fmt: skip
    if data.get("projection"):
        out += ["Neighbour searches grow quadratically, everything else linearly. Extrapolated, not measured:", ""]
        out += table(["Images", "Neighbour searches", "Scores and ranking"], [[f"{p['images']:,}", duration(p["neighbours_s"]), duration(p["ranking_s"])] for p in data["projection"]])
    if config.get("total_s") is not None:
        out += [f"Total: {duration(config['total_s'])}, peak process memory: {megabytes(config['peak_process_memory_mb'])}, "
                f"cache {config.get('cache_mb', 0)} MB for {config.get('cached_images', 0)} images.", ""]  # fmt: skip
    if data["notes"]:
        out += ["## Notes", ""] + [f"- {note}" for note in data["notes"]] + [""]
    return "\n".join(out)


# --- Command line ----------------------------------------------------------------


def add_embedding_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by all commands that compute embeddings."""
    add = parser.add_argument_group("embeddings").add_argument
    add("--download-model", action="store_true", help="allow fetching the embedding model once (88 MB)")
    add("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    add("--batch-size", type=int, default=16)
    add("--cooldown", type=float, default=0, metavar="SECONDS", help="pause between batches")
    add("--max-runtime", type=float, default=20, metavar="MINUTES", help="stop cleanly after this time (default: %(default)s)")
    add("--cache", type=Path, metavar="DIR", help="embedding cache (default: embedding_cache next to the output)")


def check_embedding_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.cooldown < 0 or args.max_runtime <= 0:
        parser.error("--batch-size, --cooldown and --max-runtime must be positive")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="visionrigor audit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("source", type=Path, metavar="dataset", help="directory with one folder per class")
    add("--output", type=Path, help="result directory (default: the next results/run_NNN)")
    add("--class-map", type=Path, metavar="CSV", help="class_id,description: readable names for the class folders")
    add("--top-k", type=int, default=200, metavar="N", help="images on the review page (default: %(default)s)")
    add("--per-class", action="store_true", help="fill the review page evenly from all classes")
    add("--annotations", type=Path, nargs="+", default=[], metavar="CSV", help="earlier annotations, shown on the review page")
    add("--images-per-class", type=int, metavar="N", help="audit a seeded random subset")
    add("--seed", type=int, default=42)
    add("--corruption-repeats", type=int, default=0, metavar="N", help="also test the scores on synthetic wrong labels (for example 100)")
    add("--diagnostic-pairs", nargs="+", default=[], metavar="ID", help="pair ids to report separately, never used for scoring")
    add_embedding_options(parser)
    args = parser.parse_args(argv)
    check_embedding_options(parser, args)
    if args.top_k < 1 or (args.images_per_class is not None and args.images_per_class < 1):
        parser.error("--top-k and --images-per-class must be at least 1")
    if args.corruption_repeats < 0 or args.corruption_repeats == 1:
        parser.error("--corruption-repeats must be 0 or at least 2")
    return args


def prepare_output(directory: Path, identity: dict, kind: str) -> Path:
    """Refuse to write into anything but an earlier run of the same kind on the same source."""
    if directory.exists() and any(directory.iterdir()):
        try:
            existing = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
        fields = ("source_experiment", "source_directory", "reference_directory", "images_per_class", "seed", "side_a", "side_b")
        if existing.get("kind") != kind or {k: existing[k] for k in fields if k in existing} != identity:
            raise ds.DatasetError(f"{directory} already holds something else")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@contextmanager
def release_if_model_fails(directory: Path):
    """Without the model there is no result. Remove the empty directory, so that the next try gets the same name."""
    try:
        yield
    except EmbeddingError:
        if {p.name for p in directory.iterdir()} <= {"config.json"}:
            with suppress(OSError):
                (directory / "config.json").unlink(missing_ok=True)
                directory.rmdir()
        raise


def run(args: argparse.Namespace, make_encoder=None) -> int:
    began, deadline = time.perf_counter(), time.monotonic() + args.max_runtime * 60
    timings: dict[str, float] = {}
    clock = began

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name], clock = round(timings.get(name, 0) + now - clock, 3), now

    def check() -> None:
        if time.monotonic() >= deadline:
            raise OutOfTime

    source = Source(args.source, args.class_map, args.images_per_class, args.seed)
    missing = [i for i in args.diagnostic_pairs if i not in {p.pair_id for p in source.pairs}]
    if missing:
        raise ds.DatasetError(f"not an image of this source: {', '.join(missing)}")
    lap("Dataset discovery and hashing")
    directory = prepare_output(args.output or next_directory(Path("results"), "run"), source.identity, KIND)
    sizes = np.bincount(source.labels)
    print(f"Dataset: {len(source.pairs)} images, {len(source.names)} classes of {sizes.min()} to {sizes.max()} images")
    config = {
        "kind": KIND,
        "version": __version__,
        **source.identity,
        "source_root": str(source.root),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_model": MODEL,
        "images": len(source.pairs),
        "scores": {"methods": cs.METHODS, "combined_from": cs.COMBINED, "combined_weights": "equal", "neighbours": [5, 10]},
        "duplicates": {"very_similar": dup.VERY_SIMILAR,
                       "near_identical_pixel_difference": dup.NEAR_IDENTICAL, "neighbours": dup.NEIGHBOURS},
        "corruption_repeats": args.corruption_repeats,
        "settings": {k: getattr(args, k) for k in ("device", "batch_size", "cooldown", "max_runtime", "seed", "top_k", "per_class", "diagnostic_pairs")},
        "platform": f"{platform.platform()} Python {platform.python_version()} numpy {np.__version__}",
    }  # fmt: skip
    data: dict = {"timings": timings, "notes": [f"{p.image_path} was left out: {p.image_error}" for p in source.unreadable]}

    def finish(complete: bool) -> int:
        total = round(time.perf_counter() - began, 1)
        config.update(complete=complete, timings_s=timings, total_s=total, peak_process_memory_mb=peak_memory_mb())
        if data.get("extraction"):
            config["extraction"] = data["extraction"]
        write_json(directory / "config.json", config)
        text = build_summary(source, data, config)
        advice = directory / "recommendation.md"  # written by a person, kept when results are rebuilt
        if advice.exists():
            text += "\n" + advice.read_text(encoding="utf-8")
        (directory / "summary.md").write_text(text, encoding="utf-8")
        print_result(directory, data, complete)
        return 0 if complete else 1

    write_json(directory / "config.json", config)
    clock = time.perf_counter()
    try:
        store = args.cache or directory.parent / "embedding_cache"
        cache, prints = EmbeddingCache(store), dup.FingerprintCache(store)
        lap("Cache loading")
        files = source.files()
        logged = len(cache.runs())
        with release_if_model_fails(directory):
            errors, complete = extract(files, cache, make_encoder or (lambda: DinoEncoder(args.device, args.download_model)),
                                       batch_size=args.batch_size, cooldown=args.cooldown, deadline=deadline, prints=prints)  # fmt: skip
        lap("Embeddings")
        if len(cache.runs()) > logged:
            data["extraction"] = record = cache.runs()[-1]
            for name, field in (("reading and decoding", "of_which_reading_and_decoding_s"), ("fingerprints", "of_which_fingerprints_s"),
                                ("preprocessing", "of_which_preprocessing_s"), ("model setup", "initialization_s")):  # fmt: skip
                timings[f"Embeddings, of which {name}"] = record[field]
        data["notes"] += [f"{files[sha].name} was left out: {error}" for sha, error in errors.items()]
        config |= {"cache_mb": round(cache.size_bytes() / 1e6, 1), "cached_images": len(cache.vectors)}
        if not complete:
            raise OutOfTime
        prints.fill({sha: path for sha, path in files.items() if sha in cache.vectors}, check)
        lap("Fingerprints of images embedded earlier")
        source.keep(cache.vectors)
        X = np.stack([cache.vectors[p.image_sha256] for p in source.pairs])

        check()
        neighbours = cs.nearest(X, 10)
        lap("Neighbour search")
        scores = cs.score_all(X, source.labels, len(source.names), neighbours)
        ranked = rankings(source, scores)
        lap("Scores and ranking")
        data["projection"] = time_ranking(source, X, timings["Neighbour search"], timings["Scores and ranking"])
        rows = data["rows"] = score_table(source, scores, ranked)
        write_csv(directory / SCORES, rows)
        data["classes"], data["confusions"] = class_summary(source, scores, rows), confusions(source, scores)
        write_csv(directory / "class_summary.csv", data["classes"])
        write_csv(directory / "confusions.csv", data["confusions"], ["assigned_class", "closer_class", "images", "share_of_class"])
        for name, count in zip(source.names, np.bincount(source.labels, minlength=len(source.names))):
            if count < 2:
                data["notes"].append(f"class '{name}' has only {count} image, so its consistency cannot be judged")
        lap("Writing tables")

        check()
        side = dup.Side(source.name, [p.image_path for p in source.pairs], [p.original_label for p in source.pairs],
                        [p.image_sha256 for p in source.pairs], X, prints)  # fmt: skip
        data["duplicates"] = dup.find_matches(side, nearest=neighbours)
        write_csv(directory / "duplicates.csv", data["duplicates"], dup.COLUMNS)
        lap("Duplicate search")

        check()
        same, other = cs.references(X, source.labels)
        short = lambda found: [[[j, round(s, 3)] for j, s in line] for line in found]
        (directory / NEIGHBOURS).write_text(json.dumps({"same_class": short(same), "other_class": short(other)}, separators=(",", ":")), encoding="utf-8")
        lap("Similar images for the review page")
        write_review(Run(directory), directory / "review.html", top_k=args.top_k, per_class=args.per_class, annotations=args.annotations)
        lap("Review page")

        if source.models:
            from visionrigor.vlm import simulation

            embedding_s = sum(timings[k] for k in ("Embeddings", "Neighbour search", "Scores and ranking"))
            runs = cache.runs()
            if runs and not data.get("extraction"):  # everything was cached: use the measured speed instead
                embedding_s += runs[-1]["initialization_s"] + len(X) * sum(r["extraction_s"] for r in runs) / sum(r["images"] for r in runs)
            data["vlm"] = simulation.simulate(source, X, scores, neighbours, ranked, embedding_s, directory, args.seed)
            lap("Simulations on stored model answers")
        data["known"] = [r for r in rows if r["pair_id"] in args.diagnostic_pairs]
        if data["known"]:
            write_csv(directory / "known_examples.csv", data["known"])
        if args.corruption_repeats:
            data["corruption"] = corruption.corruption_benchmark(source, X, neighbours, args.seed, args.corruption_repeats, check)
            write_csv(directory / "corruption.csv", data["corruption"])
            lap("Synthetic label corruption")
    except OutOfTime:
        data["notes"].append("Stopped at the time limit. Embeddings are cached, so running the same command with this --output continues.")
        print("Time limit reached. Finished parts are saved.")
        return finish(False)
    return finish(True)


def print_result(directory: Path, data: dict, complete: bool) -> None:
    if "rows" in data:
        print("\nMost unusual images:")
        for row in sorted(data["rows"], key=lambda r: r["combined_rank"])[:10]:
            print(f"  {row['combined_rank']:>3}. {row['image_path']}  labelled {row['assigned_class']}, closest other class {row['alternative_class']}")
    if "duplicates" in data:
        count = Counter(r["match_type"] for r in data["duplicates"])
        exact = count["exact_file"] + count["identical_pixels"]
        print(f"\nDuplicate pairs: {exact} exact, {count['near_identical']} near-identical, {count['very_similar']} very similar (to be checked)")
    print(f"\nReport:  {directory / 'summary.md'}")
    if (directory / "review.html").exists() and complete:
        print(f"Review:  {directory / 'review.html'}  (open in a browser)")
        print("High ranks are candidates for review, not proven label errors. The files contain pictures and names: treat them as private.")


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))
