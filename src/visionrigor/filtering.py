"""Sort images into KEEP, POSSIBLE_MISLABEL and UNSURE with a small classifier. Optional.

A linear classifier learns the classes from the stored image embeddings and the labels as they
are. No image is judged by a classifier that was trained on it: without --reference the dataset
is split into parts, and every part is judged by a classifier trained on the others.

All lists start with the most suspicious images: those whose assigned class got the lowest
probability, or with --order combined those that also look unusual for their class. The first ones
are also written to a list of their own.

The result is a set of lists. No image is moved, changed, relabelled or deleted.
"""

from __future__ import annotations

import argparse
import itertools
import os
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from visionrigor import __version__
from visionrigor import consistency as cs
from visionrigor import dataset as ds
from visionrigor import duplicates as dup
from visionrigor.audit import Source, add_embedding_options, check_embedding_options, positions, prepare_output, release_if_model_fails
from visionrigor.embeddings import MODEL, DinoEncoder, EmbeddingCache, EmbeddingError, extract, peak_memory
from visionrigor.text import duration, next_directory, percent, share, table, write_csv, write_json

KIND = "automatic_filter"
KEEP, MISLABEL, UNSURE = DECISIONS = ("KEEP", "POSSIBLE_MISLABEL", "UNSURE")
FILES = {KEEP: "filter_keep.csv", MISLABEL: "filter_possible_mislabel.csv", UNSURE: "filter_unsure.csv"}
SET_ASIDE, EXCLUDED, CLASSES = "filter_set_aside.csv", "filter_excluded.csv", "filter_classes.csv"
# What the lists are sorted by, and how the report describes it.
ORDERS = {
    "classifier": ("classifier_rank", "the lowest probability of the assigned class first"),
    "combined": ("overall_rank", "the mean of the classifier rank and the anomaly rank of the audit"),
}
COPIES = ("exact_file", "identical_pixels", "near_identical")

# Softmax regression on L2-normalized embeddings, trained on the CPU. Not tuned per dataset.
CLASSIFIER = {
    "type": "softmax regression", "feature_scale": 10.0, "l2": 1e-5, "optimizer": "L-BFGS, strong Wolfe line search",
    "max_iterations": 150, "precision": "float64", "folds": 5, "threads": 6, "min_examples": 5,
}  # fmt: skip

AGREES = "assigned class predicted, confidence reaches the limit"
OTHER = "another class predicted, confidence reaches the limit"
WEAK = "assigned class predicted, confidence below the limit"
DOUBT = "another class predicted, confidence below the limit"
FEW = "too few training examples of the assigned class to judge it"
DECISION = {AGREES: KEEP, OTHER: MISLABEL, WEAK: UNSURE, DOUBT: UNSURE, FEW: UNSURE}

COLUMNS = [
    "decision", "reason", "image_path", "image_sha256", "class_id", "assigned_class", "predicted_class",
    "assigned_class_probability", "max_probability", "anomaly_rank", "classifier_rank", "overall_rank", "set_aside",
]  # fmt: skip

WARNING = [
    "- **Do not relabel images automatically with the predicted class.** The classifier can be confident and wrong, for example with look-alike "
    "classes or several objects in one picture. POSSIBLE_MISLABEL is a list to check.",
    "- **The probabilities are the confidence of a model, not calibrated.** 0.90 does not mean that 90% of such labels are right. "
    "Only a check of random images by a person can tell how many errors are left.",
    "- **Removing everything but KEEP also removes images that are correct but difficult:** unusual views, rare varieties, bad light, "
    "look-alike classes. A training set without them is less diverse, and a model trained on it may generalize worse. Some classes lose more than others.",
    "- **Do not filter a test set this way and then compare accuracies.** Without its difficult images, a test set makes any model look better.",
    "- It was not measured whether training on the filtered images improves a model. That needs an experiment of its own.",
    "- If many labels of a class are wrong in the same way, the classifier learns the mistake and keeps those images.",
    "- A class that is missing from the training labels cannot be suggested, and pictures without any object still get a class.",
]


# --- Classifier ------------------------------------------------------------------


def train_and_predict(X: np.ndarray, labels: np.ndarray, classes: int, queries: np.ndarray) -> np.ndarray:
    """Class probabilities of the queries (N × classes) from a classifier trained on X."""
    try:
        import torch
    except ImportError as error:
        raise EmbeddingError(f"{error}. Install the extra packages: pip install -e '.[embeddings]' in the folder of VisionRigor") from error
    # Training stops before it has fully converged. With float32, rounding then depends on the order
    # of the images and changes a few decisions in a thousand. With float64 it does not.
    kind = getattr(torch, CLASSIFIER["precision"])
    threads = torch.get_num_threads()
    torch.set_num_threads(min(CLASSIFIER["threads"], os.cpu_count() or 1))
    try:
        features, target = torch.tensor(X, dtype=kind) * CLASSIFIER["feature_scale"], torch.tensor(labels)
        weights = torch.zeros(X.shape[1], classes, dtype=kind, requires_grad=True)
        bias = torch.zeros(classes, dtype=kind, requires_grad=True)
        optimizer = torch.optim.LBFGS([weights, bias], max_iter=CLASSIFIER["max_iterations"], line_search_fn="strong_wolfe")

        def loss():
            optimizer.zero_grad()
            value = torch.nn.functional.cross_entropy(features @ weights + bias, target) + CLASSIFIER["l2"] * (weights**2).sum()
            value.backward()
            return value

        optimizer.step(loss)
        with torch.no_grad():
            return torch.softmax(torch.tensor(queries, dtype=kind) * CLASSIFIER["feature_scale"] @ weights + bias, 1).numpy()
    finally:
        torch.set_num_threads(threads)


def examples_per_class(labels: np.ndarray, pictures: np.ndarray, classes: int) -> np.ndarray:
    """Different pictures of every class. Copies count once."""
    return np.bincount(np.unique(np.stack([pictures, labels]), axis=1)[1], minlength=classes)


def out_of_fold(X: np.ndarray, labels: np.ndarray, classes: int, pictures: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Judge every image with a classifier that saw neither it nor a copy of it.

    `pictures` numbers the different pictures from 0. Returns the probabilities, and for every
    image how many examples of its assigned class that classifier was trained on.
    """
    folds = np.random.default_rng(seed).permutation(pictures.max() + 1)[pictures] % CLASSIFIER["folds"]
    probabilities, examples = np.zeros((len(X), classes)), np.zeros(len(X), int)
    for fold in np.unique(folds):
        inside = folds == fold
        probabilities[inside] = train_and_predict(X[~inside], labels[~inside], classes, X[inside])
        examples[inside] = examples_per_class(labels[~inside], pictures[~inside], classes)[labels[inside]]
    return probabilities, examples


def decide(assigned: np.ndarray, probabilities: np.ndarray, examples: np.ndarray, keep: float, mislabel: float) -> np.ndarray:
    """The reason for every image. `DECISION` gives the group it belongs to."""
    top, same = probabilities.max(1), probabilities.argmax(1) == assigned
    cases = [examples < CLASSIFIER["min_examples"], same & (top >= keep), same, top >= mislabel]
    return np.select(cases, [FEW, AGREES, WEAK, OTHER], default=DOUBT)


# --- Copies ----------------------------------------------------------------------


def side(source: Source, X: np.ndarray, prints: dup.FingerprintCache, name: str) -> dup.Side:
    pairs = source.pairs
    return dup.Side(name, [p.image_path for p in pairs], [p.original_label for p in pairs], [p.image_sha256 for p in pairs], X, prints)


def number_pictures(images: dup.Side, neighbours: np.ndarray | None = None) -> np.ndarray:
    """The same number for all copies of a picture, whatever their class: 0, 1, 2 ..."""
    parent = list(range(len(images.paths)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    place = {path: i for i, path in enumerate(images.paths)}
    for row in dup.find_matches(images, nearest=neighbours):
        if row["match_type"] in COPIES:
            a, b = sorted((root(place[row["image_a"]]), root(place[row["image_b"]])))
            parent[b] = a
    return np.unique([root(i) for i in range(len(parent))], return_inverse=True)[1]


def copies_in_reference(reference: dup.Side, images: dup.Side) -> dict[str, dict]:
    """Images whose picture is also in the reference, by path, with the most certain match."""
    found: dict[str, dict] = {}
    for row in dup.find_matches(reference, images):  # most certain first
        if row["match_type"] in COPIES:
            found.setdefault(row["image_b"], {
                "match_type": row["match_type"], "image_path": row["image_b"], "image_sha256": row["sha256_b"], "assigned_class": row["class_b"],
                "image_in_reference": row["image_a"], "class_in_reference": row["class_a"], "different_class": row["different_class"],
            })  # fmt: skip
    return found


# --- Tables ----------------------------------------------------------------------


def decision_rows(data: Source, names: list[str], assigned: np.ndarray, probabilities: np.ndarray, examples: np.ndarray, anomaly: np.ndarray,
                  left_out: dict[str, dict], keep: float, mislabel: float) -> list[dict]:  # fmt: skip
    """One row per judged image, least confidence in the assigned class first."""
    n = np.arange(len(assigned))
    reasons = decide(assigned, probabilities, examples, keep, mislabel)
    own = np.where(examples > 0, probabilities[n, assigned], np.nan)
    rows = []
    for i in np.lexsort((data.tiebreak, own)):  # unknown values come last
        pair = data.pairs[i]
        if pair.image_path in left_out:
            continue
        rows.append(
            {"decision": DECISION[reasons[i]], "reason": str(reasons[i]), "image_path": pair.image_path, "image_sha256": pair.image_sha256,
             "class_id": pair.class_id, "assigned_class": pair.original_label, "predicted_class": names[probabilities[i].argmax()],
             "assigned_class_probability": "" if np.isnan(own[i]) else round(float(own[i]), 6), "max_probability": round(float(probabilities[i].max()), 6),
             "anomaly_rank": int(anomaly[i]), "classifier_rank": len(rows) + 1}
        )  # fmt: skip
    return rows


def order_rows(rows: list[dict], order: str, budget: float) -> list[dict]:
    """Add the overall rank, sort by the chosen order and mark the first `budget` percent.

    The overall rank is the mean of both ranks with equal weights. Classes with too few training
    examples get a low probability only because they are small. Their images come last in the
    overall rank and are never set aside.
    """
    anomaly = {id(r): place for place, r in enumerate(sorted(rows, key=lambda r: r["anomaly_rank"]), start=1)}
    overall = sorted(rows, key=lambda r: (r["reason"] == FEW, anomaly[id(r)] + r["classifier_rank"], r["anomaly_rank"]))
    for place, row in enumerate(overall, start=1):
        row["overall_rank"] = place
    rows = sorted(rows, key=lambda r: r[ORDERS[order][0]])
    left = max(1, round(len(rows) * budget / 100)) if budget else 0
    for row in rows:
        row["set_aside"] = left > 0 and row["reason"] != FEW
        left -= row["set_aside"]
    return rows


def class_rows(rows: list[dict]) -> list[dict]:
    """How much of every class is kept, and how the class shares would change."""
    total, count = len(rows), Counter((r["assigned_class"], r["decision"]) for r in rows)
    kept = sum(r["decision"] == KEEP for r in rows)
    result = []
    for name in sorted({r["assigned_class"] for r in rows}):
        parts = [count[name, d] for d in DECISIONS]
        result.append(
            {"assigned_class": name, "images": sum(parts)} | {d.lower(): n for d, n in zip(DECISIONS, parts)}
            | {"kept_share": round(parts[0] / sum(parts), 4), "share_of_dataset_before": round(sum(parts) / total, 4),
               "share_of_dataset_after": round(parts[0] / kept, 4) if kept else ""}
        )  # fmt: skip
    return sorted(result, key=lambda r: (r["kept_share"], r["assigned_class"]))


def build_summary(config: dict, rows: list[dict], classes: list[dict], excluded: list[dict], notes: list[str]) -> str:
    section, total, count = itertools.count(1), len(rows), Counter(r["decision"] for r in rows)
    if config["reference_images"]:
        origin = f"the {config['reference_images']} images of the reference dataset"
    else:
        origin = f"this dataset itself, in {CLASSIFIER['folds']} parts: each part was judged by a classifier trained on the others"
    out = [
        f"# Automatic filter: {config['dataset']}", "",
        f"- {total} images judged, {len(classes)} classes. The classifier learned from {origin}.",
        f"- KEEP needs a confidence of {config['keep_confidence']}, POSSIBLE_MISLABEL of {config['mislabel_confidence']}.",
        f"- Embedding model: {MODEL['model']}, revision {MODEL['revision'][:10]}", "",
        "**These are suggestions of a model that learned from unverified labels.** No image was moved, changed or relabelled. "
        "Read the last section before you remove anything.", "",
        "*Contains file names of the dataset. Treat it as private.*", "",
        f"## {next(section)}. Decisions", "",
    ]  # fmt: skip
    meaning = {KEEP: "the classifier agrees with the label", MISLABEL: "it is confident of another class. To be checked, not to be relabelled automatically", UNSURE: "it is not confident enough either way"}
    out += table(["Decision", "Images", "Meaning", "List"], [[d, share(count[d], total), meaning[d], f"`{FILES[d]}`"] for d in DECISIONS])
    out += table(["Reason", "Images"], [[reason, n] for reason, n in Counter(r["reason"] for r in rows).most_common()])
    aside = [r for r in rows if r["set_aside"]]
    if aside:
        rank, meaning = ORDERS[config["order"]]
        out += [f"## {next(section)}. Most suspicious images", "",
                f"The first {len(aside)} images by `{rank}`, {meaning} ({config['set_aside_percent']:g}% of the dataset), whatever their decision. They are in `{SET_ASIDE}`. "
                "The share is a budget for review or exclusion that you choose, not an estimate of how many labels are wrong. The list can contain correct images, "
                "and mistakes remain outside it. Leaving it out unseen is a decision to check on your own data first.", ""]  # fmt: skip
        out += table(["Rank", "Image", "Assigned class", "Predicted class", "Decision"],
                     [[r[rank], r["image_path"], r["assigned_class"], r["predicted_class"], r["decision"]] for r in aside[:20]])  # fmt: skip
    out += [f"## {next(section)}. Classes", "", "Classes that lose most come first. The last two columns show how the mix of classes would change if only KEEP were used.", ""]
    out += table(["Class", "Images", "Set aside", *DECISIONS, "Kept", "Share before", "Share after"],
                 [[r["assigned_class"], r["images"], r["set_aside"], *(r[d.lower()] for d in DECISIONS), percent(r["kept_share"], 0), percent(r["share_of_dataset_before"]),
                   percent(r["share_of_dataset_after"] or None)] for r in classes])  # fmt: skip
    suggested = Counter((r["assigned_class"], r["predicted_class"]) for r in rows if r["decision"] == MISLABEL).most_common(15)
    if suggested:
        out += [f"## {next(section)}. Most frequent suggestions", ""] + table(["Assigned class", "Predicted class", "Images"], [[a, b, n] for (a, b), n in suggested])
    if config["reference_images"]:
        out += [f"## {next(section)}. Pictures that are also in the reference", ""]
        different = sum(r["different_class"] for r in excluded)
        out += [f"{len(excluded)} image(s) were left out of all lists above, because the classifier has already seen them with their label. "
                f"{different} of them have another class in the reference, so one of the two labels is wrong or both fit. "
                + (f"See `{EXCLUDED}`." if excluded else ""), ""]  # fmt: skip
    out += [f"## {next(section)}. Before you remove anything", ""] + WARNING + [""]
    out += [f"## {next(section)}. Measured time", ""] + table(["Step", "Time"], [[k, duration(v)] for k, v in config["timings_s"].items()])
    if notes:
        out += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)


# --- Command line ----------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="visionrigor filter", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Keeping only KEEP also drops images that are correct but difficult. That can make a trained model generalize worse.",
    )  # fmt: skip
    add = parser.add_argument
    add("dataset", type=Path, help="directory with one folder per class")
    add("--reference", type=Path, metavar="DIR", help="train the classifier on this dataset instead. Classes are matched by name")
    add("--keep-confidence", type=float, default=0.90, metavar="0-1", help="confidence needed for KEEP (default: %(default)s)")
    add("--mislabel-confidence", type=float, default=0.90, metavar="0-1", help="confidence needed for POSSIBLE_MISLABEL (default: %(default)s)")
    add("--order", choices=ORDERS, default="classifier", help="most suspicious first: by the probability of the assigned class, or combined with how unusual the image looks (default: %(default)s)")
    add("--set-aside", type=float, default=1.0, metavar="PERCENT", help="budget for review or exclusion: list this share of the most suspicious images separately, 0 for none (default: %(default)g)")
    add("--output", type=Path, help="result directory (default: the next results/filter_NNN)")
    add("--class-map", type=Path, metavar="CSV", help="class_id,description: readable names for the class folders")
    add("--seed", type=int, default=42, help="how the dataset is split into parts (default: %(default)s)")
    add_embedding_options(parser)
    args = parser.parse_args(argv)
    check_embedding_options(parser, args)
    if not (0 < args.keep_confidence < 1 and 0 < args.mislabel_confidence < 1):
        parser.error("--keep-confidence and --mislabel-confidence must be between 0 and 1")
    if not 0 <= args.set_aside <= 100:
        parser.error("--set-aside must be between 0 and 100")
    return args


def load(path: Path, class_map: Path | None) -> Source:
    if (path / "config.json").is_file():
        raise ds.DatasetError(f"{path} is a result directory. visionrigor filter needs a directory with one folder per class")
    return Source(path, class_map)


def run(args: argparse.Namespace, make_encoder=None) -> int:
    began, deadline = time.perf_counter(), time.monotonic() + args.max_runtime * 60
    timings, clock = {}, began

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name], clock = round(now - clock, 3), now

    if args.reference and args.reference.resolve() == args.dataset.resolve():
        raise ds.DatasetError("the reference is the dataset itself. Leave --reference out to judge a dataset with its own labels")
    data = load(args.dataset, args.class_map)
    reference = load(args.reference, args.class_map) if args.reference else None
    sources = [data, reference] if reference else [data]
    notes = [f"{p.image_path} was left out: {p.image_error}" for source in sources for p in source.unreadable]
    lap("Dataset discovery and hashing")
    identity = data.identity | ({"reference_directory": str(reference.root)} if reference else {})
    directory = prepare_output(args.output or next_directory(Path("results"), "filter"), identity, KIND)
    print(f"Dataset: {len(data.pairs)} images, {len(data.names)} classes" + (f". Reference: {len(reference.pairs)} images" if reference else ""))
    config = {
        "kind": KIND, "version": __version__, **identity, "dataset": data.name, "source_root": str(data.root),
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "embedding_model": MODEL, "classifier": CLASSIFIER,
        "keep_confidence": args.keep_confidence, "mislabel_confidence": args.mislabel_confidence, "order": args.order, "set_aside_percent": args.set_aside, "fold_seed": args.seed,
        "anomaly_rank": {"combined_from": cs.COMBINED, "combined_weights": "equal"}, "complete": False,
        "platform": f"{platform.platform()} Python {platform.python_version()} numpy {np.__version__}",
    }  # fmt: skip
    write_json(directory / "config.json", config)
    for name in (*FILES.values(), SET_ASIDE, EXCLUDED, CLASSES, "summary.md"):  # results of an earlier run with other settings
        (directory / name).unlink(missing_ok=True)

    files = {sha: path for source in sources for sha, path in source.files().items()}
    store = args.cache or directory.parent / "embedding_cache"
    cache, prints = EmbeddingCache(store), dup.FingerprintCache(store)
    with release_if_model_fails(directory):
        errors, complete = extract(files, cache, make_encoder or (lambda: DinoEncoder(args.device, args.download_model)),
                                   batch_size=args.batch_size, cooldown=args.cooldown, deadline=deadline, prints=prints)  # fmt: skip
    if not complete:
        print("Time limit reached. Embeddings are cached, so running the same command with this --output continues.")
        return 1
    notes += [f"{files[sha].name} was left out: {error}" for sha, error in errors.items()]
    prints.fill({sha: path for sha, path in files.items() if sha in cache.vectors})
    for source in sources:
        source.keep(cache.vectors)
    vectors = [np.stack([cache.vectors[p.image_sha256] for p in source.pairs]) for source in sources]
    lap("Loading or computing embeddings")

    X = vectors[0]
    neighbours = cs.nearest(X, 10)
    scores = cs.score_all(X, data.labels, len(data.names), neighbours)
    anomaly = positions(cs.rank_global(scores["combined"], data.tiebreak))
    lap("Anomaly ranking")

    names = sorted({name for source in sources for name in source.names})
    number = {name: i for i, name in enumerate(names)}
    assigned, *known = (np.array([number[p.original_label] for p in source.pairs]) for source in sources)
    images = side(data, X, prints, "dataset")
    if reference:
        shown = side(reference, vectors[1], prints, "reference")
        left_out, pictures = copies_in_reference(shown, images), np.unique(shown.pixel_keys(), return_inverse=True)[1]
        lap("Search for copies")
        examples = examples_per_class(known[0], pictures, len(names))[assigned]
        probabilities = train_and_predict(vectors[1], known[0], len(names), X)
    else:
        left_out, pictures = {}, number_pictures(images, neighbours)
        lap("Search for copies")
        probabilities, examples = out_of_fold(X, assigned, len(names), pictures, args.seed)
    lap("Training and prediction")

    rows = decision_rows(data, names, assigned, probabilities, examples, anomaly, left_out, args.keep_confidence, args.mislabel_confidence)
    if not rows:
        raise ds.DatasetError("every picture of the dataset is also in the reference, so nothing can be judged independently")
    rows = order_rows(rows, args.order, args.set_aside)
    classes, aside = class_rows(rows), [r for r in rows if r["set_aside"]]
    for entry in classes:
        entry["set_aside"] = sum(r["assigned_class"] == entry["assigned_class"] for r in aside)
    for decision, name in FILES.items():
        write_csv(directory / name, [r for r in rows if r["decision"] == decision], COLUMNS)
    if args.set_aside:
        write_csv(directory / SET_ASIDE, aside, COLUMNS)
    write_csv(directory / CLASSES, classes)
    if reference:
        write_csv(directory / EXCLUDED, list(left_out.values()),
                  ["match_type", "image_path", "image_sha256", "assigned_class", "image_in_reference", "class_in_reference", "different_class"])  # fmt: skip
    lap("Writing tables")
    count = Counter(r["decision"] for r in rows)
    config |= {"complete": True, "images": len(rows), "reference_images": len(reference.pairs) if reference else None, "copies_left_out": len(left_out),
               "decisions": {d: count[d] for d in DECISIONS}, "set_aside": len(aside), "timings_s": timings, "total_s": round(time.perf_counter() - began, 1),
               "peak_process_memory_mb": round(peak_memory() / 1e6)}  # fmt: skip
    write_json(directory / "config.json", config)
    (directory / "summary.md").write_text(build_summary(config, rows, classes, list(left_out.values()), notes), encoding="utf-8")

    print()
    for decision in DECISIONS:
        print(f"  {decision:<19}{share(count[decision], len(rows)):<22}{directory / FILES[decision]}")
    if args.set_aside:
        print(f"\n  Set aside          {f'{len(aside)} ({args.set_aside:g}% budget)':<22}{directory / SET_ASIDE}")
    if left_out:
        print(f"  {len(left_out)} image(s) are also in the reference and were left out: {directory / EXCLUDED}")
    print(f"\nReport: {directory / 'summary.md'}")
    print("These are suggestions, no image was changed. Do not relabel automatically, and read the last part of the report before you remove images.")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))
