"""Compare rankings with public reference labels. Reads a folder written by prepare.py.

    python benchmarks/run.py datasets/cifar10h

Runs `visionrigor filter` with its default settings, ranks the same out-of-fold probabilities
with cleanlab, and writes results.json and report.md. No setting is chosen with the reference labels.
"""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np

from visionrigor import __version__, filtering
from visionrigor.text import percent, table, write_json

BUDGETS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
METHODS = {
    "anomaly": "DINOv2 anomaly ranking", "classifier": "Classifier ranking", "combined": "Combined ranking",
    "cleanlab_issues": "Cleanlab `find_label_issues`", "margin": "Normalized margin",
}  # fmt: skip


# --- Rankings: 1 is the most suspicious image ------------------------------------


def cleanlab_ranks(probabilities: np.ndarray, assigned: np.ndarray, tiebreak: np.ndarray) -> dict[str, np.ndarray]:
    """`find_label_issues` with its default filter: flagged images first. And the normalized margin."""
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    def rank(*keys: np.ndarray) -> np.ndarray:
        result = np.empty(len(assigned), int)
        result[np.lexsort(keys)] = np.arange(1, len(assigned) + 1)
        return result

    flagged = np.zeros(len(assigned), bool)
    flagged[find_label_issues(assigned, probabilities, return_indices_ranked_by="self_confidence", n_jobs=1)] = True
    score = {m: get_label_quality_scores(assigned, probabilities, method=m) for m in ("self_confidence", "normalized_margin")}
    return {"cleanlab_issues": rank(tiebreak, score["self_confidence"], ~flagged), "margin": rank(tiebreak, score["normalized_margin"])}


def rankings(images: Path, output: Path, extra: list[str], make_encoder=None) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Run the filter once and keep its out-of-fold probabilities, which it does not store itself."""
    kept, original = {}, filtering.decision_rows

    def keep(data, names, assigned, probabilities, *rest):
        kept.update(paths=[p.image_path for p in data.pairs], assigned=assigned, probabilities=probabilities, tiebreak=data.tiebreak)
        return original(data, names, assigned, probabilities, *rest)

    filtering.decision_rows = keep
    try:
        if filtering.run(filtering.parse_args([str(images), "--output", str(output / "filter"), *extra]), make_encoder):
            raise SystemExit("The filter did not finish. Run the same command again to continue.")
    finally:
        filtering.decision_rows = original
    rows = {}
    for name in filtering.FILES.values():
        with open(output / "filter" / name, newline="", encoding="utf-8") as file:
            rows |= {r["image_path"]: r for r in csv.DictReader(file)}
    columns = {"anomaly": "anomaly_rank", "classifier": "classifier_rank", "combined": "overall_rank"}
    ranks = {m: np.array([int(rows[p][c]) for p in kept["paths"]]) for m, c in columns.items()}
    try:
        ranks |= cleanlab_ranks(kept["probabilities"], kept["assigned"], kept["tiebreak"])
    except ImportError:
        print("cleanlab is not installed, its rankings are left out")
    return kept["paths"], ranks, np.array([rows[p]["decision"] for p in kept["paths"]])


# --- Measures --------------------------------------------------------------------


def measures(order: np.ndarray, wrong: np.ndarray, weight: np.ndarray) -> dict:
    """Average precision, and precision and recall at every budget. A bootstrap sample is only another weight."""
    w, hit = weight[order], wrong[order] * weight[order]
    found, seen = np.cumsum(hit), np.cumsum(w)
    result = {"average_precision": float((hit * found / np.maximum(seen, 1e-12)).sum() / max(found[-1], 1e-12))}
    for budget in BUDGETS:
        i = min(np.searchsorted(seen, max(1, round(budget * seen[-1]))), len(seen) - 1)
        result[f"precision@{budget}"], result[f"recall@{budget}"] = float(found[i] / seen[i]), float(found[i] / max(found[-1], 1e-12))
    return result


def compare(ranks: dict[str, np.ndarray], state: np.ndarray, classes: np.ndarray, samples: int, seed: int) -> dict:
    """Point estimates and 95% bootstrap intervals, over images and over classes, for the images that were checked."""
    use = state != ""
    wrong, n = (state[use] == "wrong"), int(use.sum())
    number = np.unique(classes[use], return_inverse=True)[1]
    k, generator = number.max() + 1, np.random.default_rng(seed)
    orders = {m: np.argsort(r[use], kind="stable") for m, r in ranks.items()}
    result = {"images": n, "wrong": int(wrong.sum()), "random": float(wrong.mean()), "methods": {m: measures(o, wrong, np.ones(n)) for m, o in orders.items()}}
    draws = {"images": lambda: generator.multinomial(n, np.full(n, 1 / n)), "classes": lambda: generator.multinomial(k, np.full(k, 1 / k))[number]}
    for kind, draw in draws.items():
        values = {m: [] for m in orders}
        for _ in range(samples):
            weight = draw().astype(float)
            for m, order in orders.items():
                values[m].append(measures(order, wrong, weight)["average_precision"])
        for m, v in values.items():
            result["methods"][m][f"average_precision_95_{kind}"] = [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return result


def kept_images(decision: np.ndarray, state: np.ndarray) -> dict:
    """What is left if only the images with the decision KEEP are used."""
    keep, wrong = (decision == filtering.KEEP)[state != ""], (state == "wrong")[state != ""]
    return {"share_of_images": float(keep.mean()), "wrong_among_them": float(wrong[keep].mean()) if keep.any() else None, "other_images_lost": float((~keep)[~wrong].mean())}


def report(name: str, results: dict[str, dict]) -> str:
    out = [f"# {name}", "", f"VisionRigor {__version__}. Intervals: 95%, bootstrap over images.", ""]
    for reference, r in results.items():
        out += [f"## {reference}", "", f"{r['images']} images, {r['wrong']} wrong ({percent(r['random'])}).", ""]
        rows = [["Random selection", percent(r["random"]), "", *[percent(r["random"])] * 3, "10.0%"]]
        for m, x in r["methods"].items():
            low, high = x["average_precision_95_images"]
            rows.append([METHODS[m], percent(x["average_precision"]), f"{100 * low:.1f}–{100 * high:.1f}", *(percent(x[f"precision@{b}"]) for b in (0.01, 0.05, 0.1)), percent(x["recall@0.1"])])
        out += table(["Ranking", "Average precision", "95%", "Precision at 1%", "at 5%", "at 10%", "Recall at 10%"], rows)
        keep = r["keep"]
        out += [f"KEEP: {percent(keep['share_of_images'])} of the images, {percent(keep['wrong_among_them'])} of them wrong. {percent(keep['other_images_lost'])} of the images that are not wrong are lost.", ""]
    return "\n".join(out)


def run(work: Path, output: Path, *, samples: int = 2000, seed: int = 12, extra: list[str] = (), make_encoder=None) -> dict:
    with open(work / "reference.csv", newline="", encoding="utf-8") as file:
        reference = {r["image"]: r for r in csv.DictReader(file)}
    paths, ranks, decision = rankings(work / "images", output, list(extra), make_encoder)
    if set(paths) != set(reference):
        raise SystemExit("reference.csv and the images do not match. Run prepare.py again.")
    classes = np.array([reference[p]["class_id"] for p in paths])
    columns = [c for c in next(iter(reference.values())) if c not in ("image", "class_id")]
    results = {}
    for c in columns:
        state = np.array([reference[p][c] for p in paths])
        results[c] = compare(ranks, state, classes, samples, seed) | {"keep": kept_images(decision, state)}
    versions = {"visionrigor": __version__} | {p: version(p) for p in ("numpy", "torch", "cleanlab") if _installed(p)}
    write_json(output / "results.json", {"versions": versions, "bootstrap_samples": samples, "bootstrap_seed": seed, "references": results})
    (output / "report.md").write_text(report(work.name, results), encoding="utf-8")
    return results


def _installed(package: str) -> bool:
    try:
        return bool(version(package))
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path, help="folder written by prepare.py")
    parser.add_argument("--output", type=Path, help="result folder (default: WORK/results)")
    parser.add_argument("--samples", type=int, default=2000, help="bootstrap samples (default: %(default)s)")
    args, extra = parser.parse_known_args(argv)  # the rest goes to the filter, for example --download-model
    output = args.output or args.work / "results"
    run(args.work, output, samples=args.samples, extra=extra)
    print(f"\nComparison: {output / 'report.md'}")


if __name__ == "__main__":
    main()
