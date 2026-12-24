"""Compare human annotations with the rankings of a finished audit.

Only images that a person judged count as evidence. Images without an annotation are
reported as unreviewed, never as correct. Recall is not calculated: that would need the
labels of all images to be checked.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from visionrigor import annotations as an
from visionrigor import consistency as cs
from visionrigor.dataset import DatasetError
from visionrigor.review import SELECTION
from visionrigor.runs import Run, key
from visionrigor.text import percent, share, share_ci, table, wilson, write_csv, write_json

AT_K = (10, 20, 30, 50, 100, 200, 500, 1000)
QUALITY = (an.UNASSESSABLE, an.QUALITY)  # confirmed image quality issues
ACTIONABLE = (an.INCORRECT, *QUALITY)
FAIR_COVERAGE = 0.9  # reviewed share of the top K below which methods are not compared
GROUPS = ("top", "control")


# --- Statistics ------------------------------------------------------------------


def difference_interval(a: int, n: int, b: int, m: int) -> tuple[float, float]:
    """95% interval of a/n - b/m, by Newcombe's method from two Wilson intervals."""
    p, q = a / n, b / m
    (low_a, high_a), (low_b, high_b) = wilson(a, n), wilson(b, m)
    return p - q - math.hypot(p - low_a, high_b - q), p - q + math.hypot(high_a - p, q - low_b)


def fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided p-value of Fisher's exact test for a of n against b of m."""
    total, hits = n + m, a + b
    weight = lambda x: math.comb(n, x) * math.comb(m, hits - x)
    observed = weight(a)
    possible = range(max(0, hits - m), min(n, hits) + 1)
    return min(1.0, sum(weight(x) for x in possible if weight(x) <= observed) / math.comb(total, hits))


def ratio_interval(a: int, n: int, b: int, m: int) -> tuple[float, float, float]:
    """Ratio of two rates with its 95% interval. Both counts must be positive."""
    ratio = (a / n) / (b / m)
    spread = 1.96 * math.sqrt(1 / a - 1 / n + 1 / b - 1 / m)
    return ratio, ratio * math.exp(-spread), ratio * math.exp(spread)


# --- Counting --------------------------------------------------------------------


def judged(rows: list[dict], found: dict) -> Counter:
    """How many of these images carry which annotation. None: not reviewed."""
    return Counter(found[key(r)].annotation if key(r) in found else None for r in rows)


def reviewed(count: Counter) -> int:
    return sum(n for label, n in count.items() if label not in (None, an.SKIP))


def actionable(count: Counter) -> int:
    return sum(count[label] for label in ACTIONABLE)


def at_k(run: Run, found: dict) -> list[dict]:
    """For every score and K: what was found among the K most suspicious images."""
    result = []
    for method in run.methods:
        order = run.order(method)
        for k in (k for k in AT_K if k <= len(order)):
            count = judged(order[:k], found)
            seen = reviewed(count)
            if not seen:
                continue
            open_images = k - seen
            result.append(
                {
                    "method": method, "k": k, "reviewed": seen, "coverage": seen / k,
                    "incorrect": count[an.INCORRECT], "unassessable": count[an.UNASSESSABLE], "ambiguous": count[an.AMBIGUOUS],
                    "other_quality_issue": count[an.QUALITY], "correct": count[an.CORRECT], "actionable": actionable(count),
                    # With unreviewed images the true value lies between these two.
                    "precision_low": count[an.INCORRECT] / k, "precision_high": (count[an.INCORRECT] + open_images) / k,
                    "actionable_low": actionable(count) / k, "actionable_high": (actionable(count) + open_images) / k,
                }
            )  # fmt: skip
    return result


def by_class(run: Run, found: dict) -> list[dict]:
    result = []
    for name in run.classes:
        rows = [r for r in run.rows if r["assigned_class"] == name]
        count = judged(rows, found)
        if reviewed(count):
            result.append(
                {"assigned_class": name, "images": len(rows), "reviewed": reviewed(count), "incorrect": count[an.INCORRECT],
                 "unassessable": count[an.UNASSESSABLE], "ambiguous": count[an.AMBIGUOUS], "other_quality_issue": count[an.QUALITY],
                 "correct": count[an.CORRECT]}
            )  # fmt: skip
    return sorted(result, key=lambda r: (-r["incorrect"], -r["unassessable"], r["assigned_class"]))


def read_selection(path: Path) -> list[dict]:
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error.strerror}") from error
    if not rows or not {"image_sha256", "class_id", "group", "combined_rank"} <= set(rows[0]):
        raise DatasetError(f"{path} is not a selection written by visionrigor review --blind")
    return rows


def compare_groups(selection: list[dict], found: dict) -> dict:
    """The highest-ranked images against a random control group."""
    result: dict = {"groups": {}, "comparison": {}, "cumulative": []}
    groups = {g: sorted((r for r in selection if r["group"] == g), key=lambda r: int(r["combined_rank"])) for g in GROUPS}
    counts = {g: judged(rows, found) for g, rows in groups.items()}
    for g in GROUPS:
        n = reviewed(counts[g])
        result["groups"][g] = {
            "selected": len(groups[g]), "reviewed": n, "skipped": counts[g][an.SKIP],
            "annotated_before": sum(bool(r.get("previous_annotation")) for r in groups[g]),
            **{label: counts[g][label] for label in an.LABELS if label != an.SKIP}, "actionable": actionable(counts[g]),
        }  # fmt: skip
    n, m = (reviewed(counts[g]) for g in GROUPS)
    measures = {"Incorrect label": lambda c: c[an.INCORRECT], "Unassessable": lambda c: c[an.UNASSESSABLE], "Actionable finding": actionable}
    for name, count in measures.items():
        if not n or not m:
            break
        a, b = count(counts["top"]), count(counts["control"])
        entry = {"top": a, "control": b, "difference": a / n - b / m, "difference_interval": difference_interval(a, n, b, m), "p_value": fisher(a, n, b, m)}
        if a and b:
            entry["enrichment"], *entry["enrichment_interval"] = ratio_interval(a, n, b, m)
        entry["images_per_finding"] = {"top": n / a if a else None, "control": m / b if b else None}
        result["comparison"][name] = entry
    for k in (k for k in AT_K if k <= len(groups["top"])):
        count = judged(groups["top"][:k], found)
        result["cumulative"].append({"k": k, "reviewed": reviewed(count), "incorrect": count[an.INCORRECT],
                                     "unassessable": count[an.UNASSESSABLE], "actionable": actionable(count)})  # fmt: skip
    return result


# --- Report ----------------------------------------------------------------------


def _between(low: float, high: float) -> str:
    return percent(low, 0) if abs(high - low) < 1e-9 else f"{percent(low, 0)} to {percent(high, 0)}"


def _method(name: str) -> str:
    return cs.METHODS.get(name, name)


def build_report(run: Run, merged: an.Merged, results: dict) -> str:
    count, total = Counter(results["annotations"]), len(run.rows)
    seen = reviewed(count)
    out = [
        f"# Human review of {run.dataset}", "",
        f"Audit: `{run.directory.name}`, {total} images in {len(run.classes)} classes. Annotation files: {', '.join(results['files'])}.", "",
        "*Contains file names of the dataset. Treat it as private.*", "",
        "## What was reviewed", "",
    ]  # fmt: skip
    out += table(
        ["", "Images", "Share of reviewed"],
        [["**Confirmed label errors** (incorrect label)", count[an.INCORRECT], share(count[an.INCORRECT], seen)],
         ["**Confirmed image quality issues**", sum(count[q] for q in QUALITY), share(sum(count[q] for q in QUALITY), seen)],
         ["of these unassessable", count[an.UNASSESSABLE], ""], ["of these other quality issue", count[an.QUALITY], ""],
         ["Ambiguous", count[an.AMBIGUOUS], share(count[an.AMBIGUOUS], seen)],
         ["Correct label", count[an.CORRECT], share(count[an.CORRECT], seen)],
         ["Reviewed", seen, ""], ["Skipped", count[an.SKIP], ""],
         ["Contradicting annotations, left out", len(merged.conflicts), ""],
         ["Not reviewed", total - seen - count[an.SKIP] - len(merged.conflicts), ""]],
    )  # fmt: skip
    if seen < total:
        out += ["The shares describe the reviewed images only. These were usually not picked at random, so they say nothing about the whole dataset. "
                "Images that were not reviewed are unknown, not correct.", ""]  # fmt: skip
    out += ["\"Actionable\" below means incorrect label, unassessable or other quality issue.", ""]  # fmt: skip

    if results.get("blind"):
        out += _blind_report(results["blind"])

    combined = [r for r in results["at_k"] if r["method"] == "combined"]
    if combined:
        out += ["## Findings by review budget", "", "Images in the order of the combined rank. With gaps in the review, a range shows what is possible.", ""]
        out += table(
            ["Top K", "Reviewed", "Incorrect label", "Unassessable", "Other quality issue", "Precision@K, label errors", "Actionable rate@K"],
            [[r["k"], r["reviewed"], r["incorrect"], r["unassessable"], r["other_quality_issue"], _between(r["precision_low"], r["precision_high"]),
              _between(r["actionable_low"], r["actionable_high"])] for r in combined],
        )  # fmt: skip
        fair = sorted({r["k"] for r in results["at_k"] if r["coverage"] >= FAIR_COVERAGE})
        out += ["## Scoring methods", "",
                f"Confirmed label errors among the top K. A value is only shown if at least {FAIR_COVERAGE:.0%} of that top K was reviewed, because "
                "otherwise a method looks bad only for ranking images that nobody checked. Which images were reviewed depended on earlier rankings, "
                "so this does not show which method is best in general.", ""]  # fmt: skip
        if fair:
            cells = {(r["method"], r["k"]): r for r in results["at_k"]}
            show = lambda r: "n/a" if not r else f"{r['incorrect']} of {r['reviewed']}" if r["coverage"] >= FAIR_COVERAGE else f"n/a ({percent(r['coverage'], 0)} reviewed)"
            out += table(["Score"] + [f"Top {k}" for k in fair], [[_method(m)] + [show(cells.get((m, k))) for k in fair] for m in run.methods])
        else:
            out += ["No top K was reviewed completely enough for any method.", ""]

    if results["classes"]:
        out += ["## Classes", ""]
        out += table(["Class", "Images", "Reviewed", "Incorrect label", "Unassessable", "Ambiguous", "Other quality issue"],
                     [[r["assigned_class"], r["images"], r["reviewed"], r["incorrect"], r["unassessable"], r["ambiguous"], r["other_quality_issue"]] for r in results["classes"]])  # fmt: skip
    wrong = [a for a in merged.annotations.values() if a.annotation == an.INCORRECT]
    if wrong:
        out += ["## Confirmed label errors", ""]
        out += table(["Image", "Assigned class", "Corrected class", "Comment"], [[an._where(a), a.assigned_class, a.corrected_class, a.comment] for a in wrong])
    if results["issues"]:
        out += ["Issue categories noted: " + ", ".join(f"{k} {v}" for k, v in results["issues"].items()) + ".", ""]

    if run.models:
        contradicted = [r for r in run.rows if any(r[m] == "MISMATCH" for m in run.models)]
        c = judged(contradicted, merged.annotations)
        out += ["## Model disagreements", "",
                f"{len(contradicted)} images were contradicted by at least one vision-language model. These are answers of models, not findings. "
                f"Of {reviewed(c)} that were reviewed, {c[an.INCORRECT]} have a confirmed wrong label.", ""]  # fmt: skip

    out += ["## Annotation quality", "",
            f"{merged.repeated} annotation(s) were given more than once with the same result, {len(merged.unmatched)} belong to no image of this audit.", ""]  # fmt: skip
    if merged.conflicts:
        out += ["**Contradicting annotations.** None of them is used. Correct the files, or let later files win with `--prefer-last`.", ""]
        out += table(["Image", "Class", "Annotations"], [[an._where(g[0]), g[0].assigned_class, "; ".join(f"{a.annotation} ({a.source})" for a in g)] for g in merged.conflicts.values()])
    if results["inconsistencies"]:
        out += ["**Possible slips.** They are used as they are. Please check them.", ""]
        out += table(["Image", "Class", "Comment", "Why"], [[an._where(a), a.assigned_class, a.comment, why] for a, why in results["inconsistencies"]])
    if merged.unmatched:
        shown = ", ".join(an._where(a) for a in merged.unmatched[:5])
        out += [f"Not matched, for example: {shown}.", ""]
    out += [f"- {note}" for note in merged.notes] + [""] if merged.notes else []
    return "\n".join(out)


def _blind_report(blind: dict) -> list[str]:
    top, control = (blind["groups"][g] for g in GROUPS)
    out = ["## Blind review: highest-ranked images against a random control group", ""]
    names = [label for label in an.LABELS if label != an.SKIP]
    out += table(
        ["", "Highest-ranked", "Random control"],
        [["Selected", top["selected"], control["selected"]], ["Reviewed", top["reviewed"], control["reviewed"]], ["of these annotated earlier", top["annotated_before"], control["annotated_before"]]]
        + [[name, share_ci(top[name], top["reviewed"]), share_ci(control[name], control["reviewed"])] for name in names]
        + [["Actionable", share_ci(top["actionable"], top["reviewed"]), share_ci(control["actionable"], control["reviewed"])]],
    )  # fmt: skip
    out += ["Brackets: 95% Wilson intervals.", ""]
    if not blind["comparison"]:
        return out + ["Not both groups have been reviewed yet, so there is nothing to compare.", ""]
    body = []
    for name, e in blind["comparison"].items():
        low, high = e["difference_interval"]
        if "enrichment" in e:
            few = " (few cases)" if min(e["top"], e["control"]) < 5 else ""
            ratio = f"{e['enrichment']:.1f} [{e['enrichment_interval'][0]:.1f}–{e['enrichment_interval'][1]:.1f}]{few}"
        else:
            ratio = "not meaningful, a group has none"
        per = lambda g: f"{e['images_per_finding'][g]:.1f}" if e["images_per_finding"][g] else "none found"
        body.append([name, f"{100 * e['difference']:+.0f} points [{100 * low:+.0f} to {100 * high:+.0f}]", ratio, f"{e['p_value']:.3g}", per("top"), per("control")])
    out += table(["Rate", "Difference, top minus control", "Enrichment", "Fisher p", "Images per finding, top", "Images per finding, control"], body)
    out += table(["Highest-ranked", "Reviewed", "Incorrect label", "Unassessable", "Actionable"],
                 [[f"Top {r['k']}", r["reviewed"], r["incorrect"], r["unassessable"], r["actionable"]] for r in blind["cumulative"]])  # fmt: skip
    m = control["reviewed"]
    if m and not control[an.INCORRECT]:
        out += [f"No label error among {m} random images does not mean there are none: a true rate of up to {percent(wilson(0, m)[1], 0)} would still be compatible with it.", ""]
    out += ["The samples are small, so the intervals matter more than the percentages. The control group was drawn from the images outside the "
            "highest-ranked group. The result holds for this dataset, this score and this reviewer, and is no estimate of recall.", ""]  # fmt: skip
    return out


# --- Command line ----------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="visionrigor evaluate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("run", type=Path, help="result directory of visionrigor audit")
    add("--annotations", type=Path, nargs="+", required=True, metavar="CSV", help="one or more exports of the review page")
    add("--selection", type=Path, metavar="CSV", help=f"blind review selection (default: {SELECTION} in the run, if there is one)")
    add("--output", type=Path, metavar="DIR", help="where to write the evaluation (default: evaluation/ in the run)")
    add("--prefer-last", action="store_true", help="if annotations contradict each other, use the one in the last file")
    return parser.parse_args(argv)


def _keep_previous(path: Path, annotations: list[an.Annotation]) -> str | None:
    """Rename an existing merged file if replacing it would lose or change a judgement."""
    if not path.exists():
        return None
    old, _ = an.read(path)
    new = {a.key: (a.verdict(), a.comment) for a in annotations}
    if all(new.get(a.key) == (a.verdict(), a.comment) for a in old):
        return None
    number = 1
    while (backup := path.with_name(f"{path.stem}.previous_{number}.csv")).exists():
        number += 1
    path.rename(backup)
    return backup.name


def run(args: argparse.Namespace) -> int:
    audit = Run(args.run)
    files, problems = [], []
    for path in args.annotations:
        rows, bad = an.read(path)
        files.append(rows)
        problems += bad
    merged = an.merge(files, audit, args.prefer_last)
    merged.notes += problems
    if merged.by_path:
        merged.notes.append(f"{merged.by_path} annotation(s) come from an old export without content hashes. They were matched by path and class, "
                            "which is only right if the files belong to this dataset")  # fmt: skip
    if not merged.annotations and not merged.conflicts:
        raise DatasetError("none of the annotations belongs to an image of this audit")
    found = merged.annotations
    selection = args.selection or (args.run / SELECTION if (args.run / SELECTION).exists() else None)
    results = {
        "files": [p.name for p in args.annotations],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "annotations": judged(audit.rows, found),
        "at_k": at_k(audit, found),
        "classes": by_class(audit, found),
        "issues": dict(Counter(a.issue for a in found.values() if a.issue).most_common()),
        "inconsistencies": an.inconsistencies(list(found.values()), audit.classes),
        "blind": compare_groups(read_selection(selection), found) if selection else None,
    }
    directory = args.output or args.run / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    ordered = sorted(found.values(), key=lambda a: (a.assigned_class, a.image_path, a.image_sha256))
    backup = _keep_previous(directory / "annotations_merged.csv", ordered)
    if backup:
        merged.notes.append(f"the merged annotations of an earlier evaluation differ and were kept as {backup}")
    an.write(directory / "annotations_merged.csv", ordered)
    if merged.conflicts:
        rows = [a.__dict__ for group in merged.conflicts.values() for a in group]
        write_csv(directory / "annotation_conflicts.csv", rows, an.COLUMNS)
    else:
        (directory / "annotation_conflicts.csv").unlink(missing_ok=True)
    (directory / "evaluation.md").write_text(build_report(audit, merged, results), encoding="utf-8")
    stored = results | {
        "annotations": {label or "not reviewed": n for label, n in results["annotations"].items()},
        "inconsistencies": [{"image": an._where(a), "why": why} for a, why in results["inconsistencies"]],
        "conflicts": len(merged.conflicts), "repeated": merged.repeated, "unmatched": len(merged.unmatched), "notes": merged.notes,
    }  # fmt: skip
    write_json(directory / "evaluation.json", stored)

    count = results["annotations"]
    print(f"Reviewed {reviewed(count)} of {len(audit.rows)} images: {count[an.INCORRECT]} incorrect labels, {count[an.UNASSESSABLE]} unassessable, "
          f"{count[an.AMBIGUOUS]} ambiguous, {count[an.QUALITY]} other quality issues, {count[an.CORRECT]} correct")  # fmt: skip
    if merged.conflicts:
        print(f"warning: {len(merged.conflicts)} image(s) with contradicting annotations were left out, see annotation_conflicts.csv")
    if results["inconsistencies"]:
        print(f"warning: {len(results['inconsistencies'])} annotation(s) look like slips, see the report")
    if merged.unmatched:
        print(f"warning: {len(merged.unmatched)} annotation(s) belong to no image of this audit")
    for note in merged.notes:
        print(f"note: {note}")
    print(f"Report: {directory / 'evaluation.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))
