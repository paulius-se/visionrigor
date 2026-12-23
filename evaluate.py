"""Recalculate predictions.csv and summary.md of an experiment without any inference.

Usage: python evaluate.py results/experiment_001 [--aliases aliases.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dataset import (
    HUMAN,
    NEGATIVE_CONFUSABLE,
    NEGATIVE_RANDOM,
    ORIGINAL,
    DatasetError,
    Pair,
    load_aliases,
    normalize,
    read_manifest,
)

DECISIVE = ("MATCH", "MISMATCH")
OUTCOMES = ("MATCH", "MISMATCH", "UNCERTAIN", "UNASSESSABLE", "UNRESOLVED", "INVALID", "FAILED")
NOT_RUN = "NOT_RUN"
PREVALENCES = (0.005, 0.01, 0.02, 0.05, 0.10)
SCALES = (100, 1_000, 10_000, 100_000, 360_000)
LIST_LIMIT = 10
CACHE_SLACK = 8  # tolerance in tokens when judging prompt cache reuse


# --- Outcomes --------------------------------------------------------------------


def match_subject(subject: str, expected: str, known_labels: list[str], aliases: dict[str, str]) -> str:
    """Compare an independently named subject with an expected label, deterministically.

    MISMATCH is only returned when the subject is itself a known label of the dataset.
    Any other free text is UNRESOLVED: "red apple" or "fruit" does not contradict "apple".
    """

    def canonical(text: str) -> str:
        key = normalize(text)
        return aliases.get(key, key)

    name = canonical(subject)
    if name in ("uncertain", "unassessable"):
        return name.upper()
    if name == canonical(expected):
        return "MATCH"
    if name in {canonical(label) for label in known_labels}:
        return "MISMATCH"
    return "UNRESOLVED"


def outcome_of(record: dict | None, pair: Pair, known_labels: list[str], aliases: dict[str, str]) -> str:
    if record is None:
        return NOT_RUN
    if record["status"] == "invalid_response":
        return "INVALID"
    if record["status"] != "ok":
        return "FAILED"
    if record["strategy"] == "direct":
        return record["parsed"]["verdict"]
    return match_subject(record["parsed"]["subject"], pair.expected_label, known_labels, aliases)


# --- Metrics ---------------------------------------------------------------------


def ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def wilson(part: int, whole: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval. Stays informative at 0/n and n/n."""
    if not whole:
        return None
    p = part / whole
    centre = p + z * z / (2 * whole)
    margin = z * math.sqrt(p * (1 - p) / whole + z * z / (4 * whole * whole))
    scale = 1 + z * z / whole
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def detection_metrics(rows: list[tuple[str, str]]) -> dict:
    """Mismatch detection from (reference, outcome) rows. MISMATCH is the positive class.

    Everything that is not a MISMATCH answer on a mismatched pair counts as missed,
    including abstentions, unresolved answers, invalid responses and failures.
    References UNCERTAIN and UNASSESSABLE are not part of the binary metrics.
    NOT_RUN rows are ignored: they describe the experiment, not the model.
    """
    rows = [(ref, out) for ref, out in rows if out != NOT_RUN]
    positives = [out for ref, out in rows if ref == "MISMATCH"]
    negatives = [out for ref, out in rows if ref == "MATCH"]
    tp, fp = positives.count("MISMATCH"), negatives.count("MISMATCH")
    missed_as_match, tn = positives.count("MATCH"), negatives.count("MATCH")
    binary = positives + negatives
    decisive = sum(out in DECISIVE for out in binary)
    blank = [out for ref, out in rows if ref == "UNASSESSABLE"]
    said_blank = [ref for ref, out in rows if out == "UNASSESSABLE"]
    return {
        "n": len(binary),
        "positives": len(positives),
        "negatives": len(negatives),
        "tp": tp,
        "fp": fp,
        "fn": len(positives) - tp,
        "tn": tn,
        "missed_as_match": missed_as_match,
        "decisive": decisive,
        "abstained": sum(out in ("UNCERTAIN", "UNASSESSABLE") for out in binary),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, len(positives)),
        "fnr": ratio(len(positives) - tp, len(positives)),
        "fpr": ratio(fp, len(negatives)),
        "decisive_accuracy": ratio(tp + tn, decisive),
        "coverage": ratio(decisive, len(binary)),
        "abstention_rate": ratio(sum(out in ("UNCERTAIN", "UNASSESSABLE") for out in binary), len(binary)),
        "unassessable_n": len(blank),
        "unassessable_found": blank.count("UNASSESSABLE"),
        "unassessable_called_mismatch": blank.count("MISMATCH"),
        "unassessable_predicted": len(said_blank),
        "unassessable_correct": said_blank.count("UNASSESSABLE"),
    }


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float | None:
    flagged_true = recall * prevalence
    flagged = flagged_true + fpr * (1 - prevalence)
    return flagged_true / flagged if flagged else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def performance(records: list[dict], shared_tokens: int = 0) -> dict:
    """Runtime statistics of one model and strategy, from inference records.

    Latency and throughput cover answered requests (valid or invalid) that were computed
    from scratch. Failed requests count towards total runtime and failure rate only.
    Unreadable images never became a request.
    """
    requests = [r for r in records if r["status"] != "image_error"]
    answered = [r for r in requests if r["status"] in ("ok", "invalid_response")]
    # Ollama can reuse a cached prompt, for example when an experiment is repeated. Such
    # requests are unrealistically cheap. If all were cached, there is no valid latency.
    fresh = [r for r in answered if not _image_was_cached(r, shared_tokens)]
    walls = [r["wall_s"] for r in fresh]
    mean = statistics.fmean(walls) if walls else None
    images = len({r["image_sha256"] for r in requests})
    per_image = mean * len(requests) / images if mean else None
    speeds = [r["tokens_per_s"] for r in answered if r.get("tokens_per_s")]
    return {
        "requests": len(requests),
        "images": images,
        "image_errors": len(records) - len(requests),
        "cached": len(answered) - len(fresh),
        "total_s": sum(r["wall_s"] for r in requests),
        "mean_s": mean,
        "median_s": percentile(walls, 0.5),
        "p95_s": percentile(walls, 0.95),
        "s_per_image": per_image,
        "images_per_min": 60 / per_image if per_image else None,
        "invalid_rate": ratio(sum(r["status"] == "invalid_response" for r in requests), len(requests)),
        "failure_rate": ratio(sum(r["status"] == "request_failed" for r in requests), len(requests)),
        "retries": sum(r["retry_count"] for r in requests),
        "tokens_per_s": statistics.median(speeds) if speeds else None,
    }


def shared_prompt_tokens(records: list[dict]) -> int:
    """Prompt tokens before the image, such as a system prompt. All requests of a model
    share them and may reuse them, so they do not mean that an image was cached."""
    usage = [(r["cached_prompt_tokens"], r["prompt_tokens"]) for r in records if r.get("cached_prompt_tokens") is not None]
    return min((cached for cached, prompt in usage if prompt - cached > CACHE_SLACK), default=0)


def _image_was_cached(record: dict, shared_tokens: int) -> bool:
    cached, prompt = record.get("cached_prompt_tokens"), record.get("prompt_tokens")
    if not cached or not prompt:
        return False
    exact_repeat = prompt - cached <= CACHE_SLACK
    return exact_repeat or cached > shared_tokens + CACHE_SLACK


# --- Loading ---------------------------------------------------------------------


def read_records(path: Path) -> list[dict]:
    """Read JSONL, skipping a line that was cut off by a crash."""
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    return records


def load_experiment(directory: Path) -> tuple[dict, list[Pair], list[dict]]:
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        pairs = read_manifest(directory / "manifest.csv")
    except (OSError, ValueError, TypeError) as error:
        raise DatasetError(f"{directory} is not a readable experiment directory: {error}") from error
    return config, pairs, read_records(directory / "predictions.jsonl")


def join(config: dict, pairs: list[Pair], records: list[dict], aliases: dict[str, str]) -> list[dict]:
    """One row per pair, model and strategy. A later record replaces an earlier failure."""
    index = {}
    for record in records:
        if record["record_type"] == "inference":
            image = record["image_sha256"] or record["image_path"]
            index[(record["model"], record["strategy"], image, record["expected_label"])] = record
    rows = []
    for model in config["models"]:
        for strategy in config["strategies"]:
            for pair in pairs:
                label = pair.expected_label if strategy == "direct" else None
                record = index.get((model["name"], strategy, pair.image_sha256 or pair.image_path, label))
                rows.append(
                    {
                        "pair": pair,
                        "model": model["name"],
                        "strategy": strategy,
                        "record": record,
                        "outcome": outcome_of(record, pair, config["known_labels"], aliases),
                    }
                )
    return rows


# --- predictions.csv -------------------------------------------------------------


def write_predictions_csv(path: Path, rows: list[dict]) -> None:
    columns = ["pair_id", "image_path", "pair_type", "original_label", "expected_label", "assumed_reference", "ground_truth", "model", "strategy", "outcome", "answer", "evidence", "status", "validation", "error", "raw_response", "wall_s", "generated_tokens", "tokens_per_s", "retry_count", "original_size", "submitted_size", "prompt_version", "image_sha256"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for row in rows:
            pair, record = row["pair"], row["record"] or {}
            parsed = record.get("parsed") or {}
            values = {c: getattr(pair, c) for c in columns if hasattr(pair, c)}
            values |= {c: record[c] for c in columns if c in record and c not in values}
            values |= {
                "model": row["model"],
                "strategy": row["strategy"],
                "outcome": row["outcome"],
                "answer": parsed.get("verdict") or parsed.get("subject", ""),
                "evidence": parsed.get("evidence", ""),
            }
            for key in ("original_size", "submitted_size"):
                values[key] = "x".join(map(str, record.get(key) or []))
            writer.writerow(values)


# --- summary.md ------------------------------------------------------------------


def _text(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(_text(cell) for cell in row) + " |" for row in rows] + [""]


def _number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _percent(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def _share(part: int, whole: int) -> str:
    """Percentage with its counts, for example 95.0% (19/20)."""
    return "n/a" if not whole else f"{_percent(part / whole)} ({part}/{whole})"


def _share_ci(part: int, whole: int) -> str:
    if not whole:
        return "n/a"
    low, high = wilson(part, whole)
    return f"{_share(part, whole)} [{100 * low:.0f}–{100 * high:.0f}]"


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    for limit, divisor, unit in ((90, 1, "s"), (5400, 60, "min"), (172800, 3600, "h")):
        if seconds < limit:
            return f"{seconds / divisor:.1f} {unit}"
    return f"{seconds / 86400:.1f} days"


def _groups(rows: list[dict]) -> list[tuple[str, list[tuple[str, str]]]]:
    """Reference groups with (reference, outcome) rows. Synthetic and human never mix."""

    def select(*kinds: str) -> list[tuple[str, str]]:
        return [
            (r["pair"].ground_truth or r["pair"].assumed_reference, r["outcome"])
            for r in rows
            if r["pair"].pair_type in kinds
        ]

    present = {r["pair"].pair_type for r in rows}
    groups = []
    if HUMAN in present:
        groups.append(("human-verified", select(HUMAN)))
    if NEGATIVE_RANDOM in present:
        groups.append(("synthetic, random", select(ORIGINAL, NEGATIVE_RANDOM)))
    if NEGATIVE_CONFUSABLE in present:
        groups.append(("synthetic, confusable", select(ORIGINAL, NEGATIVE_CONFUSABLE)))
    return groups


def _detection_table(by_config: dict, wanted) -> list[str]:
    body = []
    for (model, strategy), rows in by_config.items():
        for name, group in _groups(rows):
            if not wanted(name):
                continue
            m = detection_metrics(group)
            body.append(
                [
                    model,
                    strategy,
                    name,
                    _share_ci(m["tp"], m["tp"] + m["fp"]),
                    _share_ci(m["tp"], m["positives"]),
                    _share(m["fn"], m["positives"]),
                    _share(m["missed_as_match"], m["positives"]),
                    _share_ci(m["fp"], m["negatives"]),
                    _share(m["tp"] + m["tn"], m["decisive"]),
                    _share(m["abstained"], m["n"]),
                    _share(m["decisive"], m["n"]),
                ]
            )
    header = (
        "Model|Strategy|Reference|Precision [95% CI]|Recall [95% CI]|FNR|Missed as MATCH|FPR [95% CI]"
        "|Decisive accuracy|Abstention|Coverage"
    )
    return _table(header.split("|"), body)


def _review_list(title: str, note: str, rows: list[dict], total_configs: int) -> list[str]:
    """Pairs with the configurations that gave this result, most widely shared first."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["pair"].pair_id].append(row)
    ordered = sorted(grouped.values(), key=lambda g: (-len(g), g[0]["pair"].pair_id))
    lines = [f"### {title} ({len(ordered)})", ""] + ([note, ""] if note else [])
    for group in ordered[:LIST_LIMIT]:
        pair = group[0]["pair"]
        details = []
        for row in group:
            record = row["record"] or {}
            parsed = record.get("parsed") or {}
            # Without structured output a model can put any JSON value here, not only text.
            extra = str(parsed.get("evidence") or parsed.get("subject") or record.get("error") or "")
            extra = f" ({extra})" if extra and extra.upper() != row["outcome"] else ""
            details.append(f"{row['model']}/{row['strategy']} {row['outcome']}{extra}")
        reference = f", verified {pair.ground_truth}" if pair.ground_truth else ""
        lines.append(
            f"- `{pair.image_path}` vs \"{pair.expected_label}\"{reference}: "
            f"{len(group)} of {total_configs} configurations. {'; '.join(details)}"
        )
    if not ordered:
        lines.append("None.")
    elif len(ordered) > LIST_LIMIT:
        lines.append(f"- … {len(ordered) - LIST_LIMIT} more in predictions.csv")
    return lines + [""]


def build_summary(config: dict, pairs: list[Pair], records: list[dict], rows: list[dict]) -> str:
    by_config: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_config[(row["model"], row["strategy"])].append(row)
    timed = defaultdict(list)
    latest = {r["cache_key"]: r for r in records if r["record_type"] == "inference"}
    for record in latest.values():
        timed[(record["model"], record["strategy"])].append(record)
    shared = {
        model["name"]: shared_prompt_tokens([r for r in latest.values() if r["model"] == model["name"]])
        for model in config["models"]
    }
    perf = {key: performance(timed[key], shared[key[0]]) for key in by_config}
    smoke = {r["model"]: r for r in records if r["record_type"] == "smoke_test"}  # latest per model
    has_human = any(p.ground_truth for p in pairs)
    has_negatives = any(p.pair_type in (NEGATIVE_RANDOM, NEGATIVE_CONFUSABLE) for p in pairs)
    kinds = Counter(p.pair_type for p in pairs)
    images = len({p.image_sha256 or p.image_path for p in pairs})
    settings = config["inference"]
    size = config["preprocessing"]["max_image_size"]

    out = ["# VisionRigor experiment summary", ""]
    out += [
        f"- Source: {config['source']['kind']}, {images} unique images, {len(pairs)} image-text pairs "
        f"({', '.join(f'{count} {kind}' for kind, count in kinds.items())})",
        f"- Classes: {', '.join(c['label'] + ' (' + str(c['selected']) + ')' for c in config['classes'])}",
        f"- Images submitted at: {'original resolution' if not size else f'max {size} px'}",
        f"- Inference: temperature {settings['options']['temperature']}, context {settings['options']['num_ctx']}, "
        f"max {settings['options']['num_predict']} tokens, thinking off, explanations "
        f"{'on' if settings['explain'] else 'off'}, seed {config['seed']}, Ollama {config['ollama_version']}",
        "",
    ]
    if has_human:
        out += ["Reference results use the human-verified `ground_truth` values of the manifest.", ""]
    if not has_human or kinds[ORIGINAL]:
        out += [
            "**No verified labels are available for pairs without `ground_truth`.** Their figures show "
            "agreement with assumed labels, not model accuracy: dataset labels may be wrong, and an image may "
            "genuinely fit more than one label.",
            "",
        ]
    notes = list(config.get("warnings", []))
    for key, group in by_config.items():
        missing = sum(r["outcome"] == NOT_RUN for r in group)
        if missing:
            notes.append(f"{key[0]} / {key[1]}: {missing} of {len(group)} pairs not evaluated yet")
        if perf[key]["cached"]:
            notes.append(
                f"{key[0]} / {key[1]}: {perf[key]['cached']} request(s) were answered from Ollama's prompt cache "
                "and are left out of latency and throughput"
            )
        if perf[key]["image_errors"]:
            notes.append(f"{key[0]} / {key[1]}: {perf[key]['image_errors']} unreadable image(s) counted as failed")
    for name, record in smoke.items():
        if not record["ok"]:
            notes.append(f"{name}: skipped, smoke test failed: {record['error']}")
        notes += [f"{name}: {text}" for text in record["fallbacks"] + record["warnings"]]
    if notes:
        out += ["Notes:", ""] + [f"- {_text(note)}" for note in notes] + [""]

    # Comparison
    body = []
    for key, group in by_config.items():
        p = perf[key]
        for name, reference_rows in _groups(group) or [("none", [])]:
            m = detection_metrics(reference_rows)
            decided = Counter(r["outcome"] for r in group if r["outcome"] != NOT_RUN)
            coverage = m["coverage"] if reference_rows else ratio(
                decided["MATCH"] + decided["MISMATCH"], decided.total()
            )
            body.append(
                [*key, name, p["requests"], _number(p["median_s"]), _number(p["p95_s"])]
                + [_percent(m[x]) for x in ("precision", "recall", "fpr")]
                + [_percent(coverage)]
            )
    header = "Model|Strategy|Reference|Requests|Median s|P95 s|Precision|Recall|FPR|Coverage"
    out += ["## Comparison", ""] + _table(header.split("|"), body)
    out += [
        "Positive class: MISMATCH. Counts and confidence intervals are in the detailed tables. "
        "With few samples, a rate of 0% or 100% says little: see the intervals.",
        "",
    ]

    # Runtime
    body = []
    for key, p in perf.items():
        body.append(
            [*key, p["requests"], p["images"], _duration(p["total_s"])]
            + [_number(p[x]) for x in ("mean_s", "median_s", "p95_s", "s_per_image")]
            + [_number(p["images_per_min"], 1), _number(p["tokens_per_s"], 0)]
            + [_percent(p["invalid_rate"]), _percent(p["failure_rate"]), p["retries"]]
        )
    header = (
        "Model|Strategy|Requests|Images|Total|Mean s/request|Median s|P95 s|Mean s/image|Images/min"
        "|Tokens/s|Invalid|Failed|Retries"
    )
    out += [
        "## Runtime performance",
        "",
        "Warm, sequential requests, wall-clock time including preprocessing. Time per image covers all requests made "
        "for an image, including synthetic negatives.",
        "",
    ]
    out += _table(header.split("|"), body)
    body = [
        [name, _number(r["cold"]["wall_s"]), _number(r["cold"]["load_s"]), _number(r["warm"]["wall_s"])]
        for name, r in smoke.items()
        if r.get("cold") and r.get("warm")
    ]
    if body:
        out += ["Cold start (first request after unloading) and warm-up, measured with generated images:", ""]
        out += _table(["Model", "Cold start s", "of which model load s", "Warm-up request s"], body)

    # Original labels
    if kinds[ORIGINAL]:
        body = []
        for key, group in by_config.items():
            c = Counter(r["outcome"] for r in group if r["pair"].pair_type == ORIGINAL and r["outcome"] != NOT_RUN)
            n = c.total()
            body.append(
                [*key, _share(c["MATCH"], n), _share(c["MISMATCH"], n)]
                + [_share(c["UNCERTAIN"] + c["UNASSESSABLE"], n), _share(c["UNRESOLVED"], n)]
                + [_share(c["INVALID"] + c["FAILED"], n)]
            )
        header = "Model|Strategy|Agrees with label|Contradicts label|Abstained|Unresolved|Invalid or failed"
        out += ["## Original label agreement", "", "Supplied dataset labels, not verified.", ""]
        out += _table(header.split("|"), body)

    if has_negatives:
        out += [
            "## Synthetic negative detection",
            "",
            "Original labels are assumed to match and generated labels are assumed not to. "
            "A false positive here may be a real labelling error.",
            "",
        ]
        out += _detection_table(by_config, lambda name: name.startswith("synthetic"))

    out += ["## Human-verified reference results", ""]
    if has_human:
        out += _detection_table(by_config, lambda name: name == "human-verified")
        body = []
        for key, group in by_config.items():
            m = detection_metrics(dict(_groups(group))["human-verified"])
            body.append(
                [*key, _share(m["unassessable_found"], m["unassessable_n"])]
                + [_share(m["unassessable_correct"], m["unassessable_predicted"])]
                + [_share(m["unassessable_called_mismatch"], m["unassessable_n"])]
            )
        out += ["Unassessable detection:", ""]
        out += _table(["Model", "Strategy", "Recall", "Precision", "Wrongly called MISMATCH"], body)
    else:
        out += ["None: no pair has a `ground_truth` value.", ""]

    # Prevalence
    body = []
    for key, group in by_config.items():
        for name, reference_rows in _groups(group):
            m = detection_metrics(reference_rows)
            if not m["positives"] or not m["negatives"]:
                continue
            recall_ci, fpr_ci = wilson(m["tp"], m["positives"]), wilson(m["fp"], m["negatives"])
            cells = []
            for prevalence in PREVALENCES:
                worst = precision_at_prevalence(recall_ci[0], fpr_ci[1], prevalence)
                cells.append(
                    f"{_percent(precision_at_prevalence(m['recall'], m['fpr'], prevalence), 0)}"
                    f" (low {_percent(worst, 0)})"
                )
            body.append([*key, name, *cells])
    if body:
        out += [
            "## Prevalence-adjusted precision (projection)",
            "",
            "Projected share of flagged images that are real mismatches, if mismatches had the given prevalence: "
            "recall × p / (recall × p + FPR × (1 − p)). This is not a measurement. It assumes that recall and FPR "
            "carry over unchanged to real data, and that real label errors are as easy to spot as the tested ones. "
            "In parentheses: the value at the unfavourable ends of both 95% intervals. A large gap between the two "
            "means the sample is too small to support the projection.",
            "",
        ]
        out += _table(["Model", "Strategy", "Reference", *(f"{100 * p:g}%" for p in PREVALENCES)], body)

    # Confusion matrix and distribution
    body = []
    for key, group in by_config.items():
        cells = defaultdict(Counter)
        for r in group:
            if r["outcome"] != NOT_RUN:
                pair = r["pair"]
                cells[(pair.pair_type, pair.ground_truth or f"{pair.assumed_reference} (assumed)")][r["outcome"]] += 1
        for (kind, reference), c in cells.items():
            body.append([*key, kind, reference, c.total(), *(c[o] for o in OUTCOMES)])
    header = ["Model", "Strategy", "Pairs", "Reference", "n", *OUTCOMES]
    out += ["## Prediction distribution and confusion matrix", ""] + _table(header, body)

    # Per class
    body = []
    for key, group in by_config.items():
        classes = defaultdict(list)
        for r in group:
            if r["outcome"] != NOT_RUN:
                classes[r["pair"].original_label].append(r)
        for label, members in classes.items():
            kind = lambda *k: [r for r in members if r["pair"].pair_type in k]  # noqa: B023
            original, negative, human = kind(ORIGINAL), kind(NEGATIVE_RANDOM, NEGATIVE_CONFUSABLE), kind(HUMAN)
            hits = lambda group, value: sum(r["outcome"] == value for r in group)
            body.append(
                [*key, label, _share(hits(original, "MATCH"), len(original))]
                + [_share(hits(original, "MISMATCH"), len(original)), _share(hits(negative, "MISMATCH"), len(negative))]
                + [_share(sum(r["outcome"] == r["pair"].ground_truth for r in human), len(human))]
                + [_share(sum(r["outcome"] in DECISIVE for r in members), len(members))]
            )
    header = (
        "Model|Strategy|Class|Agrees with label|Contradicts label|Synthetic negatives detected"
        "|Equals verified value|Coverage"
    )
    out += ["## Per-class results", ""] + _table(header.split("|"), body)

    # Scale
    body = []
    for key, p in perf.items():
        if p["mean_s"] is None:
            continue
        tested = p["requests"] / p["images"]
        for factor, label in [(1, "1")] + [(tested, f"{tested:.2g} (as tested)")] * (tested > 1):
            body.append([*key, label, _number(p["mean_s"]), *(_duration(n * factor * p["mean_s"]) for n in SCALES)])
    header = ["Model", "Strategy", "Requests per image", "Mean s/request", *(f"{n:,} images" for n in SCALES)]
    out += [
        "## Estimated large-scale runtime",
        "",
        "Linear extrapolation of the mean warm request time. One request per image is a plain audit of existing "
        "labels. Model loading, failures and thermal throttling during long runs are not included.",
        "",
    ]
    out += _table(header, body)

    # Review lists
    configs = len(by_config)
    kind = lambda *k: [r for r in rows if r["pair"].pair_type in k]
    having = lambda group, *o: [r for r in group if r["outcome"] in o]
    out += ["## Cases to review", "", f"At most {LIST_LIMIT} per list. predictions.csv has all of them.", ""]
    out += _review_list(
        "Unexpected mismatches",
        "The supplied label was contradicted. Possible label errors, or false alarms.",
        having(kind(ORIGINAL), "MISMATCH"),
        configs,
    )
    if has_negatives:
        out += _review_list(
            "Missed synthetic mismatches",
            "A deliberately wrong label was accepted as MATCH.",
            having(kind(NEGATIVE_RANDOM, NEGATIVE_CONFUSABLE), "MATCH"),
            configs,
        )
    if has_human:
        wrong = [r for r in kind(HUMAN) if r["outcome"] not in (r["pair"].ground_truth, NOT_RUN)]
        out += _review_list("Differs from human-verified value", "", wrong, configs)
    out += _review_list("Uncertain", "", having(rows, "UNCERTAIN"), configs)
    out += _review_list("Unassessable", "", having(rows, "UNASSESSABLE"), configs)
    out += _review_list(
        "Unresolved subjects",
        "The named subject is neither the expected label nor another known one. An alias file can settle these.",
        having(rows, "UNRESOLVED"),
        configs,
    )
    if len(config["models"]) > 1:
        disagreements = []
        for strategy in config["strategies"]:
            answers = defaultdict(list)
            for r in rows:
                if r["strategy"] == strategy and r["outcome"] not in (NOT_RUN, "FAILED", "INVALID"):
                    answers[r["pair"].pair_id].append(r)
            for group in answers.values():
                if len({r["outcome"] for r in group}) > 1:
                    disagreements += group
        out += _review_list("Model disagreements", "Same pair and strategy, different outcome.", disagreements, configs)
    out += _review_list("Failed or invalid responses", "", having(rows, "FAILED", "INVALID"), configs)

    out += [
        "## How the metrics are defined",
        "",
        "- MISMATCH is the positive class. Precision = TP / all MISMATCH answers on MATCH and MISMATCH references.",
        "- Recall = TP / all mismatched pairs, end to end. Abstentions, unresolved answers, invalid responses and "
        "failures on mismatched pairs all count as missed. FNR = 1 − recall. \"Missed as MATCH\" is the part that "
        "was actively accepted.",
        "- FPR = MISMATCH answers / all matching pairs, whatever the other answers were.",
        "- Decisive accuracy only covers pairs answered MATCH or MISMATCH. Read it together with coverage, "
        "the share of such answers.",
        "- Abstention = UNCERTAIN + UNASSESSABLE. Unresolved answers are counted separately.",
        "- Verified references UNCERTAIN and UNASSESSABLE are left out of these binary metrics. They appear in the "
        "confusion matrix and in the unassessable detection table.",
        "- Pairs that were not run (interrupted or time limit) are excluded and listed under Notes.",
        "- Independent identification counts as MISMATCH only if the named subject is another known label. This "
        "assumes that the dataset's labels exclude each other.",
        "- Intervals are 95% Wilson intervals and treat pairs as independent, although pairs of one image are not.",
        "",
    ]
    return "\n".join(out)


def write_reports(directory: Path, extra_aliases: dict[str, str] | None = None) -> Path:
    config, pairs, records = load_experiment(directory)
    aliases = config["aliases"] | (extra_aliases or {})
    rows = join(config, pairs, records, aliases)
    write_predictions_csv(directory / "predictions.csv", rows)
    summary = directory / "summary.md"
    summary.write_text(build_summary(config, pairs, records, rows), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Recalculate reports of an experiment without inference.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--aliases", type=Path, help="additional alias,label CSV for independent identification")
    args = parser.parse_args()
    try:
        print(f"Wrote {write_reports(args.experiment, load_aliases(args.aliases))} and predictions.csv")
    except DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
