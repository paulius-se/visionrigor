"""What an embedding filter would have meant for vision-language models.

Only for finished experiments of `visionrigor vlm run`: works on their stored answers and
makes no model requests. "Findings" are answers of models, not confirmed errors.
"""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from visionrigor import consistency as cs
from visionrigor.text import duration, percent, share, share_ci, table, write_csv, write_json
from visionrigor.vlm import evaluate as ev

BUDGETS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)


def load_answers(source, config: dict, pairs: list, records: list[dict]) -> None:
    """Attach stored answers and timings to an audit source."""
    source.answers = {}  # pair id -> model -> outcome
    source.seconds = {}  # pair id -> model -> measured time
    rows = [r for r in ev.join(config, pairs, records, {}) if r["strategy"] == "direct" and r["record"]]
    for row in rows:
        source.answers.setdefault(row["pair"].pair_id, {})[row["model"]] = row["outcome"]
        source.seconds.setdefault(row["pair"].pair_id, {})[row["model"]] = row["record"]["wall_s"]
    totals = Counter()
    for times in source.seconds.values():
        totals.update(times)
    # Models that answered everything, fastest first. This is the order of the cascades.
    wanted = [p.pair_id for p in source.pairs + source.negatives]
    source.models = [m for m in sorted(totals, key=totals.get) if all(m in source.answers.get(i, {}) for i in wanted)]
    source.load_s = {r["model"]: r["cold"]["wall_s"] for r in records if r["record_type"] == "smoke_test" and r["ok"]}


def mismatches(source, rule) -> np.ndarray:
    """Mask over the images: does this rule call the original label wrong?"""
    return np.array([rule(source.answers[p.pair_id]) for p in source.pairs], dtype=bool)


def finding_sets(source) -> dict[str, np.ndarray]:
    sets = {}
    if len(source.models) > 1:
        sets["unanimous"] = mismatches(source, lambda a: _count(a, source.models) == len(source.models))
    if len(source.models) > 2:
        sets["majority"] = mismatches(source, lambda a: _count(a, source.models) * 2 > len(source.models))
    if source.models:
        sets["first_model"] = mismatches(source, lambda a: a[source.models[0]] == "MISMATCH")
    return sets


def _count(answers: dict[str, str], models: list[str], unsure_too: bool = False) -> int:
    return sum(answers[m] == "MISMATCH" or (unsure_too and answers[m] != "MATCH") for m in models)


def _short(model: str) -> str:
    return model.split(":")[0]


# --- Phase 1: strategies on stored answers ---------------------------------------


def strategies(models: list[str]) -> list[tuple[str, callable, callable]]:
    """(name, models asked for these answers, selected for review?)."""
    n = len(models)
    result = [(f"{_short(m)} alone", lambda a, m=m: [m], lambda a, u, m=m: _count(a, [m], u) == 1) for m in models]
    if n > 2:
        result += [
            ("all models, unanimous", lambda a: models, lambda a, u: _count(a, models, u) == n),
            ("all models, majority", lambda a: models, lambda a, u: _count(a, models, u) * 2 > n),
        ]
    if n > 1:
        first, second = models[:2]
        result.append(
            (
                f"{_short(first)}, then {_short(second)}",
                lambda a: [first] + [second] * (a[first] != "MATCH"),
                lambda a, u: a[first] != "MATCH" and _count(a, [second], u) == 1,
            )
        )
    if n > 2:
        asked = lambda a: models if a[first] != "MATCH" else [first]
        result += [
            (f"{_short(first)}, then the others, unanimous", asked,
             lambda a, u: a[first] != "MATCH" and _count(a, models, u) == n),
            (f"{_short(first)}, then the others, majority", asked,
             lambda a, u: a[first] != "MATCH" and _count(a, models, u) * 2 > n),
        ]  # fmt: skip
    return result


def simulate_strategies(source) -> list[dict]:
    rows = []
    for name, asked, selected in strategies(source.models):
        row = {"strategy": name}
        for kind, pairs in (("original", source.pairs), ("synthetic", source.negatives)):
            answers = [(source.answers[p.pair_id], source.seconds[p.pair_id]) for p in pairs]
            calls = [(m, times) for a, times in answers for m in asked(a)]
            hits = sum(selected(a, False) for a, _ in answers)
            row |= {
                f"{kind}_images": len(pairs),
                f"{kind}_selected": hits,
                f"{kind}_selected_share": hits / len(pairs) if pairs else None,
                f"{kind}_selected_if_unsure_counts": sum(selected(a, True) for a, _ in answers),
                f"{kind}_vlm_calls": len(calls),
                f"{kind}_inference_s": round(sum(times[m] for m, times in calls), 1),
                f"{kind}_model_loading_s": round(sum(source.load_s.get(m, 0) for m in {m for m, _ in calls}), 1),
                f"{kind}_call_reduction": 1 - len(calls) / (len(source.models) * len(pairs)) if pairs else None,
            }
        rows.append(row)
    return rows


def agreement(source) -> dict:
    result = {}
    for kind, pairs in (("original", source.pairs), ("synthetic", source.negatives)):
        answers = [source.answers[p.pair_id] for p in pairs]
        entry = {
            "same_answer_by_all": sum(len({a[m] for m in source.models}) == 1 for a in answers),
            "mismatch_votes": {str(k): v for k, v in sorted(Counter(_count(a, source.models) for a in answers).items())},
            "opposite_answers": sum({"MATCH", "MISMATCH"} <= {a[m] for m in source.models} for a in answers),
            "pairs": {},
        }
        for i, one in enumerate(source.models):
            for two in source.models[i + 1 :]:
                table = Counter((a[one], a[two]) for a in answers)
                entry["pairs"][f"{_short(one)} / {_short(two)}"] = {
                    "same": sum(v for (x, y), v in table.items() if x == y),
                    "both_mismatch": table["MISMATCH", "MISMATCH"],
                    "only_first_mismatch": sum(v for (x, y), v in table.items() if x == "MISMATCH" != y),
                    "only_second_mismatch": sum(v for (x, y), v in table.items() if y == "MISMATCH" != x),
                }
        result[kind] = entry | {"images": len(pairs)}
    return result


def simulate_filtering(source, ranked: dict, embedding_s: float, seed: int, repeats: int = 2000) -> tuple[list, list]:
    """How much of what the models found survives if they only see the most suspicious images?"""
    total, found = len(source.pairs), finding_sets(source)
    models = source.models
    seconds = {m: np.array([source.seconds[p.pair_id][m] for p in source.pairs]) for m in models}
    # Cost per image of the full cascade: the first model, and the others unless it says MATCH.
    doubtful = mismatches(source, lambda a: a[models[0]] != "MATCH") if models else np.zeros(total, bool)
    cascade = sum((seconds[m] * (doubtful if i else 1) for i, m in enumerate(models)), np.zeros(total))
    load_all = sum(source.load_s.get(m, 0) for m in models)

    rng = np.random.default_rng(seed)
    shuffles = np.array([rng.permutation(total) for _ in range(repeats)])
    rows, classes = [], []
    for budget in BUDGETS:
        size = max(1, round(budget * total))
        baseline = {}
        for name, mask in found.items():
            kept = mask[shuffles[:, :size]].sum(1) / max(mask.sum(), 1)
            baseline[name] = (kept.mean(), *np.percentile(kept, [2.5, 97.5]))
        for (method, scope), order in ranked.items():
            chosen = order[:size]
            row = {
                "method": method, "ranking": scope, "budget": budget, "selected": size,
                "avoided_calls_per_model": total - size, "avoided_calls_share": 1 - size / total,
            }  # fmt: skip
            if models:
                row["embedding_s"] = round(embedding_s, 1)
                row["first_model_s"] = round(seconds[models[0]][chosen].sum() + source.load_s.get(models[0], 0), 1)
                row["total_first_model_s"] = round(embedding_s + row["first_model_s"], 1)
                row["total_cascade_s"] = round(embedding_s + cascade[chosen].sum() + load_all, 1)
            for name, mask in found.items():
                kept, wanted = int(mask[chosen].sum()), int(mask.sum())
                mean, low, high = baseline[name]
                row |= {
                    f"{name}_kept": kept, f"{name}_total": wanted,
                    f"{name}_kept_share": kept / wanted if wanted else None,
                    f"{name}_random_mean": round(mean, 4),
                    f"{name}_random_low": round(low, 4), f"{name}_random_high": round(high, 4),
                }  # fmt: skip
            counts = np.bincount(source.labels[chosen], minlength=len(source.names))
            row |= {"classes_represented": int((counts > 0).sum()), "largest_class_share": round(counts.max() / size, 3)}
            rows.append(row)
            for name, count in zip(source.names, counts):
                classes.append({"method": method, "ranking": scope, "budget": budget, "class": name, "selected": int(count)})
    return rows, classes


def compare_on_synthetic(source, X: np.ndarray, scores: dict, neighbours: np.ndarray) -> tuple[list, list]:
    """The same wrong names the models were asked about, judged by embeddings.

    First result: embeddings instead of a model, with the threshold of each score set so that
    it flags as many original labels as the model did. Second result: embeddings as a filter
    in front of the first model. Thresholds only depend on the original labels. One label is
    changed at a time, all other labels stay as they are.
    """
    if not source.negatives:
        return [], []
    index = {p.image_path: i for i, p in enumerate(source.pairs)}
    number = {name: i for i, name in enumerate(source.names)}
    usable = [p for p in source.negatives if p.image_path in index and p.expected_label in number]
    rows = np.array([index[p.image_path] for p in usable])
    wrong = np.array([number[p.expected_label] for p in usable])
    judged = {m: np.empty(len(usable)) for m in cs.METHODS}
    # One pass per "n-th wrong name of an image", since each pass assigns one label per image.
    turn = np.array([sum(rows[:j] == rows[j]) for j in range(len(rows))])
    for t in np.unique(turn):
        assigned = source.labels.copy()
        assigned[rows[turn == t]] = wrong[turn == t]
        result = cs.score(X, source.labels, len(source.names), neighbours, assigned)
        result["combined"] = cs.combine(result, scores)
        for method in cs.METHODS:
            judged[method][turn == t] = result[method][rows[turn == t]]

    def above(method: str, count: int) -> tuple[np.ndarray, int]:
        """Wrong names that score higher than all but `count` original labels. With ties at
        that position fewer original labels are flagged, possibly none."""
        limit = np.sort(scores[method])[::-1][count]
        return judged[method] > limit, int((scores[method] > limit).sum())

    table, filtered = [], []
    for model in source.models:
        flagged = int(mismatches(source, lambda a: a[model] == "MISMATCH").sum())
        row = {
            "model": model, "original_labels_flagged": flagged, "wrong_names": len(usable),
            "caught_by_model": sum(source.answers[p.pair_id][model] == "MISMATCH" for p in usable),
        }  # fmt: skip
        for method in cs.METHODS:
            caught, row[f"flagged_by_{method}"] = above(method, flagged)
            row[f"caught_by_{method}"] = int(caught.sum())
        table.append(row)
    first = np.array([source.answers[p.pair_id][source.models[0]] == "MISMATCH" for p in usable])
    for budget in BUDGETS:
        for method in cs.METHODS:
            passed, size = above(method, max(1, round(budget * len(source.pairs))))
            filtered.append(
                {"method": method, "budget": budget, "original_labels_passed": size, "wrong_names": len(usable),
                 "wrong_names_passed": int(passed.sum()), "caught_by_first_model_alone": int(first.sum()),
                 "passed_and_caught_by_first_model": int((passed & first).sum())}
            )  # fmt: skip
    return table, filtered


def simulate(source, X, scores, neighbours, ranked, embedding_s: float, directory: Path, seed: int) -> dict:
    """All simulations. Writes their tables and returns them for the summary."""
    data = {"strategies": simulate_strategies(source), "agreement": agreement(source)}
    data["filtering"], by_class = simulate_filtering(source, ranked, embedding_s, seed)
    data["same_names"], data["filtered_names"] = compare_on_synthetic(source, X, scores, neighbours)
    write_csv(directory / "vlm_strategies.csv", data["strategies"])
    write_json(directory / "vlm_agreement.json", data["agreement"])
    write_csv(directory / "filtering.csv", data["filtering"])
    write_csv(directory / "filtering_by_class.csv", by_class)
    write_csv(directory / "synthetic_names_vs_models.csv", data["same_names"])
    write_csv(directory / "synthetic_names_filtered.csv", data["filtered_names"])
    return data


def summary(source, data: dict, section: itertools.count) -> list[str]:
    models, n = [_short(m) for m in source.models], len(source.pairs)
    out = ["**Below, \"findings\" are stored answers of vision-language models.** Neither these answers nor their "
           "agreement is verified. Keeping them is not the same as finding real errors. "
           f"Models, fastest first: {', '.join(models)}.", ""]  # fmt: skip
    out += [f"## {next(section)}. Strategies on stored answers", "", f"Original labels, {n} images. Selected = MISMATCH according to the rule:", ""]
    out += table(
        ["Strategy", "Selected for review", "If unsure counts too", "VLM calls", "Fewer calls than all models on everything", "Inference time", "Model loading"],
        [[r["strategy"], share(r["original_selected"], n), r["original_selected_if_unsure_counts"], r["original_vlm_calls"],
          percent(r["original_call_reduction"], 0), duration(r["original_inference_s"]), duration(r["original_model_loading_s"])]
         for r in data["strategies"]],
    )  # fmt: skip
    if source.negatives:
        m = len(source.negatives)
        out += [f"Synthetic wrong names, {m} pairs, with 95% intervals:", ""]
        out += table(
            ["Strategy", "Detected", "If unsure counts too", "VLM calls"],
            [[r["strategy"], share_ci(r["synthetic_selected"], m), share(r["synthetic_selected_if_unsure_counts"], m), r["synthetic_vlm_calls"]]
             for r in data["strategies"]],
        )  # fmt: skip
    out += ["Agreement between the models:", ""]
    body = []
    for kind, entry in data["agreement"].items():
        for name, a in entry["pairs"].items():
            body.append([kind, name, share(a["same"], entry["images"]), a["both_mismatch"], a["only_first_mismatch"], a["only_second_mismatch"]])
    out += table(["Pairs", "Models", "Same answer", "Both MISMATCH", "Only the first", "Only the second"], body)
    for kind, entry in data["agreement"].items():
        votes = ", ".join(f"{v} images with {k}" for k, v in entry["mismatch_votes"].items())
        out.append(f"- {kind}: all models gave the same answer for {share(entry['same_answer_by_all'], entry['images'])}, "
                   f"MATCH against MISMATCH for {entry['opposite_answers']}. MISMATCH votes: {votes}.")  # fmt: skip
    out.append("")

    rows, sets = data["filtering"], finding_sets(source)
    titles = {"unanimous": "all models say MISMATCH", "majority": "most models say MISMATCH", "first_model": f"{models[0]} says MISMATCH"}
    out += [f"## {next(section)}. Filtering before the vision-language model", "",
            "Share of VLM findings that are still seen when only the most suspicious images are passed on. This "
            "measures agreement with the models, not detection of real errors.", ""]  # fmt: skip
    for scope in ("global", "per class"):
        for name, mask in sets.items():
            body = []
            for method in cs.METHODS:
                line = [r for r in rows if r["method"] == method and r["ranking"] == scope]
                body.append([cs.METHODS[method]] + [f"{percent(r[f'{name}_kept_share'], 0)} ({r[f'{name}_kept']})" for r in line])
            line = [r for r in rows if r["method"] == "combined" and r["ranking"] == scope]
            body.append(["Random selection, mean [95% range]"] + [
                f"{100 * r[f'{name}_random_mean']:.0f}% [{100 * r[f'{name}_random_low']:.0f}–{100 * r[f'{name}_random_high']:.0f}]" for r in line])  # fmt: skip
            out += [f"**{scope.capitalize()} ranking, {titles[name]} ({int(mask.sum())} images)**", ""]
            out += table(["Passed on"] + [f"{b:.0%} ({round(b * n)})" for b in BUDGETS], body)
    full = data["strategies"][0]
    everything = full["original_inference_s"] + full["original_model_loading_s"]
    cascade_row = next((r for r in data["strategies"] if r["strategy"].endswith("others, unanimous")), full)
    out += [f"Time including embeddings, model setup and loading, global combined ranking. Without a filter: {models[0]} alone "
            f"{duration(everything)}, cascade {duration(cascade_row['original_inference_s'] + cascade_row['original_model_loading_s'])}.", ""]  # fmt: skip
    out += table(
        ["Passed on", "Avoided calls per model", f"Embeddings + {models[0]}", "Embeddings + cascade", "Classes represented", "Largest class share"],
        [[f"{r['budget']:.0%} ({r['selected']})", f"{r['avoided_calls_per_model']} ({percent(r['avoided_calls_share'], 0)})",
          duration(r["total_first_model_s"]), duration(r["total_cascade_s"]), f"{r['classes_represented']} of {len(source.names)}",
          percent(r["largest_class_share"], 0)] for r in rows if r["method"] == "combined" and r["ranking"] == "global"],
    )  # fmt: skip

    if data.get("same_names"):
        rows, total = data["filtered_names"], data["same_names"][0]["wrong_names"]
        alone = rows[0]["caught_by_first_model_alone"]
        out += ["### Synthetic wrong names behind the filter", "",
                f"Here the wrong names are certain. Without a filter, {models[0]} catches {share(alone, total)}. Shown is the share that passes the filter "
                f"and is then caught by {models[0]}. The wrong names are random, so most are easy, and only one label is wrong at a time. "
                "\"Tied\": too many images share the highest value to pick so few.", ""]  # fmt: skip
        out += table(
            ["Passed on"] + [f"{b:.0%} ({round(b * n)})" for b in BUDGETS],
            [[title] + [percent(r["passed_and_caught_by_first_model"] / total, 0) if r["original_labels_passed"] else "tied"
                        for r in rows if r["method"] == method] for method, title in cs.METHODS.items()],
        )  # fmt: skip
        out += ["### Embeddings instead of a model on the same wrong names", "",
                "Each score flags at most as many original labels as the model did.", ""]  # fmt: skip
        out += table(
            ["Compared with", "Original labels flagged", "Caught by the model"] + list(cs.METHODS.values()),
            [[_short(r["model"]), r["original_labels_flagged"], share(r["caught_by_model"], r["wrong_names"])]
             + [percent(r[f"caught_by_{m}"] / r["wrong_names"], 0) if r[f"flagged_by_{m}"] else "tied" for m in cs.METHODS] for r in data["same_names"]],
        )  # fmt: skip
    return out
