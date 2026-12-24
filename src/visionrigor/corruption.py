"""How well do the scores find labels that were deliberately made wrong?

A stress test without human annotations. The result says how the scores behave on this
dataset, not how many real label errors it contains.
"""

from __future__ import annotations

import numpy as np

from visionrigor import consistency as cs
from visionrigor.text import table

CORRUPTION = (0.01, 0.02, 0.05, 0.10)
AT_K = (5, 10, 25, 50, 100)
REVIEW_BUDGETS = (0.05, 0.10, 0.20)


def corruption_benchmark(source, X: np.ndarray, neighbours: np.ndarray, seed: int, repeats: int, check) -> list[dict]:
    classes, total = len(source.names), len(X)
    similar = cs.similar_classes(X, source.labels, classes)
    results = []
    for kind, partners in (("random", None), ("similar", similar)):
        for share in CORRUPTION:
            values: dict[tuple[str, str], list[dict]] = {}
            for repeat in range(repeats):
                check()
                rng = np.random.default_rng([seed, kind == "similar", round(share * 1000), repeat])
                labels, wrong = cs.corrupt(source.labels, share, classes, rng, partners)
                scores = cs.score_all(X, labels, classes, neighbours)  # sees the corrupted labels only
                orders = {("random order", "global"): rng.permutation(total)}
                for method in cs.METHODS:
                    orders[method, "global"] = cs.rank_global(scores[method], source.tiebreak)
                    orders[method, "per class"] = cs.rank_per_class(scores[method], labels, source.tiebreak)
                for key, order in orders.items():
                    hits = wrong[order]
                    entry = {"average_precision": cs.average_precision(hits)}
                    for k in AT_K:
                        entry[f"precision_at_{k}"] = hits[:k].mean()
                        entry[f"recall_at_{k}"] = hits[:k].sum() / wrong.sum()
                    for budget in REVIEW_BUDGETS:
                        entry[f"recall_at_{budget:.0%}"] = hits[: max(1, round(budget * total))].sum() / wrong.sum()
                    values.setdefault(key, []).append(entry)
            for (method, scope), entries in values.items():
                row = {"corruption": kind, "share": share, "wrong_labels": int(wrong.sum()), "method": method,
                       "ranking": scope, "repeats": repeats}  # fmt: skip
                for metric in entries[0]:
                    series = np.array([e[metric] for e in entries])
                    row |= {f"{metric}_mean": round(series.mean(), 4), f"{metric}_std": round(series.std(ddof=1), 4)}
                results.append(row)
    return results


def _pm(row: dict, metric: str) -> str:
    return f"{100 * row[f'{metric}_mean']:.0f} ± {100 * row[f'{metric}_std']:.0f}%"


def summary(rows: list[dict], section) -> list[str]:
    out = [f"## {next(section)}. Synthetic label corruption", "",
           f"Mean ± standard deviation over {rows[0]['repeats']} random seeds, global ranking. Class statistics are recalculated from the corrupted labels.", ""]  # fmt: skip
    for kind in ("random", "similar"):
        for level in CORRUPTION:
            picked = [r for r in rows if r["corruption"] == kind and r["share"] == level and r["ranking"] == "global"]
            out += [f"**{'Random' if kind == 'random' else 'Visually similar'} wrong classes, {level:.0%} of the labels ({picked[0]['wrong_labels']})**", ""]
            k = min(AT_K, key=lambda x: abs(x - picked[0]["wrong_labels"]))
            out += table(
                ["Score", "Average precision", f"Precision@{k}", f"Recall@{k}", *(f"Recall at {b:.0%} review" for b in REVIEW_BUDGETS)],
                [[cs.METHODS.get(r["method"], "Random order"), _pm(r, "average_precision"), _pm(r, f"precision_at_{k}"), _pm(r, f"recall_at_{k}"),
                  *(_pm(r, f"recall_at_{b:.0%}") for b in REVIEW_BUDGETS)] for r in picked],
            )  # fmt: skip
    out += ["Limits of this benchmark: some original labels may already be wrong, and then count as false alarms. The \"similar\" "
            "classes are chosen with the same embeddings that the scores use, so that setting is hard for these scores in "
            "particular, and not necessarily like real mistakes. Mistakes that move many images of one class at once are not simulated.", ""]  # fmt: skip
    return out
