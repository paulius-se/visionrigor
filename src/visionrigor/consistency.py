"""Class consistency scores from image embeddings. Pure numpy, no training.

Every score is oriented so that a higher value means "more suspicious". Rows of `X` are
L2-normalized embeddings, `labels` are class numbers. No function sees which labels are
wrong: the corruption benchmark hands them the corrupted labels only.
"""

from __future__ import annotations

import numpy as np

METHODS = {
    "centroid": "A. Centroid distance",
    "class_knn": "B. Distance to 5 class neighbours",
    "margin": "C. Margin to the closest other class",
    "agree5": "D. Label disagreement of 5 neighbours",
    "agree10": "D. Label disagreement of 10 neighbours",
    "combined": "E. Combined rank",
}
# Equal weights and one of the two k values, fixed before any result was seen.
COMBINED = ("centroid", "class_knn", "margin", "agree10")
BLOCK_BYTES = 64_000_000  # largest similarity block held in memory at once


def _blocks(rows: np.ndarray, columns: int):
    """Split rows so that a rows × columns block of similarities stays small."""
    size = max(1, int(BLOCK_BYTES // (4 * max(columns, 1))))
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def nearest(X: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k most similar other images, best first. Independent of labels."""
    n = len(X)
    k = min(k, n - 1)
    result = np.empty((n, k), dtype=np.int64)
    for rows in _blocks(np.arange(n), n):
        similar = X[rows] @ X.T
        similar[np.arange(len(rows)), rows] = -np.inf
        top = np.argpartition(similar, n - k, axis=1)[:, n - k :]
        order = np.argsort(-np.take_along_axis(similar, top, 1), axis=1, kind="stable")
        result[rows] = np.take_along_axis(top, order, 1)
    return result


def nearest_between(rows_of: np.ndarray, X: np.ndarray, k: int) -> np.ndarray:
    """For every row of the first matrix, the k most similar rows of X, best first."""
    k = min(k, len(X))
    result = np.empty((len(rows_of), k), dtype=np.int64)
    for rows in _blocks(np.arange(len(rows_of)), len(X)):
        similar = rows_of[rows] @ X.T
        top = np.argpartition(similar, len(X) - k, axis=1)[:, len(X) - k :]
        order = np.argsort(-np.take_along_axis(similar, top, 1), axis=1, kind="stable")
        result[rows] = np.take_along_axis(top, order, 1)
    return result


def class_similarity(X: np.ndarray, labels: np.ndarray, classes: int) -> np.ndarray:
    """Cosine similarity of every image to every class centroid (N × classes).

    The image itself is left out of the centroid of its own class. A class without any
    other image has no centroid and gives NaN.
    """
    sums = np.zeros((classes, X.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, X)
    counts = np.bincount(labels, minlength=classes)
    dots = X.astype(np.float64) @ sums.T
    norms = np.broadcast_to((sums**2).sum(1), dots.shape).copy()
    others = np.broadcast_to(counts, dots.shape).copy()
    own = np.arange(len(X)), labels
    itself = (X.astype(np.float64) ** 2).sum(1)
    norms[own] += itself - 2 * dots[own]  # |sum - x|²
    dots[own] -= itself
    others[own] -= 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(others > 0, dots / np.sqrt(np.maximum(norms, 1e-12)), np.nan)


def class_neighbours(X: np.ndarray, labels: np.ndarray, assigned: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean similarity to the k most similar images of the assigned class, without itself."""
    result = np.full(len(X), np.nan)
    for c in np.unique(assigned):
        members = np.flatnonzero(labels == c)
        if not len(members):
            continue
        for rows in _blocks(np.flatnonzero(assigned == c), len(members)):
            similar = X[rows] @ X[members].T
            similar[rows[:, None] == members[None, :]] = -np.inf
            take = min(k, len(members))
            top = np.partition(similar, len(members) - take, axis=1)[:, len(members) - take :]
            valid = np.isfinite(top)
            with np.errstate(invalid="ignore"):
                result[rows] = np.where(valid, top, 0).sum(1) / valid.sum(1)
    return result


def percentile_rank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of the reference below each value, ties counted half. NaN stays NaN."""
    ordered = np.sort(reference[~np.isnan(reference)])
    middle = (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / 2
    return np.where(np.isnan(values), np.nan, middle / max(len(ordered), 1))


def score(
    X: np.ndarray, labels: np.ndarray, classes: int, neighbours: np.ndarray, assigned: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """All individual scores, plus `alternative`: the most similar class that is not assigned.

    `assigned` asks "what if image i carried this label instead", with everything else
    unchanged. By default the labels themselves are judged.
    """
    assigned = labels if assigned is None else assigned
    rows = np.arange(len(X))
    similarity = class_similarity(X, labels, classes)
    own = similarity[rows, assigned]
    others = np.where(np.isnan(similarity), -np.inf, similarity)
    others[rows, assigned] = -np.inf
    agrees = labels[neighbours] == assigned[:, None]
    return {
        "centroid": 1 - own,
        "class_knn": 1 - class_neighbours(X, labels, assigned),
        "margin": others.max(1) - own,
        "agree5": 1 - agrees[:, :5].mean(1),
        "agree10": 1 - agrees[:, :10].mean(1),
        "alternative": others.argmax(1),
    }


def combine(scores: dict[str, np.ndarray], reference: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Mean percentile rank of the individual scores."""
    reference = reference or scores
    return np.mean([percentile_rank(scores[m], reference[m]) for m in COMBINED], axis=0)


def score_all(X: np.ndarray, labels: np.ndarray, classes: int, neighbours: np.ndarray) -> dict[str, np.ndarray]:
    scores = score(X, labels, classes, neighbours)
    scores["combined"] = combine(scores)
    return scores


def rank_global(values: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Indices, most suspicious first. Ties follow `tiebreak`, unknown values come last."""
    return np.lexsort((tiebreak, -values))


def rank_per_class(values: np.ndarray, labels: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Indices ordered by position within their class, so every class contributes evenly.

    Images with the same relative position are ordered by score. The first N entries are
    therefore the top share of each class, with the same total as a global ranking.
    """
    order = rank_global(values, tiebreak)
    position = np.empty(len(values))
    for c in np.unique(labels):
        members = order[labels[order] == c]
        position[members] = (np.arange(len(members)) + 0.5) / len(members)
    return np.lexsort((tiebreak, -values, position))


def references(X: np.ndarray, labels: np.ndarray, k: int = 3) -> tuple[list, list]:
    """The k most similar images of the same class and of all other classes, as (index, similarity)."""
    n = len(X)
    same, other = [[] for _ in range(n)], [[] for _ in range(n)]
    members = [np.flatnonzero(labels == c) for c in range(labels.max() + 1)]

    def note(target: list, rows: np.ndarray, columns: np.ndarray, similar: np.ndarray) -> None:
        take = min(k, len(columns))
        top = np.argpartition(similar, len(columns) - take, axis=1)[:, len(columns) - take :]
        values = np.take_along_axis(similar, top, 1)
        order = np.argsort(-values, axis=1, kind="stable")
        for i, chosen, found in zip(rows, np.take_along_axis(top, order, 1), np.take_along_axis(values, order, 1)):
            target[i] = [(int(columns[j]), float(v)) for j, v in zip(chosen, found) if np.isfinite(v)]

    everything = np.arange(n)
    for own in members:
        for rows in _blocks(own, n):
            similar = X[rows] @ X.T
            within = similar[:, own]
            within[rows[:, None] == own[None, :]] = -np.inf
            note(same, rows, own, within)
            similar[:, own] = -np.inf
            note(other, rows, everything, similar)
    return same, other


# --- Synthetic label corruption --------------------------------------------------


def similar_classes(X: np.ndarray, labels: np.ndarray, classes: int, count: int = 3) -> np.ndarray:
    """For each class, the classes with the most similar centroids."""
    sums = np.zeros((classes, X.shape[1]))
    np.add.at(sums, labels, X)
    centroids = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    similarity = centroids @ centroids.T
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1)[:, : min(count, classes - 1)]


def corrupt(
    labels: np.ndarray, share: float, classes: int, rng: np.random.Generator, similar: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Give a random share of images a wrong label. Returns (new labels, mask of wrong ones)."""
    mask = np.zeros(len(labels), dtype=bool)
    mask[rng.choice(len(labels), max(1, round(share * len(labels))), replace=False)] = True
    changed = labels.copy()
    if similar is None:
        changed[mask] = (labels[mask] + rng.integers(1, classes, mask.sum())) % classes
    else:
        changed[mask] = similar[labels[mask], rng.integers(0, similar.shape[1], mask.sum())]
    return changed, mask


def average_precision(hits: np.ndarray) -> float:
    """`hits` tells for each rank, best first, whether it is a wanted item."""
    positions = np.flatnonzero(hits)
    return float(((np.arange(len(positions)) + 1) / (positions + 1)).mean()) if len(positions) else float("nan")
