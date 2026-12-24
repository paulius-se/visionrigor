import numpy as np
import pytest
from conftest import unit

from visionrigor import consistency as cs
from visionrigor import corruption


@pytest.fixture
def clusters():
    """4 classes of 15 images around different directions, with overlap."""
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(4, 16))
    labels = np.repeat(np.arange(4), 15)
    return unit(centres[labels] + 0.9 * rng.normal(size=(60, 16))), labels


# --- scores, compared with slow and obvious calculations ---


@pytest.mark.parametrize("block", [cs.BLOCK_BYTES, 1])  # 1 byte: one row at a time
def test_scores_equal_a_naive_calculation(clusters, monkeypatch, block):
    monkeypatch.setattr(cs, "BLOCK_BYTES", block)
    X, labels = clusters
    neighbours = cs.nearest(X, 10)
    scores = cs.score(X, labels, 4, neighbours)
    for i in range(len(X)):
        others = [j for j in range(len(X)) if j != i]
        closest = sorted(others, key=lambda j: -float(X[i] @ X[j]))
        assert neighbours[i].tolist() == closest[:10]
        centroid = {c: np.mean([X[j] for j in others if labels[j] == c], axis=0) for c in range(4)}
        similar = {c: float(X[i] @ v / np.linalg.norm(v)) for c, v in centroid.items()}
        own = similar.pop(labels[i])
        assert scores["centroid"][i] == pytest.approx(1 - own, abs=1e-5)
        assert scores["margin"][i] == pytest.approx(max(similar.values()) - own, abs=1e-5)
        assert scores["alternative"][i] == max(similar, key=similar.get)
        in_class = [float(X[i] @ X[j]) for j in closest if labels[j] == labels[i]][:5]
        assert scores["class_knn"][i] == pytest.approx(1 - np.mean(in_class), abs=1e-5)
        for k in (5, 10):
            assert scores[f"agree{k}"][i] == pytest.approx(np.mean([labels[j] != labels[i] for j in closest[:k]]))


def test_judging_another_label_equals_changing_only_that_label(clusters):
    X, labels = clusters
    neighbours = cs.nearest(X, 10)
    assigned = labels.copy()
    assigned[7] = 2
    judged, changed = cs.score(X, labels, 4, neighbours, assigned), cs.score(X, assigned, 4, neighbours)
    for method in ("centroid", "class_knn", "margin", "agree5", "agree10"):
        assert judged[method][7] == pytest.approx(changed[method][7], abs=1e-6)


def test_the_image_itself_does_not_count_for_its_class_centre():
    # Two images of a class point in opposite directions: without leaving one out, each would look closer.
    X = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.1, 1]], np.float32)
    X = unit(X)
    similarity = cs.class_similarity(X, np.array([0, 0, 1, 1]), 2)
    assert similarity[0, 0] == pytest.approx(0) and similarity[1, 0] == pytest.approx(0)


def test_references_are_the_nearest_of_each_kind(clusters):
    X, labels = clusters
    same, other = cs.references(X, labels, k=3)
    similar = X @ X.T
    for i in range(len(X)):
        order = [j for j in np.argsort(-similar[i]) if j != i]
        assert [j for j, _ in same[i]] == [j for j in order if labels[j] == labels[i]][:3]
        assert [j for j, _ in other[i]] == [j for j in order if labels[j] != labels[i]][:3]


def test_nearest_between_two_sets(clusters):
    X, _ = clusters
    found = cs.nearest_between(X[:7], X[7:], 4)
    assert found.tolist() == np.argsort(-(X[:7] @ X[7:].T), axis=1)[:, :4].tolist()


def test_class_with_one_image_is_ranked_last_not_flagged(clusters):
    X, labels = clusters
    labels = labels.copy()
    labels[0] = 4
    scores = cs.score_all(X, labels, 5, cs.nearest(X, 10))
    assert np.isnan(scores["centroid"][0]) and np.isnan(scores["combined"][0])
    assert np.isfinite(np.delete(scores["combined"], 0)).all()
    assert cs.rank_global(scores["combined"], np.arange(60))[-1] == 0


def test_planted_wrong_labels_come_first():
    rng = np.random.default_rng(0)
    truth = np.repeat(np.arange(5), 20)
    X = unit(np.eye(5, 32)[truth] * 4 + rng.normal(size=(100, 32)) * 0.3)
    labels, wrong = cs.corrupt(truth, 0.05, 5, rng)
    scores = cs.score_all(X, labels, 5, cs.nearest(X, 10))
    for method in cs.METHODS:
        assert wrong[cs.rank_global(scores[method], np.arange(100))[:5]].all(), method


def test_rankings():
    values, labels = np.array([0.9, 0.8, 0.7, 0.1, 0.1, np.nan]), np.array([0, 0, 0, 1, 1, 1])
    assert cs.rank_global(values, np.array([0, 1, 2, 4, 3, 5])).tolist() == [0, 1, 2, 4, 3, 5]
    # First the worst image of each class, then the second worst.
    assert cs.rank_per_class(values, labels, np.arange(6)).tolist() == [0, 3, 1, 4, 2, 5]
    assert cs.percentile_rank(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 2.0, 2.0, 3.0])).tolist() == [0.125, 0.5, 0.5, 0.875]


def test_average_precision():
    assert cs.average_precision(np.array([True, False, True, False])) == pytest.approx((1 + 2 / 3) / 2)


# --- label corruption ---


def test_corruption_changes_exactly_the_marked_labels(clusters):
    X, labels = clusters
    before, similar = labels.copy(), cs.similar_classes(X, labels, 4, count=2)
    for partners in (None, similar):
        changed, wrong = cs.corrupt(labels, 0.1, 4, np.random.default_rng(3), partners)
        assert wrong.sum() == 6 and ((changed != labels) == wrong).all() and (labels == before).all()
        if partners is not None:
            assert all(changed[i] in similar[labels[i]] for i in np.flatnonzero(wrong))
    assert all(c not in row for c, row in enumerate(similar.tolist()))


def test_corruption_benchmark_scores_only_see_corrupted_labels(monkeypatch):
    rng = np.random.default_rng(0)
    truth = np.repeat(np.arange(5), 20)
    X = unit(np.eye(5, 32)[truth] * 4 + rng.normal(size=(100, 32)) * 0.3)

    class Stub:
        names, labels, tiebreak = list("abcde"), truth, np.arange(100)

    seen, original = [], cs.score_all
    monkeypatch.setattr(cs, "score_all", lambda X, labels, *rest: seen.append((labels != truth).sum()) or original(X, labels, *rest))
    rows = corruption.corruption_benchmark(Stub, X, cs.nearest(X, 10), 1, 4, lambda: None)
    assert seen == [1] * 4 + [2] * 4 + [5] * 4 + [10] * 4 + [1] * 4 + [2] * 4 + [5] * 4 + [10] * 4
    best = {r["method"]: r["average_precision_mean"] for r in rows if (r["corruption"], r["share"], r["ranking"]) == ("random", 0.05, "global")}
    assert best["combined"] > 0.95 and best["margin"] > 0.95 and best["random order"] < 0.3
    assert rows == corruption.corruption_benchmark(Stub, X, cs.nearest(X, 10), 1, 4, lambda: None)  # reproducible
