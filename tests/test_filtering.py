import csv
import json

import numpy as np
import pytest
from conftest import FakeEncoder
from PIL import Image

from visionrigor import audit, filtering
from visionrigor.dataset import DatasetError

pytest.importorskip("torch")
COLOURS = {"apple": (190, 40, 40), "banana": (200, 190, 40), "plum": (90, 40, 150)}


def paint(path, colour, seed):
    """A noisy picture of one colour. Every seed gives another picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(seed).integers(-20, 20, (40, 40, 3))
    Image.fromarray(np.clip(np.array(colour) + noise, 0, 255).astype(np.uint8)).save(path)


def make(root, first, per_class=20):
    for c, (name, colour) in enumerate(COLOURS.items()):
        for i in range(per_class):
            paint(root / name / f"{i:03d}.png", colour, first + 1000 * c + i)
    return root


def files_of(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def decisions(directory):
    return {r["image_path"]: r for name in filtering.FILES.values() for r in rows(directory / name)}


def start(*command):
    return filtering.run(filtering.parse_args([str(c) for c in command]), FakeEncoder)


def test_a_dataset_is_judged_with_its_own_labels(tmp_path, capsys):
    data = make(tmp_path / "data", 0)
    paint(data / "apple" / "wrong.png", COLOURS["plum"], 7777)
    paint(data / "banana" / "between.png", (195, 115, 40), 8888)  # half apple, half banana
    before = files_of(data)
    assert start(data, "--output", tmp_path / "out") == 0
    assert files_of(data) == before
    found = decisions(tmp_path / "out")
    assert len(found) == 62 and found["apple/wrong.png"]["decision"] == "POSSIBLE_MISLABEL"
    assert found["apple/wrong.png"]["predicted_class"] == "plum" and found["apple/wrong.png"]["classifier_rank"] == "1"
    assert sum(r["decision"] == "KEEP" for r in found.values()) >= 59
    for name in filtering.FILES.values():
        assert {filtering.FILES[r["decision"]] for r in rows(tmp_path / "out" / name)} <= {name}
    for r in found.values():
        own, top = float(r["assigned_class_probability"]), float(r["max_probability"])
        agrees = r["predicted_class"] == r["assigned_class"]
        assert own <= top and (own == top) == agrees and filtering.DECISION[r["reason"]] == r["decision"]
        assert (r["decision"] == "KEEP") == (agrees and top >= 0.9)
    text = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "not calibrated" in text and "generalize worse" in text and "Do not filter a test set" in text
    assert "no image was changed" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*.np*"))  # the classifier itself is not stored


def test_the_anomaly_rank_is_the_one_of_the_audit(tmp_path):
    data = make(tmp_path / "data", 0)
    start(data, "--output", tmp_path / "out")
    audit.run(audit.parse_args([str(data), "--output", str(tmp_path / "audit")]), FakeEncoder)
    expected = {r["image_path"]: r["combined_rank"] for r in rows(tmp_path / "audit" / "anomaly_scores.csv")}
    assert {path: r["anomaly_rank"] for path, r in decisions(tmp_path / "out").items()} == expected


def test_reference_dataset(tmp_path):
    train, data = make(tmp_path / "train", 0), make(tmp_path / "val", 100_000, per_class=8)
    paint(data / "apple" / "wrong.png", COLOURS["banana"], 7777)
    (data / "plum" / "same_file.png").write_bytes((train / "plum" / "003.png").read_bytes())
    Image.open(train / "apple" / "005.png").save(data / "banana" / "same_picture.png", compress_level=1)
    before = files_of(tmp_path)
    assert start(data, "--reference", train, "--output", tmp_path / "out") == 0
    assert before.items() <= files_of(tmp_path).items()
    found = decisions(tmp_path / "out")
    assert set(found) == {f"{c}/{i:03d}.png" for c in COLOURS for i in range(8)} | {"apple/wrong.png"}
    assert found["apple/wrong.png"]["predicted_class"] == "banana" and found["apple/wrong.png"]["decision"] == "POSSIBLE_MISLABEL"
    left_out = {r["image_path"]: (r["match_type"], r["image_in_reference"], r["different_class"]) for r in rows(tmp_path / "out" / "filter_excluded.csv")}
    assert left_out == {"plum/same_file.png": ("exact_file", "plum/003.png", "False"), "banana/same_picture.png": ("identical_pixels", "apple/005.png", "True")}
    with pytest.raises(DatasetError, match="reference is the dataset itself"):
        start(data, "--reference", data)


def test_classes_the_classifier_does_not_know_are_unsure(tmp_path):
    train, data = make(tmp_path / "train", 0), make(tmp_path / "val", 100_000, per_class=8)
    for i in range(3):
        paint(data / "kiwi" / f"{i}.png", (90, 160, 40), 50 + i)
        paint(data / "lime" / f"{i}.png", (40, 220, 40), 60 + i)
        paint(train / "lime" / f"{i}.png", (40, 220, 40), 70 + i)
    start(data, "--reference", train, "--output", tmp_path / "out")
    found = decisions(tmp_path / "out")
    for name in ("kiwi", "lime"):  # not in the reference, and with three examples only
        assert {(r["decision"], r["reason"]) for r in found.values() if r["assigned_class"] == name} == {("UNSURE", filtering.FEW)}
    assert found["kiwi/0.png"]["assigned_class_probability"] == "" and float(found["lime/0.png"]["assigned_class_probability"]) > 0


def test_repeated_runs_agree_and_limits_only_move_images_between_lists(tmp_path):
    data = make(tmp_path / "data", 0)
    paint(data / "banana" / "between.png", (195, 115, 40), 8888)
    start(data, "--output", tmp_path / "a")
    start(data, "--output", tmp_path / "b")
    tables = lambda name: {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / name).glob("filter_*.csv")}
    first = tables("a")
    assert first == tables("b") and len(first) == 5
    start(data, "--output", tmp_path / "a")  # the same directory again
    assert tables("a") == first
    start(data, "--output", tmp_path / "a", "--keep-confidence", "0.999999")
    strict = decisions(tmp_path / "a")
    numbers = lambda found: {p: (r["assigned_class_probability"], r["max_probability"], r["classifier_rank"]) for p, r in found.items()}
    assert numbers(strict) == numbers(decisions(tmp_path / "b"))
    kept = lambda found: {p for p, r in found.items() if r["decision"] == "KEEP"}
    assert kept(strict) < kept(decisions(tmp_path / "b"))
    assert json.loads((tmp_path / "a" / "config.json").read_text(encoding="utf-8"))["keep_confidence"] == 0.999999
    for wrong in ("0", "1", "1.5"):
        with pytest.raises(SystemExit):
            filtering.parse_args([str(data), "--mislabel-confidence", wrong])


def test_training_does_not_depend_on_the_order_of_the_images():
    generator = np.random.default_rng(0)
    labels = generator.integers(0, 4, 400)
    X = generator.normal(size=(400, 16)) + 1.2 * np.eye(4, 16)[labels]
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    order = generator.permutation(300)
    a = filtering.train_and_predict(X[:300], labels[:300], 4, X[300:])
    b = filtering.train_and_predict(X[:300][order], labels[:300][order], 4, X[300:])
    assert np.abs(a - b).max() < 1e-3 and np.allclose(a.sum(1), 1) and (a.argmax(1) == labels[300:]).mean() > 0.5


def test_no_image_is_judged_by_a_classifier_that_saw_a_copy_of_it(monkeypatch):
    pictures = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 7, 8, 9, 0])
    X, seen = np.arange(13, dtype=np.float32)[:, None], []

    def spy(X, labels, classes, queries):
        seen.append((set(pictures[X[:, 0].astype(int)]), set(pictures[queries[:, 0].astype(int)]), len(queries)))
        return np.full((len(queries), classes), 1 / classes)

    monkeypatch.setattr(filtering, "train_and_predict", spy)
    labels = np.array([0, 1] * 6 + [0])
    _, examples = filtering.out_of_fold(X, labels, 2, pictures, seed=42)
    assert len(seen) == 5 and all(not train & judged for train, judged, _ in seen) and sum(n for *_, n in seen) == 13
    # Class 0 has seven images of six pictures. Copies are no additional examples.
    assert np.bincount(labels).tolist() == [7, 6] and filtering.examples_per_class(labels, pictures, 2).tolist() == [6, 6]
    assert (examples <= 6).all()


def test_copies_get_the_same_number(tmp_path):
    from visionrigor.duplicates import FingerprintCache, Side, fingerprint

    prints, generator = FingerprintCache(tmp_path), np.random.default_rng(0)
    pictures = [Image.fromarray(generator.integers(0, 255, (16, 16, 3), dtype=np.uint8)) for _ in range(4)]
    nearly = Image.fromarray(np.clip(np.asarray(pictures[1]).astype(int) + 2, 0, 255).astype(np.uint8))
    shown = [pictures[0], pictures[1], pictures[0], pictures[2], nearly, pictures[0], pictures[3]]
    hashes = ["a", "b", "a", "c", "d", "e", "f"]  # e: another file with the same picture as a
    prints.add(hashes, [fingerprint(p) for p in shown])
    images = Side("x", [str(i) for i in range(7)], ["p", "q"] * 3 + ["p"], hashes, None, prints)
    assert filtering.number_pictures(images).tolist() == [0, 1, 0, 2, 1, 0, 3]


def test_the_most_suspicious_images_get_a_list(tmp_path):
    data = make(tmp_path / "data", 0)
    paint(data / "apple" / "wrong.png", COLOURS["plum"], 7777)
    for i in range(3):  # a small class nobody can judge
        paint(data / "kiwi" / f"{i}.png", (90, 160, 40), 50 + i)
    start(data, "--output", tmp_path / "out", "--set-aside", "10")
    aside, found = rows(tmp_path / "out" / "filter_set_aside.csv"), decisions(tmp_path / "out")
    judged = sorted((int(r["classifier_rank"]) for r in found.values() if r["assigned_class"] != "kiwi"))
    assert [int(r["classifier_rank"]) for r in aside] == judged[:6] and aside[0]["image_path"] == "apple/wrong.png"  # 10% of 64
    assert {r["image_path"] for r in aside} == {p for p, r in found.items() if r["set_aside"] == "True"}
    classes = rows(tmp_path / "out" / "filter_classes.csv")
    assert sum(int(r["set_aside"]) for r in classes) == 6 and next(r for r in classes if r["assigned_class"] == "kiwi")["set_aside"] == "0"
    text = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "Most suspicious images" in text and "Do not relabel images automatically" in text
    start(data, "--output", tmp_path / "out", "--set-aside", "0")
    assert not (tmp_path / "out" / "filter_set_aside.csv").exists() and "Most suspicious images" not in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    without = decisions(tmp_path / "out")
    assert {r["set_aside"] for r in without.values()} == {"False"}
    assert {p: r["classifier_rank"] for p, r in without.items()} == {p: r["classifier_rank"] for p, r in found.items()}
    for wrong in ("-1", "101"):
        with pytest.raises(SystemExit):
            filtering.parse_args([str(data), "--set-aside", wrong])


def test_orders():
    # Anomaly ranks have gaps where copies were left out. Only their order counts.
    table = [{"anomaly_rank": a, "classifier_rank": c, "reason": reason} for a, c, reason in
             ((10, 1, "x"), (7, 2, filtering.FEW), (5, 3, "x"), (2, 4, "x"), (1, 5, "x"))]  # fmt: skip
    ranks = lambda order, budget: [(r["classifier_rank"], r["overall_rank"], r["set_aside"]) for r in filtering.order_rows(table, order, budget)]
    # Places by anomaly are 5, 4, 3, 2, 1. All sums are 6, so the anomaly rank decides, and the small class is last.
    assert ranks("combined", 40) == [(5, 1, True), (4, 2, True), (3, 3, False), (1, 4, False), (2, 5, False)]
    # The small class is skipped, the next image takes its place.
    assert ranks("classifier", 40) == [(1, 4, True), (2, 5, False), (3, 3, True), (4, 2, False), (5, 1, False)]
    count = lambda budget: [sum(r[2] for r in ranks(order, budget)) for order in filtering.ORDERS]
    assert count(100) == [4, 4] and count(0.001) == [1, 1] and count(0) == [0, 0]


def test_the_order_changes_the_sorting_and_nothing_else(tmp_path):
    data = make(tmp_path / "data", 0)
    paint(data / "apple" / "wrong.png", COLOURS["plum"], 7777)
    lists = {}
    for order, column in (("classifier", "classifier_rank"), ("combined", "overall_rank")):
        start(data, "--output", tmp_path / order, "--order", order, "--set-aside", "10")
        lists[order] = {name: rows(tmp_path / order / name) for name in (*filtering.FILES.values(), "filter_set_aside.csv")}
        for table in lists[order].values():
            assert [int(r[column]) for r in table] == sorted(int(r[column]) for r in table)
        assert [r[column] for r in lists[order]["filter_set_aside.csv"]] == [str(i) for i in range(1, 7)]
        assert f"by `{column}`" in (tmp_path / order / "summary.md").read_text(encoding="utf-8")
        assert json.loads((tmp_path / order / "config.json").read_text(encoding="utf-8"))["order"] == order
    same = lambda table: sorted(({k: v for k, v in r.items() if k != "set_aside"} for r in table), key=lambda r: r["image_path"])
    assert all(same(lists["classifier"][name]) == same(lists["combined"][name]) for name in filtering.FILES.values())
    start(data, "--output", tmp_path / "default", "--set-aside", "10")
    assert rows(tmp_path / "default" / "filter_set_aside.csv") == lists["classifier"]["filter_set_aside.csv"]


def test_decisions():
    probabilities = np.array([[0.95, 0.05], [0.05, 0.95], [0.7, 0.3], [0.3, 0.7], [0.99, 0.01], [0.9, 0.1]])
    examples = np.array([9, 9, 9, 9, 4, 9])
    reasons = filtering.decide(np.zeros(6, int), probabilities, examples, 0.9, 0.9)
    assert reasons.tolist() == [filtering.AGREES, filtering.OTHER, filtering.WEAK, filtering.DOUBT, filtering.FEW, filtering.AGREES]
    assert filtering.decide(np.zeros(6, int), probabilities, examples, 0.6, 0.6).tolist()[2:4] == [filtering.AGREES, filtering.OTHER]


def test_time_limit_and_foreign_directories(tmp_path, ticking_clock):
    data = make(tmp_path / "data", 0)
    assert start(data, "--output", tmp_path / "out", "--max-runtime", "1e-9") == 1
    assert json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))["complete"] is False and not (tmp_path / "out" / "filter_keep.csv").exists()
    assert start(data, "--output", tmp_path / "out") == 0
    with pytest.raises(DatasetError, match="something else"):
        start(data, "--reference", make(tmp_path / "train", 5), "--output", tmp_path / "out")
    with pytest.raises(DatasetError, match="is a result directory"):
        start(tmp_path / "out", "--output", tmp_path / "other")
