"""The scripts in benchmarks/, with small synthetic files in the format of the public datasets."""

import csv
import io
import pickle
import random
import tarfile
import zipfile

import numpy as np
import prepare
import pytest
import run as bench
from conftest import FakeEncoder

from visionrigor import demo


def _tar(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _cifar(path):
    batch = {b"labels": [0, 1, 0, 1], b"data": np.arange(4 * 3072).reshape(4, -1).astype(np.uint8)}
    _tar(path, {"cifar-10-batches-py/test_batch": pickle.dumps(batch), "cifar-10-batches-py/batches.meta": pickle.dumps({b"label_names": [b"cat", b"dog"]})})


def test_cifar10h_reference(tmp_path):
    _cifar(tmp_path / "cifar.tar.gz")
    np.save(tmp_path / "counts.npy", np.array([[9, 1], [6, 4], [5, 5], [0, 9]]))
    prepare.main(["cifar10h", "--archive", str(tmp_path / "cifar.tar.gz"), "--counts", str(tmp_path / "counts.npy"), "--output", str(tmp_path / "work")])
    with open(tmp_path / "work/reference.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["image"] for r in rows] == ["cat/00000.png", "dog/00001.png", "cat/00002.png", "dog/00003.png"]
    assert [r["most_frequent_answer"] for r in rows] == ["correct", "wrong", "uncertain", "correct"]
    assert all((tmp_path / "work/images" / r["image"]).exists() for r in rows)


def test_a_pickle_with_code_is_refused(tmp_path):
    _tar(tmp_path / "bad.tar.gz", {"cifar-10-batches-py/test_batch": pickle.dumps(print), "cifar-10-batches-py/batches.meta": pickle.dumps({})})
    np.save(tmp_path / "counts.npy", np.zeros((1, 2)))
    with pytest.raises(pickle.UnpicklingError, match="unexpected content"):
        prepare.cifar10h(tmp_path / "bad.tar.gz", tmp_path / "counts.npy", tmp_path / "work")


def test_food101n_reference(tmp_path):
    with zipfile.ZipFile(tmp_path / "food.zip", "w") as archive:
        archive.writestr("release/meta/verified_train.tsv", "class_name/key\tverification_label\npie/a.jpg\t1\npie/gone.jpg\t0\n")
        archive.writestr("release/meta/verified_val.tsv", "class_name/key\tverification_label\nsoup/b.jpg\t0\n")
        for name in ("pie/a.jpg", "soup/b.jpg", "soup/unchecked.jpg"):
            archive.writestr(f"release/images/{name}", b"picture")
    rows = prepare.food101n(tmp_path / "food.zip", tmp_path / "work")
    assert [(r["image"], r["verification_label"]) for r in rows] == [("pie/a.jpg", "correct"), ("soup/b.jpg", "wrong")]
    assert sorted(p.name for p in (tmp_path / "work").rglob("*.jpg")) == ["a.jpg", "b.jpg"]


def test_measures():
    wrong, one = np.array([True, False, True, False] * 25), np.ones(100)
    best, worst = np.argsort(~wrong, kind="stable"), np.argsort(wrong, kind="stable")
    assert bench.measures(best, wrong, one)["average_precision"] == 1 and bench.measures(best, wrong, one)["recall@0.1"] == 0.2
    assert bench.measures(worst, wrong, one)["precision@0.1"] == 0
    order = np.random.default_rng(0).permutation(100)
    weight = np.random.default_rng(1).multinomial(100, np.full(100, 0.01))
    copies = np.repeat(order, weight[order])  # a weight of 2 is the same as two copies
    assert bench.measures(order, wrong, weight.astype(float))["precision@0.1"] == pytest.approx(wrong[copies[:10]].mean(), abs=0.1)


def test_cleanlab_ranks():
    pytest.importorskip("cleanlab")
    rng = np.random.default_rng(3)
    assigned = np.repeat(np.arange(3), 40)
    probabilities = rng.dirichlet(np.ones(3), 120) * 0.3
    probabilities[np.arange(120), np.where(np.arange(120) % 40 == 0, (assigned + 1) % 3, assigned)] += 0.7
    for rank in bench.cleanlab_ranks(probabilities, assigned, np.arange(120)).values():
        assert sorted(rank) == list(range(1, 121)) and set(np.argsort(rank)[:3]) == {0, 40, 80}


def test_comparison_on_a_synthetic_dataset(tmp_path):
    pytest.importorskip("torch")
    rng, rows = random.Random(1), []
    for name in ("circle", "square"):
        for i in range(12):
            path = tmp_path / "work/images" / name / f"{i:02d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            demo.draw(name, rng).save(path)
            rows.append({"image": f"{name}/{path.name}", "class_id": name, "planted": "wrong" if i == 0 else "" if i == 1 else "correct"})
    with open(tmp_path / "work/reference.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = bench.run(tmp_path / "work", tmp_path / "out", samples=20, make_encoder=FakeEncoder)["planted"]
    assert (result["images"], result["wrong"]) == (22, 2) and {"anomaly", "classifier", "combined"} <= set(result["methods"]) and 0 <= result["keep"]["share_of_images"] <= 1
    assert "Classifier ranking" in (tmp_path / "out/report.md").read_text(encoding="utf-8")
    assert result == bench.run(tmp_path / "work", tmp_path / "again", samples=20, make_encoder=FakeEncoder)["planted"]
