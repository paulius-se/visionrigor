import csv
import json

import numpy as np
import pytest
from conftest import FakeEncoder

from visionrigor import audit
from visionrigor.dataset import DatasetError
from visionrigor.runs import Run


def rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_audit_of_a_directory(shapes, tmp_path, capsys):
    (shapes / "apple" / "broken.png").write_bytes(b"not an image")
    (shapes / "kiwi").mkdir()
    (shapes / "kiwi" / "only.png").write_bytes((shapes / "pear" / "000.png").read_bytes())
    names, output = tmp_path / "names.csv", tmp_path / "results" / "audit"
    names.write_text("class_id;description\napple;red apple\n", encoding="utf-8")
    before = {p: p.read_bytes() for p in shapes.rglob("*") if p.is_file()}
    command = [str(shapes), "--class-map", str(names), "--output", str(output)]
    assert audit.run(audit.parse_args(command), FakeEncoder) == 0
    assert {p: p.read_bytes() for p in shapes.rglob("*") if p.is_file()} == before

    table = rows(output / "anomaly_scores.csv")
    assert len(table) == 15 and {r["assigned_class"] for r in table} == {"red apple", "banana", "pear", "kiwi"}
    assert sorted(int(r["combined_rank"]) for r in table) == list(range(1, 16))
    apples = [r for r in table if r["class_id"] == "apple"]
    assert sorted(int(r["margin_rank_in_class"]) for r in apples) == list(range(1, 7))
    # The only image of a class cannot be judged, so it comes last instead of first.
    assert next(r for r in table if r["class_id"] == "kiwi")["centroid_rank"] == "15"
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "apple/broken.png was left out" in summary and "'kiwi' has only 1 image" in summary
    assert sum(int(r["images"]) for r in rows(output / "class_summary.csv")) == 15

    # The copy in another class is reported as an exact duplicate.
    copies = [r for r in rows(output / "duplicates.csv") if r["match_type"] == "exact_file"]
    assert [(r["image_a"], r["image_b"], r["different_class"]) for r in copies] == [("kiwi/only.png", "pear/000.png", "True")]
    assert "1 exact" in capsys.readouterr().out


def test_second_run_uses_the_cache_and_other_datasets_are_refused(shapes, audited, tmp_path):
    output = audited()

    def never():
        raise AssertionError("model loaded")

    first = rows(output / "anomaly_scores.csv")
    (output / "recommendation.md").write_text("## My advice\n", encoding="utf-8")
    assert audit.run(audit.parse_args([str(shapes), "--output", str(output)]), never) == 0
    assert rows(output / "anomaly_scores.csv") == first and "## My advice" in (output / "summary.md").read_text(encoding="utf-8")
    other = tmp_path / "elsewhere" / shapes.name
    other.parent.mkdir()
    shapes.rename(other)
    with pytest.raises(DatasetError, match="something else"):
        audit.run(audit.parse_args([str(other), "--output", str(output)]), never)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "thesis.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(DatasetError, match="something else"):
        audit.run(audit.parse_args([str(other), "--output", str(foreign)]), never)


def test_time_limit_keeps_finished_parts(shapes, tmp_path, ticking_clock):
    output = tmp_path / "results" / "audit"
    args = audit.parse_args([str(shapes), "--output", str(output), "--max-runtime", "1e-9"])
    assert audit.run(args, FakeEncoder) == 1
    assert json.loads((output / "config.json").read_text(encoding="utf-8"))["complete"] is False
    assert "time limit" in (output / "summary.md").read_text(encoding="utf-8") and not (output / "review.html").exists()
    args.max_runtime = 5
    assert audit.run(args, FakeEncoder) == 0
    assert json.loads((output / "config.json").read_text(encoding="utf-8"))["complete"] is True


def test_random_subset_is_reproducible(shapes):
    pick = lambda seed: [p.image_path for p in audit.Source(shapes, images_per_class=5, seed=seed).pairs]
    assert pick(1) == pick(1) != pick(2) and len(pick(1)) == 5 + 5 + 2


def test_files_that_disappear_are_left_out(shapes, tmp_path, monkeypatch):
    original = audit.extract

    def lose_one(files, *args, **kwargs):
        (shapes / "banana" / "003.png").unlink()
        return original(files, *args, **kwargs)

    monkeypatch.setattr(audit, "extract", lose_one)
    output = tmp_path / "results" / "audit"
    assert audit.run(audit.parse_args([str(shapes), "--output", str(output)]), FakeEncoder) == 0
    assert len(rows(output / "anomaly_scores.csv")) == 13 and "003.png was left out" in (output / "summary.md").read_text(encoding="utf-8")


def test_too_small_datasets_are_explained(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        audit.Source(tmp_path / "missing")
    (tmp_path / "data" / "only").mkdir(parents=True)
    with pytest.raises(DatasetError, match="no supported images"):
        audit.Source(tmp_path / "data")


def test_run_orders(audited):
    run = Run(audited())
    assert [int(r["combined_rank"]) for r in run.order()] == list(range(1, 15))
    # Evenly per class, in proportion to its size: 6, 6 and 2 images.
    first = [(r["assigned_class"], r["combined_rank_in_class"]) for r in run.order(per_class=True)[:7]]
    assert set(first[:2]) == {("apple", "1"), ("banana", "1")} and ("pear", "1") in first and ("pear", "2") not in first
    assert np.array(run.neighbours()["same_class"], dtype=object).shape[0] == 14


def test_runs_of_the_first_version_are_completed(audited):
    """Version 0.0.1 wrote no content hashes and no class folders."""
    directory = audited()
    expected = [(r["image_sha256"], r["class_id"]) for r in Run(directory).rows]
    table = [{k: v for k, v in r.items() if k not in ("image_sha256", "class_id")} for r in rows(directory / "anomaly_scores.csv")]
    audit.write_csv(directory / "anomaly_scores.csv", table)
    assert [(r["image_sha256"], r["class_id"]) for r in Run(directory).rows] == expected
