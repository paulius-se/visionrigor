import json

import pytest

from visionrigor import annotations as an
from visionrigor import evaluation as ev
from visionrigor.dataset import DatasetError
from visionrigor.review import SELECTION, write_blind_review
from visionrigor.runs import Run


def note(row, annotation, **values):
    return an.Annotation(row["image_sha256"], "data", row["class_id"], row["assigned_class"], row["image_path"], annotation, **values)


def evaluate(directory, tmp_path, notes, *extra, name="notes.csv"):
    an.write(tmp_path / name, notes)
    assert ev.main([str(directory), "--annotations", str(tmp_path / name), *extra]) == 0
    folder = directory / "evaluation"
    return json.loads((folder / "evaluation.json").read_text(encoding="utf-8")), (folder / "evaluation.md").read_text(encoding="utf-8")


def test_statistics_match_published_values():
    # Fisher's tea experiment, and Newcombe 1998, example (a): 56/70 against 48/80.
    assert ev.fisher(3, 4, 1, 4) == pytest.approx(0.4857, abs=1e-4)
    assert ev.fisher(5, 50, 0, 50) == pytest.approx(0.0563, abs=1e-4)
    assert ev.difference_interval(56, 70, 48, 80) == pytest.approx((0.0524, 0.3339), abs=1e-4)
    ratio, low, high = ev.ratio_interval(10, 50, 5, 50)
    # By hand: 2 / exp(1.96 * sqrt(1/10 - 1/50 + 1/5 - 1/50)) and 2 * exp(...).
    assert ratio == 2 and low == pytest.approx(0.7362, abs=1e-4) and high == pytest.approx(5.4333, abs=1e-4)


def test_unreviewed_images_are_not_counted_as_correct(audited, tmp_path):
    directory = audited()
    order = Run(directory).order()
    notes = [note(order[0], an.INCORRECT), note(order[1], an.UNASSESSABLE), note(order[2], an.CORRECT), note(order[3], an.SKIP)]
    result, report = evaluate(directory, tmp_path, notes)
    assert result["annotations"] == {"Incorrect label": 1, "Unassessable": 1, "Correct label": 1, "Skip": 1, "not reviewed": 10}
    top = next(r for r in result["at_k"] if r["method"] == "combined" and r["k"] == 10)
    assert top["reviewed"] == 3 and top["precision_low"] == 0.1 and top["precision_high"] == pytest.approx(0.8)
    assert top["actionable"] == 2 and "10% to 80%" in report
    assert "| Not reviewed | 10 |" in report and "No top K was reviewed completely enough" in report


def test_complete_review_gives_one_value_and_a_fair_comparison(audited, tmp_path):
    directory = audited()
    order = Run(directory).order()
    result, report = evaluate(directory, tmp_path, [note(r, an.INCORRECT if i < 2 else an.CORRECT) for i, r in enumerate(order)])
    top = next(r for r in result["at_k"] if r["method"] == "combined")
    assert top["precision_low"] == top["precision_high"] == 0.2 and "| E. Combined rank | 2 of 10 |" in report


def test_conflicts_and_slips_are_reported_not_used(audited, tmp_path, capsys):
    directory = audited()
    order = Run(directory).order()
    an.write(tmp_path / "other.csv", [note(order[0], an.CORRECT)])
    slip = note(order[1], an.CORRECT, corrected_class="plum")
    an.write(tmp_path / "mine.csv", [note(order[0], an.INCORRECT), slip])
    files = [str(tmp_path / "other.csv"), str(tmp_path / "mine.csv")]
    assert ev.main([str(directory), "--annotations", *files]) == 0
    output, folder = capsys.readouterr().out, directory / "evaluation"
    assert "1 image(s) with contradicting annotations" in output and "1 annotation(s) look like slips" in output
    assert len(an.read(folder / "annotation_conflicts.csv")[0]) == 2 and len(an.read(folder / "annotations_merged.csv")[0]) == 1
    assert ev.main([str(directory), "--annotations", *files, "--prefer-last"]) == 0
    assert not (folder / "annotation_conflicts.csv").exists()
    assert {a.annotation for a in an.read(folder / "annotations_merged.csv")[0]} == {an.INCORRECT, an.CORRECT}


def test_an_earlier_merged_file_is_kept_when_it_would_change(audited, tmp_path):
    directory = audited()
    order, folder = Run(directory).order(), directory / "evaluation"
    evaluate(directory, tmp_path, [note(order[0], an.INCORRECT)])
    evaluate(directory, tmp_path, [note(order[0], an.INCORRECT), note(order[1], an.CORRECT)])
    assert not list(folder.glob("*previous*"))  # nothing was lost
    evaluate(directory, tmp_path, [note(order[1], an.CORRECT)])
    assert [a.key for a in an.read(folder / "annotations_merged.previous_1.csv")[0]][0] in {(r["image_sha256"], r["class_id"]) for r in order[:2]}


def test_blind_groups(audited, tmp_path):
    directory = audited()
    run = Run(directory)
    write_blind_review(run, directory, top=4, control=5, seed=1)
    selection = ev.read_selection(directory / SELECTION)
    rows = {(r["image_sha256"], r["class_id"]): r for r in run.rows}
    notes = [note(rows[r["image_sha256"], r["class_id"]], an.INCORRECT if r["group"] == "top" and int(r["combined_rank"]) < 4 else an.CORRECT) for r in selection]
    result, report = evaluate(directory, tmp_path, notes)
    assert result["blind"]["groups"]["top"]["Incorrect label"] == 3 and result["blind"]["groups"]["control"]["reviewed"] == 5
    wrong = result["blind"]["comparison"]["Incorrect label"]
    assert wrong["difference"] == 0.75 and "enrichment" not in wrong and wrong["images_per_finding"] == {"top": 4 / 3, "control": None}
    assert "not meaningful, a group has none" in report and "No label error among 5 random images does not mean" in report
    # Only one group reviewed: no comparison.
    half = [n for n, r in zip(notes, selection) if r["group"] == "top"]
    result, report = evaluate(directory, tmp_path, half)
    assert result["blind"]["comparison"] == {} and "nothing to compare" in report


def test_annotations_of_another_dataset_are_an_error(audited, tmp_path):
    an.write(tmp_path / "foreign.csv", [an.Annotation("f" * 64, "x", "1", "plum", "", an.CORRECT)])
    with pytest.raises(DatasetError, match="none of the annotations"):
        ev.main([str(audited()), "--annotations", str(tmp_path / "foreign.csv")])
