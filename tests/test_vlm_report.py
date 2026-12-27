import csv

import pytest
from conftest import MODEL, FakeClient

from visionrigor import dataset as ds
from visionrigor.vlm import benchmark as bm
from visionrigor.vlm import evaluate as ev

LABELS = ["apple", "banana", "granny smith"]


# --- subject matching ---


@pytest.mark.parametrize(
    "subject, outcome",
    [
        ("Apple", "MATCH"),
        ("an apple.", "MATCH"),
        ("malus", "MATCH"),  # alias
        ("banana", "MISMATCH"),
        ("Granny_Smith", "MISMATCH"),
        ("red apple", "UNRESOLVED"),
        ("fruit", "UNRESOLVED"),
        ("UNCERTAIN", "UNCERTAIN"),
        ("unassessable", "UNASSESSABLE"),
    ],
)
def test_match_subject(subject, outcome):
    assert ev.match_subject(subject, "apple", LABELS, {"malus": "apple"}) == outcome


# --- metrics ---


def test_detection_metrics():
    rows = [("MISMATCH", "MISMATCH")] * 6 + [("MISMATCH", "MATCH")] * 2 + [("MISMATCH", "UNCERTAIN")] * 2
    rows += [("MATCH", "MATCH")] * 15 + [("MATCH", "MISMATCH")] * 2 + [("MATCH", "UNASSESSABLE")] * 3
    m = ev.detection_metrics(rows)
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["missed_as_match"]) == (6, 4, 2, 15, 2)
    assert m["precision"] == 6 / 8
    assert m["recall"] == 6 / 10  # abstentions count as missed
    assert m["fnr"] == 4 / 10
    assert m["fpr"] == 2 / 20
    assert m["decisive_accuracy"] == 21 / 25
    assert m["coverage"] == 25 / 30
    assert m["abstention_rate"] == 5 / 30


@pytest.mark.parametrize("outcome", ["UNCERTAIN", "UNASSESSABLE", "UNRESOLVED", "INVALID", "FAILED", "MATCH"])
def test_every_other_outcome_lowers_recall(outcome):
    m = ev.detection_metrics([("MISMATCH", "MISMATCH"), ("MISMATCH", outcome)])
    assert m["recall"] == 0.5


def test_not_run_pairs_and_undecided_references_are_left_out():
    m = ev.detection_metrics(
        [("MISMATCH", "MISMATCH"), ("MISMATCH", ev.NOT_RUN), ("UNCERTAIN", "MISMATCH")]
        + [("UNASSESSABLE", "UNASSESSABLE"), ("UNASSESSABLE", "MISMATCH"), ("MATCH", "UNASSESSABLE")]
    )
    assert m["recall"] == 1 and m["precision"] == 1 and m["n"] == 2
    assert (m["unassessable_found"], m["unassessable_n"], m["unassessable_called_mismatch"]) == (1, 2, 1)
    assert (m["unassessable_correct"], m["unassessable_predicted"]) == (1, 2)


def test_metrics_without_samples_are_none():
    m = ev.detection_metrics([])
    assert m["precision"] is None and m["recall"] is None and m["coverage"] is None


def test_precision_at_prevalence():
    assert ev.precision_at_prevalence(0.9, 0.05, 0.01) == pytest.approx(0.009 / (0.009 + 0.0495))
    assert ev.precision_at_prevalence(1, 0, 0.01) == 1
    assert ev.precision_at_prevalence(0, 0, 0.01) is None


def test_wilson_does_not_claim_certainty():
    low, high = ev.wilson(0, 20)
    assert low == 0 and 0.15 < high < 0.17
    assert ev.wilson(0, 0) is None


def test_percentile():
    assert ev.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert ev.percentile([5], 0.95) == 5
    assert ev.percentile([], 0.5) is None


def test_performance_separates_failures_and_cached_requests():
    def record(status="ok", wall=1.0, cached=0, image="a"):
        return {
            "status": status, "wall_s": wall, "image_sha256": image, "retry_count": 0,
            "cached_prompt_tokens": cached, "prompt_tokens": 200, "tokens_per_s": 50,
        }  # fmt: skip

    p = ev.performance(
        [record(), record(wall=3.0, image="b"), record(wall=0.1, cached=190), record("request_failed", 120.0)]
        + [record("invalid_response", 2.0, image="c"), record("image_error", 0.0, image="d")]
    )
    assert p["requests"] == 5 and p["images"] == 3 and p["image_errors"] == 1 and p["cached"] == 1
    assert p["mean_s"] == p["median_s"] == 2.0
    assert p["failure_rate"] == p["invalid_rate"] == 0.2
    assert p["total_s"] == pytest.approx(126.1)
    assert p["s_per_image"] == pytest.approx(2.0 * 5 / 3)  # not lowered by the cached request

    only_cached = ev.performance([record(wall=0.1, cached=190)])
    assert only_cached["mean_s"] is None and only_cached["images_per_min"] is None


def test_cached_image_is_recognised_in_a_short_prompt():
    def record(cached, wall):
        return {
            "status": "ok", "wall_s": wall, "image_sha256": "a", "retry_count": 0,
            "cached_prompt_tokens": cached, "prompt_tokens": 239, "tokens_per_s": 50,
        }  # fmt: skip

    # Token counts of qwen3.6 at 256 px: new image, same image with a new label, exact repeat.
    p = ev.performance([record(2, 0.26), record(96, 0.19), record(234, 0.14)])
    assert p["cached"] == 2 and p["mean_s"] == 0.26

    # A long system prompt before the image is reused by every request and is not a cached image.
    with_system_prompt = [record(500 + n, 0.3) | {"prompt_tokens": 740} for n in (0, 0, 94, 235)]
    shared = ev.shared_prompt_tokens(with_system_prompt)
    assert shared == 500 and ev.performance(with_system_prompt, shared)["cached"] == 2


# --- reports ---


def test_synthetic_and_human_references_never_mix():
    def row(kind, reference, truth, outcome):
        return {"pair": ds.Pair("p", "i", "s", 1, 1, "c", "l", "l", kind, reference, truth), "outcome": outcome}

    rows = [row(ds.HUMAN, "", "MISMATCH", "MATCH"), row(ds.ORIGINAL, "MATCH", "", "MATCH")]
    rows += [row(ds.NEGATIVE_RANDOM, "MISMATCH", "", "MISMATCH")]
    groups = dict(ev._groups(rows))
    assert groups["human-verified"] == [("MISMATCH", "MATCH")]
    assert groups["synthetic, random"] == [("MATCH", "MATCH"), ("MISMATCH", "MISMATCH")]


def test_reports_are_reproducible_without_inference(experiment):
    def answer(prompt, image):
        if "verdict" not in prompt:
            return '{"subject": "apple | fruit"}'
        return '{"verdict": "MATCH"}' if '"apple"' in prompt else '{"verdict": "MISMATCH"}'

    client = FakeClient(answer)
    models = (MODEL, {**MODEL, "name": "fake:2b", "digest": "def456"})
    directory = experiment(client, models=models, strategies=("direct", "independent"), negatives_per_image=1)
    bm.run_experiment(directory, client)
    first = ev.write_reports(directory).read_text(encoding="utf-8")
    assert first == ev.write_reports(directory).read_text(encoding="utf-8")
    for heading in ("Comparison", "Runtime performance", "Original label agreement", "Synthetic negative detection",
                    "Human-verified reference results", "Prevalence-adjusted precision", "Per-class results",
                    "Estimated large-scale runtime", "Cases to review"):  # fmt: skip
        assert f"## {heading}" in first
    assert "not model accuracy" in first
    scale = first.split("## Estimated large-scale runtime")[1].split("##")[0]
    assert scale.count("| direct | 1 |") == scale.count("| independent | 1 |") == 2
    assert scale.count("| 2 (as tested) |") == 2  # direct only: one original and one negative label
    with open(directory / "predictions.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 28 * 2 * 2
    assert {r["outcome"] for r in rows if r["strategy"] == "independent"} == {"UNRESOLVED"}

    ev.write_reports(directory, {"apple | fruit": "apple"})  # aliases can be added later
    with open(directory / "predictions.csv", newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["strategy"] == "independent"]
    assert {r["outcome"] for r in rows if r["expected_label"] == "apple"} == {"MATCH"}


@pytest.mark.parametrize("extra", ['"evidence": ["round", "red"]', '"evidence": 5', '"evidence": null', '"subject": ["apple"]'])
def test_report_accepts_extra_fields_that_are_not_text(experiment, extra):
    # Possible whenever a model runs without structured output.
    client = FakeClient(lambda prompt, image: f'{{"verdict": "MISMATCH", {extra}}}')
    directory = experiment(client, "--explain", images_per_class=1)
    bm.run_experiment(directory, client)
    report = ev.write_reports(directory).read_text(encoding="utf-8")
    assert "MISMATCH" in report.split("## Cases to review")[1]
    assert ("['round', 'red']" in report) == ("round" in extra)


def test_partial_run_is_reported(experiment):
    client = FakeClient(None)
    directory = experiment(client)
    summary = ev.write_reports(directory).read_text(encoding="utf-8")
    assert "14 of 14 pairs not evaluated yet" in summary
