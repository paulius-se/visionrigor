import csv
import json

import pytest
from conftest import MODEL, FakeClient, FakeEncoder

from visionrigor import audit
from visionrigor import consistency as cs
from visionrigor.vlm import benchmark as bm
from visionrigor.vlm import simulation


def test_strategies_ask_and_select_as_described():
    rules = {name: (asked, selected) for name, asked, selected in simulation.strategies(["a:1", "b:1", "c:1"])}
    M, N, U = "MATCH", "MISMATCH", "UNCERTAIN"
    expected = {
        # answers of a, b, c: (calls, selected) per strategy
        (M, N, N): {"a alone": (1, 0), "all models, unanimous": (3, 0), "all models, majority": (3, 1),
                    "a, then b": (1, 0), "a, then the others, unanimous": (1, 0), "a, then the others, majority": (1, 0)},
        (N, N, M): {"a alone": (1, 1), "all models, unanimous": (3, 0), "all models, majority": (3, 1),
                    "a, then b": (2, 1), "a, then the others, unanimous": (3, 0), "a, then the others, majority": (3, 1)},
        (U, N, N): {"a alone": (1, 0), "all models, unanimous": (3, 0), "all models, majority": (3, 1),
                    "a, then b": (2, 1), "a, then the others, unanimous": (3, 0), "a, then the others, majority": (3, 1)},
        (N, N, N): {name: (None, 1) for name in rules},
    }  # fmt: skip
    for answers, per_rule in expected.items():
        given = dict(zip(["a:1", "b:1", "c:1"], answers))
        for name, (calls, chosen) in per_rule.items():
            asked, selected = rules[name]
            assert calls is None or len(asked(given)) == calls, (answers, name)
            assert selected(given, False) == bool(chosen), (answers, name)
    assert rules["a alone"][1](dict(zip(["a:1", "b:1", "c:1"], (U, M, M))), True)


@pytest.fixture
def finished(experiment, shapes):
    """An experiment whose fast model says MISMATCH for one image and every wrong name."""
    client = FakeClient(None)
    models = [{**MODEL, "name": f"{n}:1b", "digest": n} for n in ("fast", "mid", "slow")]
    directory = experiment(client, negatives_per_image=1, models=models)
    odd = (shapes / "pear" / "000.png").read_bytes()
    odd_prompt = bm.ds.prepare_image(odd, 512)[0]
    client.answer = lambda prompt, image: json.dumps(
        {"verdict": "MISMATCH" if image == odd_prompt or '"pear"' not in prompt else "MATCH"}
    )
    assert bm.run_experiment(directory, client)
    return directory, client


def test_audit_of_an_experiment_uses_stored_answers_only(finished, shapes, tmp_path):
    source, client = finished
    before = {p: p.read_bytes() for folder in (source, shapes) for p in folder.rglob("*") if p.is_file()}
    calls, output = len(client.calls), tmp_path / "results" / "audit"
    command = [str(source), "--output", str(output), "--corruption-repeats", "3", "--diagnostic-pairs", "p00001"]
    assert audit.run(audit.parse_args(command), FakeEncoder) == 0

    assert {p: p.read_bytes() for p in before} == before and len(client.calls) == calls

    def table(name):
        with open(output / name, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    everything = [r for r in table("filtering.csv") if r["budget"] == "0.3"]
    assert {r["selected"] for r in everything} == {"4"} and len(everything) == 2 * len(cs.METHODS)
    assert float(everything[0]["first_model_random_mean"]) == pytest.approx(4 / 14, abs=0.03)
    for row in table("synthetic_names_filtered.csv"):
        assert int(row["original_labels_passed"]) <= max(1, round(float(row["budget"]) * 14))
        assert int(row["passed_and_caught_by_first_model"]) <= min(int(row["wrong_names_passed"]), int(row["caught_by_first_model_alone"]))
    assert len(table("vlm_strategies.csv")) == 8 and len(table("corruption.csv")) == 104
    assert [r["pair_id"] for r in table("known_examples.csv")] == ["p00001"]
    summary = (output / "summary.md").read_text(encoding="utf-8")
    for heading in ("Strategies on stored answers", "Filtering before", "Synthetic wrong names", "Known examples", "Synthetic label corruption"):
        assert heading in summary
    page = json.loads((output / "review.html").read_text(encoding="utf-8").split('type="application/json">')[1].split("</script>")[0])
    assert all(len(item["vlm"]) == 3 for item in page["items"])


def test_experiment_refuses_directory_options(finished, tmp_path):
    with pytest.raises(audit.ds.DatasetError, match="--class-map"):
        audit.Source(finished[0], tmp_path / "names.csv")
