"""The commands as a user runs them, on the synthetic demo, with a stand-in for the model."""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import FakeEncoder

from visionrigor import cli, demo
from visionrigor.embeddings import EmbeddingError


def test_help_and_mistakes(capsys):
    assert cli.main(["--help"]) == 0 and cli.main([]) == 2 and cli.main(["--version"]) == 0
    assert cli.main(["nonsense"]) == 2 and cli.main(["vlm", "nonsense"]) == 2
    capsys.readouterr()
    assert cli.main(["vlm"]) == 2 and cli.main(["vlm", "--help"]) == 0
    shown = capsys.readouterr()
    assert shown.out.count("vlm report ") == 2 and not shown.err
    assert cli.main(["audit", "/does/not/exist"]) == 2
    assert "error: dataset directory not found" in capsys.readouterr().err
    for command in (["audit"], ["review"], ["evaluate"], ["compare"], ["filter"], ["demo"], ["vlm", "run"], ["vlm", "report"]):
        with pytest.raises(SystemExit) as stop:
            cli.main([*command, "--help"])
        assert stop.value.code == 0


def test_demo_is_reproducible_and_never_overwrites(tmp_path):
    counts = demo.make_demo(tmp_path / "a", seed=1, per_class=12)
    demo.make_demo(tmp_path / "b", seed=1, per_class=12)
    files = lambda name: {p.relative_to(tmp_path / name): p.read_bytes() for p in (tmp_path / name).rglob("*") if p.is_file()}
    assert files("a") == files("b") and counts["wrong shape"] == 5 and counts["exact duplicate"] == 3
    with pytest.raises(demo.DatasetError, match="not empty"):
        demo.make_demo(tmp_path / "a")


def test_whole_workflow_on_the_demo(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("visionrigor.audit.DinoEncoder", lambda *a: FakeEncoder())
    monkeypatch.setattr("visionrigor.compare.DinoEncoder", lambda *a: FakeEncoder())
    monkeypatch.setattr("visionrigor.filtering.DinoEncoder", lambda *a: FakeEncoder())
    assert cli.main(["demo", "data"]) == 0
    assert cli.main(["audit", "data/train"]) == 0
    assert cli.main(["review", "results/run_001", "--blind", "--top", "10", "--control", "10"]) == 0
    assert cli.main(["review", "results/run_001", "--select", "circle"]) == 0
    assert cli.main(["evaluate", "results/run_001", "--annotations", "data/planted.csv"]) == 0
    assert "Reviewed 200 of 200 images: 5 incorrect labels, 4 unassessable" in capsys.readouterr().out
    assert "Blind review: highest-ranked images" in (tmp_path / "results/run_001/evaluation/evaluation.md").read_text(encoding="utf-8")
    assert cli.main(["compare", "data/train", "data/test"]) == 0
    with open(tmp_path / "results/compare_001/pairs.csv", newline="", encoding="utf-8") as handle:
        kinds = [r["match_type"] for r in csv.DictReader(handle)]
    assert kinds.count("exact_file") == 3 and kinds.count("near_identical") == 3
    pytest.importorskip("torch")
    assert cli.main(["filter", "data/test", "--reference", "data/train"]) == 0
    with open(tmp_path / "results/filter_001/filter_excluded.csv", newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 6  # the copies found above
    assert not list((tmp_path / "data").rglob("*.html"))  # nothing is written into the dataset


def test_a_start_without_the_model_uses_no_number(tmp_path, monkeypatch, capsys):
    def no_model(*_):
        raise EmbeddingError("cannot load the model")

    monkeypatch.chdir(tmp_path)
    assert cli.main(["demo", "data"]) == 0
    for module in ("audit", "compare", "filtering"):
        monkeypatch.setattr(f"visionrigor.{module}.DinoEncoder", no_model)
    commands = {"run": ["audit", "data/train"], "compare": ["compare", "data/train", "data/test"], "filter": ["filter", "data/train"]}
    for command in commands.values():
        assert cli.main(command) == 2
    assert "error: cannot load the model" in capsys.readouterr().err
    assert not [p.name for p in (tmp_path / "results").glob("*_0*")]
    # A directory with results of an earlier run is never removed.
    monkeypatch.setattr("visionrigor.audit.DinoEncoder", lambda *a: FakeEncoder())
    assert cli.main(["audit", "data/test"]) == 0
    before = {p: p.read_bytes() for p in (tmp_path / "results/run_001").iterdir() if p.name != "config.json"}
    monkeypatch.setattr("visionrigor.audit.DinoEncoder", no_model)
    assert cli.main(["audit", "data/test", "--output", "results/run_001", "--cache", "other_cache"]) == 2
    assert before and all(p.read_bytes() == data for p, data in before.items())


def test_nothing_but_audits_needs_torch(tmp_path):
    """Importing every module must not load torch, transformers or a network client for models."""
    code = (
        "import sys, visionrigor.cli, visionrigor.audit, visionrigor.compare, visionrigor.filtering, visionrigor.evaluation, visionrigor.demo, visionrigor.vlm.benchmark;"
        "sys.exit(any(name in sys.modules for name in ('torch', 'transformers', 'huggingface_hub')))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_names_that_the_console_cannot_show(tmp_path):
    result = subprocess.run([sys.executable, "-m", "visionrigor", "audit", str(tmp_path / "\u0161alis")], capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", "PYTHONPATH": os.pathsep.join(sys.path)})
    assert result.returncode == 2 and b"not found" in result.stderr
    result = subprocess.run([sys.executable, "-m", "visionrigor", "\u0105"], capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii:strict", "PYTHONPATH": os.pathsep.join(sys.path)})
    assert result.returncode == 2 and b"\\u0105" in result.stderr


def test_readme_links_work_outside_github():
    """PyPI shows the README too. Relative links would lead nowhere there."""
    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links and [link for link in links if not link.startswith(("https://", "#"))] == []
