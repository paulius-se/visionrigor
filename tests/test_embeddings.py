import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakeEncoder

from visionrigor import audit
from visionrigor import embeddings as em
from visionrigor.duplicates import FingerprintCache


@pytest.fixture
def files(shapes):
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in sorted(shapes.rglob("*.png"))}


def test_interrupted_extraction_continues_from_the_cache(files, tmp_path):
    class Interrupted(FakeEncoder):
        def __call__(self, images):
            if self.seen == 8:
                raise KeyboardInterrupt
            return super().__call__(images)

    with pytest.raises(KeyboardInterrupt):
        em.extract(files, em.EmbeddingCache(tmp_path), Interrupted, batch_size=4)
    cache = em.EmbeddingCache(tmp_path)
    (cache.directory / "broken.tmp").write_bytes(b"half a file")
    assert len(cache.vectors) == 8 and cache.runs()[0]["images"] == 8

    second = FakeEncoder()
    assert em.extract(files, cache, lambda: second, batch_size=4) == ({}, True)
    assert second.seen == 14 - 8
    again = em.EmbeddingCache(tmp_path)
    assert set(again.vectors) == set(files)
    assert all(np.array_equal(again.vectors[k], cache.vectors[k]) for k in files)

    def never():
        raise AssertionError("the model must not be loaded when everything is cached")

    assert em.extract(files, again, never) == ({}, True)


def test_cache_depends_on_model_settings_and_image_content(files, tmp_path):
    em.extract(files, em.EmbeddingCache(tmp_path), FakeEncoder)
    assert not em.EmbeddingCache(tmp_path, {**em.MODEL, "revision": "other"}).vectors
    sha, path = next(iter(files.items()))
    path.write_bytes(path.read_bytes() + b"changed")
    new = hashlib.sha256(path.read_bytes()).hexdigest()
    encoder = FakeEncoder()
    em.extract({new: path}, em.EmbeddingCache(tmp_path), lambda: encoder)
    assert encoder.seen == 1
    cache = em.EmbeddingCache(tmp_path / "fresh")
    errors, complete = em.extract({sha: path}, cache, FakeEncoder)
    assert complete and "file changed" in errors[sha] and not cache.vectors


def test_time_limit_stops_extraction_before_the_next_batch(files, tmp_path):
    cache = em.EmbeddingCache(tmp_path)
    assert em.extract(files, cache, FakeEncoder, deadline=1e-9) == ({}, False)
    assert not cache.vectors


def test_everything_works_where_memory_cannot_be_measured(shapes, tmp_path, monkeypatch):
    """Windows has no `resource` module."""
    monkeypatch.setattr(em, "resource", None)
    assert audit.run(audit.parse_args([str(shapes), "--output", str(tmp_path / "run")]), FakeEncoder) == 0
    assert "peak process memory: not measured" in (tmp_path / "run" / "summary.md").read_text(encoding="utf-8")
    monkeypatch.undo()
    assert em.peak_memory_mb() is None if em.resource is None else em.peak_memory_mb() > 10


def test_a_missing_gpu_is_replaced_by_the_cpu(capsys):
    def computer(mps=False, cuda=False):
        return SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)), cuda=SimpleNamespace(is_available=lambda: cuda))

    assert em.choose_device(computer(), "auto") == "cpu" and em.choose_device(computer(mps=True), "auto") == "mps"
    assert em.choose_device(computer(cuda=True), "cuda") == "cuda" and em.choose_device(computer(mps=True), "cpu") == "cpu"
    assert not capsys.readouterr().out
    for wanted in ("mps", "cuda"):
        assert em.choose_device(computer(), wanted) == "cpu"
        assert f"{wanted} is not available" in capsys.readouterr().out


def test_fingerprints_come_with_the_embeddings_or_later(files, tmp_path):
    some = dict(list(files.items())[:5])
    prints = FingerprintCache(tmp_path)
    em.extract(some, em.EmbeddingCache(tmp_path), FakeEncoder, prints=prints)
    assert set(prints.cells) == set(some)
    assert prints.fill(files) == {} and set(FingerprintCache(tmp_path).pixels) == set(files)
    again = FingerprintCache(tmp_path / "separate")
    again.fill(some)
    assert all(again.pixels[k] == prints.pixels[k] and np.array_equal(again.cells[k], prints.cells[k]) for k in some)
