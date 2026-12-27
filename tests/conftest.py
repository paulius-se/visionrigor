import hashlib
import itertools
import json
import time

import numpy as np
import pytest
from PIL import Image

from visionrigor import dataset as ds
from visionrigor.vlm import benchmark


class FakeClient:
    """Stands in for OllamaClient. `answer(prompt, image)` returns the raw model text."""

    def __init__(self, answer):
        self.answer, self.calls, self.unloaded = answer, [], []
        self.timeout = 120

    def version(self):
        return "test"

    def loaded_models(self):
        return []

    def unload(self, model):
        self.unloaded.append(model)

    def chat(self, model, prompt, image, *, options, schema, send_think_false, timeout=None):
        if "What color" in prompt:  # smoke test: look at the centre pixel
            import io

            pixel = Image.open(io.BytesIO(image)).convert("RGB")
            red = pixel.getpixel((pixel.width // 2, pixel.height // 2))[0] > 128
            text = json.dumps({"color": "red" if red else "blue"})
        else:
            self.calls.append({"model": model, "prompt": prompt, "image": image, "options": options, "schema": schema})
            text = self.answer(prompt, image)
        return {
            "message": {"content": text},
            "done_reason": "stop",
            "load_duration": 1_000_000,
            "prompt_eval_count": 200,
            "prompt_eval_cached_count": 0,
            "prompt_eval_duration": 100_000_000,
            "eval_count": 8,
            "eval_duration": 80_000_000,
        }


MODEL = {"name": "fake:1b", "digest": "abc123", "capabilities": ["vision", "thinking"], "remote": False}


def unit(vectors):
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class FakeEncoder:
    """Average colour plus fixed noise per image. Counts what it is asked to embed."""

    device = "fake"

    def __init__(self):
        self.seen = 0

    def __call__(self, images):
        self.seen += len(images)
        vectors = []
        for image in images:
            noise = np.random.default_rng(int(hashlib.sha256(image.tobytes()).hexdigest()[:8], 16)).normal(size=8)
            vectors.append(np.concatenate([np.array(image.resize((1, 1)).getpixel((0, 0))) / 25, noise * 0.2]))
        return unit(np.array(vectors))


@pytest.fixture
def ticking_clock(monkeypatch):
    """Moves on by a second at every look. The real clock of Windows can stand still for 16 ms."""
    seconds = itertools.count(1)
    monkeypatch.setattr(time, "monotonic", lambda: next(seconds))


@pytest.fixture
def shapes(tmp_path):
    """3 classes with 6, 6 and 2 images of unique content."""
    root = tmp_path / "data"
    value = 0
    for name, count in (("apple", 6), ("banana", 6), ("pear", 2)):
        (root / name).mkdir(parents=True)
        for index in range(count):
            value += 7
            Image.new("RGB", (80, 60), (value, 100, 200 - value)).save(root / name / f"{index:03d}.png")
    return root


@pytest.fixture
def audited(shapes, tmp_path):
    """A finished audit of the 14 small images, as a function of extra options."""
    from visionrigor import audit

    def create(*extra, name="run"):
        directory = tmp_path / "results" / name
        assert audit.run(audit.parse_args([str(shapes), "--output", str(directory), *extra]), FakeEncoder) == 0
        return directory

    return create


@pytest.fixture
def experiment(shapes, tmp_path):
    """Create an experiment directory for the given options."""

    def create(client, *extra, models=(MODEL,), strategies=("direct",), **options):
        args = benchmark.parse_args(["--dataset", str(shapes), "--model", "x", "--output", str(tmp_path / "exp"), *extra])
        pairs, info = ds.pairs_from_directory(shapes, **options)
        return benchmark.create_experiment(args, client, pairs, info, list(models), list(strategies))

    return create
