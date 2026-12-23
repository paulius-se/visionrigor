import json

import pytest
from PIL import Image

import benchmark
import dataset as ds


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
def experiment(shapes, tmp_path):
    """Create an experiment directory for the given options."""

    def create(client, *extra, models=(MODEL,), strategies=("direct",), **options):
        args = benchmark.parse_args(["--dataset", str(shapes), "--model", "x", "--output", str(tmp_path / "exp"), *extra])
        pairs, info = ds.pairs_from_directory(shapes, **options)
        return benchmark.create_experiment(args, client, pairs, info, list(models), list(strategies))

    return create
