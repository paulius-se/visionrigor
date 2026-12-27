"""With the real embedding model. Run with: pytest -m integration"""

import csv

import numpy as np
import pytest

from visionrigor import cli, demo

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def encoder():
    from visionrigor.embeddings import DinoEncoder, EmbeddingError

    try:
        return DinoEncoder()  # never downloads
    except EmbeddingError as error:
        pytest.skip(str(error))


def test_embeddings_are_normalized_and_repeatable(encoder):
    import random

    images = [demo.draw(shape, random.Random(i)) for i, shape in enumerate(["circle", "star", "square"])]
    vectors = encoder(images)
    assert vectors.shape == (3, 384) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert np.allclose(vectors, encoder(images), atol=1e-4)


def test_planted_problems_rank_high(encoder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["demo", "data"]) == 0 and cli.main(["audit", "data/train", "--output", "results/demo"]) == 0
    with open("results/demo/anomaly_scores.csv", newline="", encoding="utf-8") as handle:
        rank = {r["image_path"]: int(r["combined_rank"]) for r in csv.DictReader(handle)}
    assert all(rank[f"{shape}/001.png"] <= 20 for shape in demo.SHAPES)  # drawings only: says nothing about photographs
