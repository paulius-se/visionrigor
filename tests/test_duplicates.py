import csv
import io

import numpy as np
import pytest
from conftest import FakeEncoder, unit
from PIL import Image, ImageDraw, ImageEnhance

from visionrigor import compare
from visionrigor import duplicates as dup


def scene(seed, x=100, colour="crimson"):
    """The same background for every seed parity, like a fixed camera, and one object."""
    image = Image.new("RGB", (200, 160), "lightgray")
    canvas = ImageDraw.Draw(image)
    canvas.rectangle((0, 120, 200, 160), fill="dimgray")
    canvas.ellipse((x - 25, 50, x + 25, 100), fill=colour)
    canvas.rectangle((5 + seed % 50, 5, 15 + seed % 50, 12), fill="black")
    return image


def saved(image, kind="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return buffer.getvalue()


def difference(a, b):
    return float(dup.pixel_difference(dup.fingerprint(a)[1][None], dup.fingerprint(b)[1][None])[0])


def test_copies_differ_little_and_other_objects_a_lot():
    original = scene(0)
    recompressed = Image.open(io.BytesIO(saved(original, "JPEG", quality=60))).convert("RGB")
    assert difference(original, recompressed) < dup.NEAR_IDENTICAL
    assert difference(original, original.resize((120, 96))) < dup.NEAR_IDENTICAL
    assert difference(original, ImageEnhance.Brightness(original).enhance(1.02)) < dup.NEAR_IDENTICAL
    # Same camera and background, but another colour or position of the object.
    assert difference(original, scene(0, colour="seagreen")) > 5 * dup.NEAR_IDENTICAL
    assert difference(original, scene(0, x=130)) > 5 * dup.NEAR_IDENTICAL


@pytest.fixture
def splits(tmp_path):
    train, test = tmp_path / "train", tmp_path / "test"
    for split in (train, test):
        for name in ("ball", "disc"):
            (split / name).mkdir(parents=True)
    colours = ["crimson", "seagreen", "royalblue", "purple", "orange", "teal", "gold", "black"]
    for i, colour in enumerate(colours):
        (train / ("ball" if i % 2 else "disc") / f"{i}.png").write_bytes(saved(scene(i, 40 + 15 * i, colour)))
    source = {i: (train / ("ball" if i % 2 else "disc") / f"{i}.png").read_bytes() for i in range(8)}
    picture = lambda i: Image.open(io.BytesIO(source[i]))
    (test / "disc" / "copy.png").write_bytes(source[0])
    (test / "ball" / "copy_in_other_class.png").write_bytes(source[2])
    (test / "disc" / "same_pixels.png").write_bytes(saved(picture(4), compress_level=1))
    (test / "ball" / "recompressed.jpg").write_bytes(saved(picture(3), "JPEG", quality=80))
    (test / "ball" / "new.png").write_bytes(saved(scene(30, 60, "pink")))
    return train, test


@pytest.mark.parametrize("options", [[], ["--no-embeddings"]])
def test_compare_finds_each_kind_of_copy(splits, tmp_path, options):
    output = tmp_path / "results" / "compare"
    args = compare.parse_args([*map(str, splits), "--output", str(output), "--min-similarity", "0.999", *options])

    def never():
        raise AssertionError("model loaded")

    assert compare.run(args, never if options else FakeEncoder) == 0
    with open(output / "pairs.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    certain = [(r["match_type"], r["image_a"], r["image_b"], r["different_class"]) for r in rows if r["match_type"] != "very_similar"]
    assert certain == [
        ("exact_file", "disc/2.png", "ball/copy_in_other_class.png", "True"),
        ("exact_file", "disc/0.png", "disc/copy.png", "False"),
        ("identical_pixels", "disc/4.png", "disc/same_pixels.png", "False"),
        ("near_identical", "ball/3.png", "ball/recompressed.jpg", "False"),
    ]
    assert all(r["split_a"] == "train" and r["split_b"] == "test" for r in rows)
    page = (output / "pairs.html").read_text(encoding="utf-8")
    assert page.count("<section>") == len(rows) and "<script" not in page and "http://" not in page
    assert "60.0% (3/5)" in (output / "summary.md").read_text(encoding="utf-8")


def side(vectors, classes, hashes=None):
    prints = dup.FingerprintCache.__new__(dup.FingerprintCache)
    names = hashes or [f"h{i}" for i in range(len(vectors))]
    rng = np.random.default_rng(len(vectors))
    prints.pixels = {n: f"p{n}" for n in names}
    prints.cells = {n: rng.integers(0, 255, (dup.CELLS, dup.CELLS, 3)).astype(np.uint8) for n in names}
    return dup.Side("data", [f"{i}.png" for i in range(len(vectors))], classes, names, unit(np.array(vectors, float)), prints)


def test_similar_embeddings_alone_are_never_called_duplicates():
    a = side([[1, 0.01], [1, 0], [0, 1]], ["x", "y", "x"])
    rows = dup.find_matches(a)
    assert [(r["match_type"], r["image_a"], r["image_b"], r["different_class"]) for r in rows] == [("very_similar", "0.png", "1.png", True)]


def test_groups_of_copies_within_a_dataset_give_one_row_per_extra_copy():
    a = side([[1, 0], [1, 0], [1, 0], [0, 1]], ["x", "x", "y", "y"], ["same", "same", "same", "else"])
    rows = [r for r in dup.find_matches(a) if r["match_type"] == "exact_file"]
    assert sorted((r["image_a"], r["image_b"], r["copies_in_a"]) for r in rows) == [("0.png", "1.png", 1), ("0.png", "2.png", 2)]


def test_comparing_a_dataset_with_itself_is_refused(splits):
    with pytest.raises(compare.ds.DatasetError, match="same directory"):
        compare.run(compare.parse_args([str(splits[0]), str(splits[0])]))
