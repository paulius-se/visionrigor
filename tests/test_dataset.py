import io

import pytest
from PIL import Image

from visionrigor import dataset as ds


def png(size, mode="RGB", color="red", **save):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, save.pop("format", "PNG"), **save)
    return buffer.getvalue()


# --- sampling ---


def test_sampling_is_deterministic_and_seeded(shapes):
    options = dict(images_per_class=3, negatives_per_image=1)
    first, _ = ds.pairs_from_directory(shapes, seed=42, **options)
    again, _ = ds.pairs_from_directory(shapes, seed=42, **options)
    other, _ = ds.pairs_from_directory(shapes, seed=7, **options)
    assert first == again
    assert [p.image_path for p in first] != [p.image_path for p in other]


def test_smaller_sample_is_subset_and_independent_of_other_classes(shapes):
    def paths(**options):
        return {p.image_path for p in ds.pairs_from_directory(shapes, **options)[0]}

    assert paths(classes=["apple"], images_per_class=2) < paths(classes=["apple"], images_per_class=4)
    assert paths(classes=["apple"], images_per_class=3) < paths(classes=["banana", "apple"], images_per_class=3)


def test_class_limits_and_explicit_selection(shapes):
    available = ds.list_classes(shapes)
    assert len(ds.select_classes(available, None, 2, 42)) == 2
    assert ds.select_classes(available, None, 2, 42) == ds.select_classes(available, None, 2, 42)
    assert ds.select_classes(available, ["pear", "apple"], 10, 42) == ["pear", "apple"]
    with pytest.raises(ds.DatasetError, match="unknown"):
        ds.select_classes(available, ["mango"], 10, 42)
    with pytest.raises(ds.DatasetError, match="max-classes"):
        ds.select_classes(available, ["apple", "pear"], 1, 42)


def test_small_class_uses_all_images_and_is_reported(shapes):
    _, info = ds.pairs_from_directory(shapes, images_per_class=5)
    pear = next(c for c in info["classes"] if c["class_id"] == "pear")
    assert (pear["available"], pear["selected"]) == (2, 2)
    assert any("pear" in w and "2 of 5" in w for w in info["warnings"])


def test_hidden_and_foreign_files_are_ignored(shapes):
    (shapes / "pear" / "._000.png").write_bytes(b"junk")
    (shapes / "pear" / "notes.txt").write_text("x", encoding="utf-8")
    assert len(ds.list_images(shapes / "pear")) == 2


def test_semicolon_files_from_spreadsheet_apps_are_read(tmp_path):
    # Excel and Numbers write these with many European regional settings.
    names, aliases, pairs = tmp_path / "names.csv", tmp_path / "aliases.csv", tmp_path / "pairs.csv"
    names.write_text("class_id;description;votes\r\n60;golden apple;apple 14, mango 2, potato 2, fig 1\r\n", encoding="utf-8")
    aliases.write_text("alias;label\r\nmalus;apple\r\n", encoding="utf-8")
    pairs.write_text("apple;pear\r\n", encoding="utf-8")
    assert ds.load_class_map(names) == {"60": "golden apple"}
    assert ds.load_aliases(aliases) == {"malus": "apple"}
    assert ds.load_confusing_pairs(pairs) == [("apple", "pear")]


def test_class_map_gives_readable_labels(shapes, tmp_path):
    path = tmp_path / "classes.csv"
    path.write_text("class_id,description\napple,Granny Smith\n", encoding="utf-8")
    pairs, info = ds.pairs_from_directory(shapes, class_map=ds.load_class_map(path))
    assert {p.expected_label for p in pairs if p.class_id == "apple"} == {"Granny Smith"}
    assert "Granny Smith" in info["known_labels"] and "apple" not in info["known_labels"]


# --- negatives ---


def test_random_negatives_never_repeat_the_original_label(shapes):
    pairs, _ = ds.pairs_from_directory(shapes, negatives_per_image=2)
    negatives = [p for p in pairs if p.pair_type == ds.NEGATIVE_RANDOM]
    assert len(negatives) == 14 * 2
    assert all(p.expected_label != p.original_label for p in negatives)
    assert all(p.assumed_reference == "MISMATCH" and p.ground_truth == "" for p in negatives)


def test_classes_with_the_same_description_are_not_negatives():
    assert ds.negative_labels("Apple", "x.jpg", ["Apple", "apple", "Pear"], [], 5, 42) == ["Pear"]


def test_confusable_negatives_are_separate_from_random_ones(shapes):
    pairs, _ = ds.pairs_from_directory(shapes, negatives_per_image=2, confusing_pairs=[("apple", "pear")])
    apple = [p for p in pairs if p.class_id == "apple"]
    hard = {p.expected_label for p in apple if p.pair_type == ds.NEGATIVE_CONFUSABLE}
    easy = {p.expected_label for p in apple if p.pair_type == ds.NEGATIVE_RANDOM}
    assert hard == {"pear"} and easy == {"banana"}
    assert {p.expected_label for p in pairs if p.class_id == "pear" and p.pair_type == ds.NEGATIVE_CONFUSABLE} == {"apple"}


# --- manifest ---


def test_manifest_with_partial_ground_truth(shapes, tmp_path):
    path = tmp_path / "m.csv"
    path.write_text(
        "image_path,expected_label,ground_truth\n"
        "data/apple/000.png,Apple,match\ndata/apple/000.png,Pear,MISMATCH\ndata/pear/000.png,Pear,\nmissing.png,Pear,MATCH\n", encoding="utf-8"
    )
    pairs, info = ds.pairs_from_manifest(path)
    assert [p.ground_truth for p in pairs] == ["MATCH", "MISMATCH", "", "MATCH"]
    assert [p.pair_type for p in pairs] == [ds.HUMAN, ds.HUMAN, ds.ORIGINAL, ds.HUMAN]
    assert pairs[3].image_error and not pairs[0].image_error
    ds.write_manifest(tmp_path / "out.csv", pairs)
    assert ds.read_manifest(tmp_path / "out.csv") == pairs


def test_manifest_rejects_unknown_ground_truth(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("image_path,expected_label,ground_truth\na.png,Apple,YES\n", encoding="utf-8")
    with pytest.raises(ds.DatasetError, match="ground_truth"):
        ds.pairs_from_manifest(path)


# --- preprocessing ---


@pytest.mark.parametrize(
    "size, limit, expected",
    [((1000, 500), 512, (512, 256)), ((500, 1000), 256, (128, 256)), ((100, 80), 512, (100, 80)), ((900, 600), None, (900, 600))],
)
def test_resize_keeps_aspect_ratio_and_never_upscales(size, limit, expected):
    data, original, submitted = ds.prepare_image(png(size), limit)
    assert (original, submitted) == (size, expected)
    assert Image.open(io.BytesIO(data)).size == expected


def test_exif_orientation_is_applied_and_metadata_removed():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate by 90 degrees
    exif[0x010E] = "secret label"
    data, original, _ = ds.prepare_image(png((200, 100), format="JPEG", exif=exif), 512)
    assert original == (100, 200)
    result = Image.open(io.BytesIO(data))
    assert not result.getexif() and b"secret" not in data


def test_transparency_becomes_white():
    data, _, _ = ds.prepare_image(png((10, 10), "RGBA", (255, 0, 0, 0)), 512)
    assert Image.open(io.BytesIO(data)).getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("value, expected", [(0, 0), (30000, 116), (65535, 255)])
def test_16_bit_grayscale_is_scaled_not_clipped(value, expected):
    data, _, _ = ds.prepare_image(png((10, 10), "I;16", value), 512)
    assert Image.open(io.BytesIO(data)).getpixel((5, 5)) == pytest.approx((expected,) * 3, abs=1)


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
def test_supported_formats(format):
    assert ds.prepare_image(png((60, 40), format=format), 32)[2] == (32, 21)


def test_normalize():
    assert ds.normalize("  An  Apple. ") == "apple"
    assert ds.normalize("Granny_Smith-apple") == "granny smith apple"
    assert ds.normalize("a") == "a"
