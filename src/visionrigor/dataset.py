"""Dataset loading, deterministic sampling, pair generation and image preprocessing."""

from __future__ import annotations

import csv
import hashlib
import io
import random
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VERDICTS = ("MATCH", "MISMATCH", "UNCERTAIN", "UNASSESSABLE")

# How the expected label of a pair came about. These are never mixed in one metric.
ORIGINAL = "original_label"  # supplied by the dataset; assumed, not verified
NEGATIVE_RANDOM = "synthetic_negative_random"  # deliberately wrong, random other class
NEGATIVE_CONFUSABLE = "synthetic_negative_confusable"  # deliberately wrong, similar class
HUMAN = "human_verified"  # manifest row with a ground_truth value


class DatasetError(Exception):
    """A problem with the user's input that should be shown without a traceback."""


@dataclass
class Pair:
    """One image-text pair to evaluate."""

    pair_id: str
    image_path: str  # relative to the dataset root
    image_sha256: str
    width: int | None  # after EXIF orientation
    height: int | None
    class_id: str  # directory name, or the expected label for CSV manifests
    original_label: str
    expected_label: str
    pair_type: str
    assumed_reference: str  # MATCH / MISMATCH by construction, empty for human rows
    ground_truth: str  # human-verified value, otherwise empty
    image_error: str = ""


def normalize(text: str) -> str:
    """Lowercase, unify separators and whitespace, drop a leading article."""
    text = re.sub(r"[\s_\-]+", " ", text.lower()).strip(" .,;:!\"'")
    return re.sub(r"^(a|an|the) (?=\S)", "", text)


# --- CSV helpers -----------------------------------------------------------------


def _delimiter(handle) -> str:
    """Spreadsheet apps write semicolons with many European regional settings."""
    first = handle.readline()
    handle.seek(0)
    return ";" if first.count(";") > first.count(",") else ","


def _read_csv(path: Path, required: list[str]) -> list[dict[str, str]]:
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter=_delimiter(handle), skipinitialspace=True)
            missing = [name for name in required if name not in (reader.fieldnames or [])]
            if missing:
                raise DatasetError(f"{path}: missing column(s): {', '.join(missing)}")
            return [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error.strerror}") from error


def load_class_map(path: Path | None) -> dict[str, str]:
    """class_id,description -> {class_id: description}"""
    if path is None:
        return {}
    return {r["class_id"]: r["description"] for r in _read_csv(path, ["class_id", "description"])}


def load_aliases(path: Path | None) -> dict[str, str]:
    """alias,label -> {normalized alias: normalized label}"""
    if path is None:
        return {}
    return {normalize(r["alias"]): normalize(r["label"]) for r in _read_csv(path, ["alias", "label"])}


def load_confusing_pairs(path: Path | None) -> list[tuple[str, str]]:
    """Headerless two-column CSV. Each line is a symmetric pair of similar classes."""
    if path is None:
        return []
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, delimiter=_delimiter(handle))
            rows = [[cell.strip() for cell in row] for row in reader if any(row)]
    except OSError as error:
        raise DatasetError(f"cannot read {path}: {error.strerror}") from error
    for row in rows:
        if len(row) != 2 or not all(row):
            raise DatasetError(f"{path}: expected two values per line, got {row}")
    return [(a, b) for a, b in rows]


# --- Sampling --------------------------------------------------------------------


def list_classes(root: Path) -> list[str]:
    if not root.is_dir():
        raise DatasetError(f"dataset directory not found: {root}")
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not names:
        raise DatasetError(f"no class subdirectories in {root}")
    return names


def select_classes(available: list[str], requested: list[str] | None, limit: int, seed: int) -> list[str]:
    """Explicitly requested classes, or a seeded sample when there are more than `limit`."""
    if requested:
        unknown = [name for name in requested if name not in available]
        if unknown:
            raise DatasetError(f"unknown class(es): {', '.join(unknown)}")
        unique = list(dict.fromkeys(requested))
        if len(unique) > limit:
            raise DatasetError(f"{len(unique)} classes requested but --max-classes is {limit}")
        return unique
    if len(available) <= limit:
        return list(available)
    return sorted(random.Random(f"{seed}:classes").sample(available, limit))


def list_images(class_dir: Path) -> list[Path]:
    # Hidden files include macOS "._name.jpg" companions, which are not images.
    return sorted(
        p
        for p in class_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file() and not p.name.startswith(".")
    )


def sample_images(images: list[Path], limit: int, seed: int, class_id: str) -> list[Path]:
    """Seeded sample. A smaller limit always yields a subset of a larger one."""
    shuffled = list(images)
    random.Random(f"{seed}:images:{class_id}").shuffle(shuffled)
    return sorted(shuffled[:limit])


def _inspect(path: Path) -> tuple[str, int | None, int | None, str]:
    """Content hash and oriented dimensions. Errors are returned, not raised."""
    try:
        data = path.read_bytes()
    except OSError as error:
        return "", None, None, f"unreadable file: {error.strerror}"
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if image.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # rotated by 90 degrees
                width, height = height, width
        return digest, width, height, ""
    except Exception as error:  # Pillow raises many types for damaged files
        return digest, None, None, f"unreadable image: {type(error).__name__}"


# --- Pair construction -----------------------------------------------------------


def negative_labels(
    label: str, image_id: str, labels: list[str], confusable: list[str], count: int, seed: int
) -> list[str]:
    """Random labels of other classes. Known confusable labels are kept out so that
    easy and hard negatives can be reported separately."""
    excluded = {normalize(label)} | {normalize(c) for c in confusable}
    unique = {normalize(c): c for c in labels if normalize(c) not in excluded}
    candidates = [unique[key] for key in sorted(unique)]
    rng = random.Random(f"{seed}:negatives:{image_id}")
    return rng.sample(candidates, min(count, len(candidates)))


def pairs_from_directory(
    root: Path,
    *,
    classes: list[str] | None = None,
    max_classes: int = 10,
    images_per_class: int = 100,
    seed: int = 42,
    class_map: dict[str, str] | None = None,
    negatives_per_image: int = 0,
    confusing_pairs: list[tuple[str, str]] | None = None,
) -> tuple[list[Pair], dict]:
    """Build pairs and an info dict (class counts, label vocabulary, warnings)."""
    class_map = class_map or {}
    available = list_classes(root)
    selected = select_classes(available, classes, max_classes, seed)
    describe = lambda class_id: class_map.get(class_id) or class_id
    labels = [describe(c) for c in selected]

    # Confusable partners may be given as class ids or descriptions, in either order.
    partners: dict[str, list[str]] = {}
    for a, b in confusing_pairs or []:
        a, b = describe(a), describe(b)
        partners.setdefault(normalize(a), []).append(b)
        partners.setdefault(normalize(b), []).append(a)

    pairs: list[Pair] = []
    counts, warnings, short_negatives = [], [], 0
    for class_id, label in zip(selected, labels):
        images = list_images(root / class_id)
        chosen = sample_images(images, images_per_class, seed, class_id)
        counts.append({"class_id": class_id, "label": label, "available": len(images), "selected": len(chosen)})
        if len(chosen) < images_per_class:
            warnings.append(f"class '{class_id}': {len(chosen)} of {images_per_class} requested images available")
        similar = [p for p in dict.fromkeys(partners.get(normalize(label), [])) if normalize(p) != normalize(label)]
        for path in chosen:
            image_id = path.relative_to(root).as_posix()
            sha, width, height, error = _inspect(path)

            def add(expected: str, pair_type: str, reference: str) -> None:
                pairs.append(
                    Pair("", image_id, sha, width, height, class_id, label, expected, pair_type, reference, "", error)
                )

            add(label, ORIGINAL, "MATCH")
            if negatives_per_image:
                random_labels = negative_labels(label, image_id, labels, similar, negatives_per_image, seed)
                short_negatives += len(random_labels) < negatives_per_image
                for negative in random_labels:
                    add(negative, NEGATIVE_RANDOM, "MISMATCH")
            for negative in similar:
                add(negative, NEGATIVE_CONFUSABLE, "MISMATCH")
    if short_negatives:
        warnings.append(f"{short_negatives} image(s) got fewer random negatives than requested (too few other classes)")
    if not pairs:
        raise DatasetError(f"no supported images found in the selected classes of {root}")
    _number(pairs)
    info = {
        "classes": counts,
        # Every class of the dataset, not just the selected ones: used to recognise
        # that an independently named subject belongs to a different known class.
        "known_labels": sorted({describe(c) for c in available} | {p.expected_label for p in pairs}),
        "warnings": warnings,
    }
    return pairs, info


def pairs_from_manifest(path: Path) -> tuple[list[Pair], dict]:
    """image_path,expected_label[,ground_truth]. Paths are relative to the CSV file."""
    root = path.parent
    pairs, inspected, warnings = [], {}, []
    for line, row in enumerate(_read_csv(path, ["image_path", "expected_label"]), start=2):
        image_id, label = row["image_path"], row["expected_label"]
        if not image_id or not label:
            raise DatasetError(f"{path}:{line}: image_path and expected_label are required")
        truth = row.get("ground_truth", "").upper()
        if truth and truth not in VERDICTS:
            raise DatasetError(f"{path}:{line}: ground_truth must be one of {', '.join(VERDICTS)}")
        if image_id not in inspected:
            inspected[image_id] = _inspect(root / image_id)
        sha, width, height, error = inspected[image_id]
        kind, reference = (HUMAN, "") if truth else (ORIGINAL, "MATCH")
        pairs.append(Pair("", image_id, sha, width, height, label, label, label, kind, reference, truth, error))
    if not pairs:
        raise DatasetError(f"{path}: no rows")
    unverified = sum(p.pair_type == ORIGINAL for p in pairs)
    if 0 < unverified < len(pairs):
        warnings.append(f"{unverified} row(s) without ground_truth are reported separately as assumed labels")
    _number(pairs)
    labels = sorted({p.expected_label for p in pairs})
    counts = [
        {"class_id": x, "label": x, "available": None, "selected": len({p.image_path for p in pairs if p.class_id == x})}
        for x in labels
    ]
    return pairs, {"classes": counts, "known_labels": labels, "warnings": warnings}


def _number(pairs: list[Pair]) -> None:
    for index, pair in enumerate(pairs, start=1):
        pair.pair_id = f"p{index:05d}"


def write_manifest(path: Path, pairs: list[Pair]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, [f.name for f in fields(Pair)])
        writer.writeheader()
        writer.writerows(asdict(pair) for pair in pairs)


def read_manifest(path: Path) -> list[Pair]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("width", "height"):
            row[key] = int(row[key]) if row[key] else None
    return [Pair(**row) for row in rows]


# --- Preprocessing ---------------------------------------------------------------


def open_image(data: bytes, max_size: int | None = None) -> tuple[Image.Image, tuple[int, int]]:
    """Return (image, oriented original size).

    Applies EXIF orientation, converts to 8-bit RGB (transparency on white) and downsizes
    so the longer side is at most `max_size`. Never crops, upscales or adjusts colour.
    The result carries no metadata, which could otherwise leak labels or filenames.
    """
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode.startswith("I"):  # 16-bit grayscale, which Pillow would clip to white
            image = image.convert("I").point(lambda value: value * (1 / 257)).convert("L")
            image.info.pop("transparency", None)  # refers to a 16-bit value
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(background, image)
        image = image.convert("RGB")
    original = image.size
    if max_size and max(original) > max_size:
        scale = max_size / max(original)
        size = (max(1, round(original[0] * scale)), max(1, round(original[1] * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    clean = Image.new("RGB", image.size)
    clean.paste(image)
    return clean, original


def prepare_image(data: bytes, max_size: int | None) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    """Return (PNG bytes, oriented original size, submitted size), see `open_image`."""
    clean, original = open_image(data, max_size)
    buffer = io.BytesIO()
    clean.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue(), original, clean.size
