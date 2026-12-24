"""Find duplicate and near-duplicate images within a dataset or between two splits.

Four kinds of match are kept apart, from certain to vague:

exact_file        the same bytes
identical_pixels  other bytes, but the same decoded picture
near_identical    almost the same picture, confirmed by comparing every part of it
very_similar      close embeddings only. Often two photos of similar objects, not a duplicate

Candidates come from two searches: the nearest embeddings, and the nearest miniatures. The
second one finds recompressed or resized copies even among many look-alikes, and needs no model.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from visionrigor import consistency as cs
from visionrigor import dataset as ds

MATCH_TYPES = ("exact_file", "identical_pixels", "near_identical", "very_similar")
CELLS = 16  # the fingerprint is a CELLS x CELLS colour miniature
NEIGHBOURS = 5  # candidates per image
VERY_SIMILAR = 0.95
NEAR_IDENTICAL = 8.0  # largest `pixel_difference`, of 255
COLUMNS = [
    "match_type", "similarity", "pixel_difference", "different_class", "split_a", "image_a", "class_a",
    "split_b", "image_b", "class_b", "copies_in_a", "sha256_a", "sha256_b",
]  # fmt: skip


def fingerprint(image: Image.Image) -> tuple[str, np.ndarray]:
    """Hash of the decoded RGB pixels, and a miniature for approximate comparison."""
    pixels = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
    return pixels, np.asarray(image.resize((CELLS, CELLS), Image.Resampling.BOX), dtype=np.uint8)


def pixel_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean difference of the 5% most different cells, 0 to 255, for rows of miniatures.

    The mean over the whole picture would hide a different object in front of the same
    background, which is common with fixed cameras.
    """
    difference = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1).reshape(len(a), -1)
    worst = max(1, round(0.05 * difference.shape[1]))
    return np.partition(difference, -worst, axis=1)[:, -worst:].mean(axis=1)


def layouts(cells: np.ndarray) -> np.ndarray:
    """Coarse miniatures as unit vectors without their mean, to search for similar pictures."""
    n, half = len(cells), CELLS // 2
    coarse = cells.astype(np.float32).reshape(n, half, 2, half, 2, 3).mean(axis=(2, 4)).reshape(n, -1)
    coarse -= coarse.mean(axis=1, keepdims=True)
    return coarse / np.maximum(np.linalg.norm(coarse, axis=1, keepdims=True), 1e-6)


class FingerprintCache:
    """Fingerprints by image content, stored like the embeddings: whole files or nothing."""

    def __init__(self, root: Path):
        self.directory = root / f"fingerprints-{CELLS}-v1"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pixels: dict[str, str] = {}
        self.cells: dict[str, np.ndarray] = {}
        for path in sorted(self.directory.glob("*.npz")):
            with np.load(path, allow_pickle=False) as shard:
                names = shard["images"].tolist()
                self.pixels.update(zip(names, shard["pixels"].tolist()))
                self.cells.update(zip(names, shard["cells"]))

    def add(self, images: list[str], prints: list[tuple[str, np.ndarray]]) -> None:
        pixels, cells = [p for p, _ in prints], np.stack([c for _, c in prints])
        name = hashlib.sha256("".join(images).encode()).hexdigest()[:20]
        temporary = self.directory / f"{name}.tmp"
        with open(temporary, "wb") as handle:
            np.savez(handle, images=np.array(images), pixels=np.array(pixels), cells=cells)
        temporary.replace(self.directory / f"{name}.npz")
        self.pixels.update(zip(images, pixels))
        self.cells.update(zip(images, cells))

    def fill(self, files: dict[str, Path], check=lambda: None, batch: int = 500) -> dict[str, str]:
        """Compute what is missing. Only decodes images, needs no model. Returns errors by hash."""
        missing, errors = [sha for sha in files if sha not in self.cells], {}
        for start in range(0, len(missing), batch):
            check()
            done, prints = [], []
            for sha in missing[start : start + batch]:
                try:
                    prints.append(fingerprint(ds.open_image(files[sha].read_bytes())[0]))
                    done.append(sha)
                except Exception as error:  # Pillow raises many types for damaged files
                    errors[sha] = f"{type(error).__name__}: {error}"
            if done:
                self.add(done, prints)
        return errors


@dataclass
class Side:
    """The images of one split. Without `vectors`, very similar images are not searched."""

    name: str
    paths: list[str]
    classes: list[str]
    hashes: list[str]
    vectors: np.ndarray | None = None
    prints: FingerprintCache | None = field(default=None, repr=False)

    def groups(self, keys: list[str]) -> dict[str, list[int]]:
        found = defaultdict(list)
        for index, key in enumerate(keys):
            found[key].append(index)
        return found

    def pixel_keys(self) -> list[str]:
        """Images that could not be decoded get a key of their own."""
        return [self.prints.pixels.get(h, f"undecoded:{h}") for h in self.hashes]

    def cells(self) -> np.ndarray:
        blank = np.zeros((CELLS, CELLS, 3), np.uint8)
        return np.stack([self.prints.cells.get(h, blank) for h in self.hashes])


def _row(kind: str, a: Side, i: int, b: Side, j: int, similarity=None, difference=None, copies: int = 1) -> dict:
    return {
        "match_type": kind, "similarity": similarity, "pixel_difference": difference,
        "different_class": a.classes[i] != b.classes[j],
        "split_a": a.name, "image_a": a.paths[i], "class_a": a.classes[i],
        "split_b": b.name, "image_b": b.paths[j], "class_b": b.classes[j],
        "copies_in_a": copies, "sha256_a": a.hashes[i], "sha256_b": b.hashes[j],
    }  # fmt: skip


def _candidates(a: Side, b: Side, within: bool, nearest: np.ndarray | None, cells: tuple) -> tuple:
    """(index in a, index in b, embedding similarity or NaN) for pairs worth a closer look."""

    def search(of: np.ndarray, among: np.ndarray) -> np.ndarray:
        return cs.nearest(among, NEIGHBOURS) if within else cs.nearest_between(of, among, NEIGHBOURS)

    lists = [search(layouts(cells[1]), layouts(cells[0]))]
    if a.vectors is not None:
        lists.append((nearest if nearest is not None else search(b.vectors, a.vectors))[:, :NEIGHBOURS])
    j = np.concatenate([np.repeat(np.arange(len(b.paths)), found.shape[1]) for found in lists])
    i = np.concatenate([found.ravel() for found in lists])
    if within:
        i, j = np.minimum(i, j), np.maximum(i, j)
    i, j = np.unique(np.stack([i, j]), axis=1)
    if a.vectors is None:
        return i, j, np.full(len(i), np.nan)
    similarity = np.concatenate([np.einsum("ij,ij->i", b.vectors[j[s : s + 100_000]], a.vectors[i[s : s + 100_000]]) for s in range(0, len(i), 100_000)])
    return i, j, similarity


def find_matches(a: Side, b: Side | None = None, min_similarity: float = VERY_SIMILAR, nearest: np.ndarray | None = None) -> list[dict]:
    """Candidate pairs, most certain first. With one side, pairs within that dataset.

    Every image of `b` gives at most one row per exact kind, and refers to one copy in `a`,
    preferably one with another class. `nearest` may hold already computed neighbours.
    """
    within, b = b is None, b or a
    rows, matched = [], set()  # matched: (hash in a, hash in b)

    def same(kind: str, keys_a: list[str], keys_b: list[str]) -> None:
        groups, found = a.groups(keys_a), set()
        for j, key in enumerate(keys_b):
            copies = [i for i in groups.get(key, []) if not within or i < j]
            copies = [i for i in copies if (a.hashes[i], b.hashes[j]) not in matched]
            if copies:
                other = [i for i in copies if a.classes[i] != b.classes[j]]
                rows.append(_row(kind, a, (other or copies)[0], b, j, 1.0, 0.0, len(copies)))
                found.update((a.hashes[i], b.hashes[j]) for i in copies)
        matched.update(found)

    same("exact_file", a.hashes, b.hashes)
    if not a.prints or not b.prints or not a.paths or not b.paths:
        return rows
    same("identical_pixels", a.pixel_keys(), b.pixel_keys())

    cells = (a.cells(), b.cells())
    i, j, similarity = _candidates(a, b, within, nearest, cells)
    difference = np.concatenate([pixel_difference(cells[0][i[s : s + 20_000]], cells[1][j[s : s + 20_000]]) for s in range(0, len(i), 20_000)])
    best = set()
    for n in np.lexsort((-similarity, difference > NEAR_IDENTICAL)):  # confirmed ones first, then by similarity
        x, y = int(i[n]), int(j[n])
        if (a.hashes[x], b.hashes[y]) in matched or (within and (b.hashes[y], a.hashes[x]) in matched):
            continue
        near = difference[n] <= NEAR_IDENTICAL
        if not near:
            # One "very similar" row per image, plus one if another class is that close as well.
            slot = (y, a.classes[x] != b.classes[y])
            if not similarity[n] >= min_similarity or slot in best:
                continue
            best.add(slot)
        kind, close = "near_identical" if near else "very_similar", float(similarity[n])
        rows.append(_row(kind, a, x, b, y, None if np.isnan(close) else round(close, 4), round(float(difference[n]), 2)))
    def certainty(row: dict) -> tuple:
        kind = MATCH_TYPES.index(row["match_type"])
        return kind, row["pixel_difference"] if kind < 3 else -row["similarity"], row["image_b"]

    rows.sort(key=certainty)
    return rows


def count_types(rows: list[dict], total_b: int) -> list[list]:
    """Table body: kind, pairs, images of b concerned, pairs with different classes."""
    body = []
    for kind in MATCH_TYPES:
        chosen = [r for r in rows if r["match_type"] == kind]
        images = len({(r["split_b"], r["image_b"]) for r in chosen})
        body.append([kind, len(chosen), f"{images} of {total_b}", sum(r["different_class"] for r in chosen)])
    return body
