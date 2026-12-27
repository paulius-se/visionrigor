"""Turn public datasets that you downloaded yourself into the layout that run.py reads.

    python benchmarks/prepare.py cifar10h --archive cifar-10-python.tar.gz --counts cifar10h-counts.npy --output datasets/cifar10h
    python benchmarks/prepare.py food101n --archive food-101n.zip --output datasets/food101n
    python benchmarks/prepare.py imagenet --parquet DIR --reimagenet DIR --biologists FILE.csv --output datasets/imagenet

Nothing is downloaded. benchmarks/README.md says where the files come from and under which terms.

The output has images/<class>/<file> and reference.csv: image, class_id, and one column for every
way to define an error, with the values correct, wrong, uncertain, or empty if nobody checked the image.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CORRECT, WRONG, UNCERTAIN = "correct", "wrong", "uncertain"


class _PlainPickle(pickle.Unpickler):
    """CIFAR-10 is distributed as a pickle file. Load arrays and simple values, refuse everything else."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    def find_class(self, module: str, name: str):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"unexpected content: {module}.{name}")
        return super().find_class(module, name)


def _write(path: Path, data: bytes) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)


def cifar10h(archive: Path, counts: Path, output: Path) -> list[dict]:
    """The 10,000 test images of CIFAR-10. Wrong: people chose another class most often."""
    with tarfile.open(archive) as tar:
        batch, meta = (_PlainPickle(tar.extractfile(f"cifar-10-batches-py/{n}"), encoding="bytes").load() for n in ("test_batch", "batches.meta"))
    names, labels = [n.decode() for n in meta[b"label_names"]], batch[b"labels"]
    pixels = np.asarray(batch[b"data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    answers = np.load(counts, allow_pickle=False)
    rows = []
    for i, label in enumerate(labels):
        name = f"{names[label]}/{i:05d}.png"
        path = output / "images" / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels[i]).save(path)
        votes, most = answers[i], answers[i].max()
        if votes[label] < most:
            state = WRONG
        else:
            state = CORRECT if (votes == most).sum() == 1 else UNCERTAIN
        strict = WRONG if state == WRONG and most > votes.sum() / 2 else CORRECT if state == CORRECT else UNCERTAIN
        rows.append({"image": name, "class_id": names[label], "most_frequent_answer": state, "majority_answer": strict})
    return rows


def food101n(archive: Path, output: Path) -> list[dict]:
    """The images of Food-101N that people checked. Wrong: verification label 0."""
    rows = []
    with zipfile.ZipFile(archive) as z:
        inside = {n.split("/", 1)[1]: n for n in z.namelist() if "/" in n}
        checked = {}
        for part in ("train", "val"):
            for line in z.read(inside[f"meta/verified_{part}.tsv"]).decode().splitlines()[1:]:
                name, label = line.split("\t")
                if label not in ("0", "1") or name.count("/") != 1 or ".." in name or name.startswith("/"):
                    raise ValueError(f"unexpected line in verified_{part}.tsv: {line}")
                checked[name] = CORRECT if label == "1" else WRONG
        for name, state in sorted(checked.items()):
            if f"images/{name}" not in inside:
                print(f"left out, not in the archive: {name}")
                continue
            _write(output / "images" / name, z.read(inside[f"images/{name}"]))
            rows.append({"image": name, "class_id": name.split("/")[0], "verification_label": state})
    return rows


def imagenet(parquet: Path, reimagenet: Path, biologists: Path | None, output: Path) -> list[dict]:
    """The 50,000 validation images. Wrong: the original class is not among the labels of ReImageNet."""
    import pyarrow.parquet as pq

    names = json.loads((reimagenet / "label_names.json").read_text(encoding="utf-8"))
    synsets = names if isinstance(names, list) else [names[str(i)] for i in range(1000)] if "0" in names else sorted(names, key=names.get)
    same = defaultdict(set)
    for a, b in json.loads((reimagenet / "class_update_config.json").read_text(encoding="utf-8"))["eq_classes"].values():
        same[a].add(b)
        same[b].add(a)
    with open(reimagenet / "reannotation.jsonl", encoding="utf-8") as file:
        labels = {r["image_name"]: set(r["reannotated_labels"]) for r in map(json.loads, file)}
    votes = {}
    if biologists:
        with open(biologists, newline="", encoding="utf-8-sig") as file:
            votes = {f"ILSVRC2012_val_{int(r['Image Number']):08d}.JPEG": float(r["Correct ID"]) for r in csv.DictReader(file)}
    rows = []
    for shard in sorted(parquet.glob("validation-*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(256):
            for image, label in zip(batch["image"].to_pylist(), batch["label"].to_pylist()):
                synset = synsets[label]
                name = f"{Path(image['path']).name.split('.')[0].removesuffix(f'_{synset}')}.JPEG"
                _write(output / "images" / synset / name, image["bytes"])
                new, vote = labels[name], votes.get(name)
                if ({label} | same[label]) & new:
                    state = CORRECT
                else:
                    state = UNCERTAIN if -1 in new or not new else WRONG
                rows.append({"image": f"{synset}/{name}", "class_id": synset, "reimagenet_wrong_label": state,
                             "reimagenet_wrong_or_no_object": state if new else WRONG,
                             "biologists": "" if vote is None else WRONG if vote < 0 else CORRECT if vote > 0 else UNCERTAIN})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="dataset", required=True)
    options = {"cifar10h": ("archive", "counts"), "food101n": ("archive",), "imagenet": ("parquet", "reimagenet", "biologists")}
    for name, wanted in options.items():
        command = commands.add_parser(name)
        for option in wanted:
            command.add_argument(f"--{option}", type=Path, required=option != "biologists")
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    rows = globals()[args.pop("dataset")](**args)
    args["output"].mkdir(parents=True, exist_ok=True)
    with open(args["output"] / "reference.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} images, {len({r['class_id'] for r in rows})} classes")
    for column in list(rows[0])[2:]:
        print(f"  {column}: {dict(Counter(r[column] or 'not checked' for r in rows))}")


if __name__ == "__main__":
    main()
