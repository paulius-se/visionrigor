"""Read a finished audit from disk. Reviewing and evaluating only need these files.

An image is identified by the hash of its content together with its class folder. Pair ids
are positions within one run and are never used to match anything across runs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from visionrigor.dataset import DatasetError

KIND = "embedding_audit"
SCORES = "anomaly_scores.csv"
NEIGHBOURS = "neighbours.json"
Key = tuple[str, str]  # (image_sha256, class_id)


def read_config(directory: Path) -> dict:
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DatasetError(f"{directory} is not a readable run directory") from error
    return config if isinstance(config, dict) else {}


class Run:
    """Scores, ranks and image identities of one audit."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.config = read_config(directory)
        if self.config.get("kind") != KIND:
            hint = " For experiments with vision-language models use: visionrigor vlm report" if "models" in self.config else ""
            raise DatasetError(f"{directory} was not written by visionrigor audit.{hint}")
        self.root = self._root()
        self.dataset = self.root.name
        try:
            with open(directory / SCORES, newline="", encoding="utf-8") as handle:
                self.rows = list(csv.DictReader(handle))
        except OSError as error:
            raise DatasetError(f"{directory} has no {SCORES}. Was the audit interrupted?") from error
        self._complete_old_runs()
        self.methods = [name[:-5] for name in self.rows[0] if name.endswith("_rank")]
        self.models = [name for name in self.rows[0] if name.startswith("vlm_")]
        self.classes = sorted({row["assigned_class"] for row in self.rows})

    def _root(self) -> Path:
        for name in ("source_root", "source_directory"):
            if name in self.config:
                return Path(self.config[name])
        experiment = self.directory.parent / self.config.get("source_experiment", "")
        return Path(read_config(experiment)["source"]["root"])

    def _complete_old_runs(self) -> None:
        """Before version 0.1 the table had neither content hashes nor class folders."""
        for row in self.rows:
            row.setdefault("class_id", row["image_path"].split("/")[0])
            if "image_sha256" not in row:
                try:
                    row["image_sha256"] = hashlib.sha256((self.root / row["image_path"]).read_bytes()).hexdigest()
                except OSError as error:
                    raise DatasetError(f"this run has no image hashes, and {row['image_path']} cannot be read") from error

    def neighbours(self) -> dict | None:
        path = self.directory / NEIGHBOURS
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def order(self, method: str = "combined", per_class: bool = False) -> list[dict]:
        """Rows from most to least suspicious."""
        if not per_class:
            return sorted(self.rows, key=lambda r: int(r[f"{method}_rank"]))
        size: dict[str, int] = {}
        for row in self.rows:
            size[row["assigned_class"]] = size.get(row["assigned_class"], 0) + 1
        place = lambda r: (int(r[f"{method}_rank_in_class"]) - 0.5) / size[r["assigned_class"]]
        return sorted(self.rows, key=lambda r: (place(r), int(r[f"{method}_rank"])))


def key(row: dict) -> Key:
    return row["image_sha256"], row["class_id"]
