"""Human annotations: reading, merging and checking. Nothing is ever overwritten silently.

An annotation belongs to an image content and the class folder it was judged in, so it stays
valid in other runs and for copies of the file. Exports of version 0.0.1 had no content hash.
They are matched by path and class within one run, never by their pair ids.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from visionrigor.dataset import DatasetError, _delimiter, normalize
from visionrigor.runs import Key, Run, key

CORRECT, INCORRECT, UNASSESSABLE = "Correct label", "Incorrect label", "Unassessable"
AMBIGUOUS, QUALITY, SKIP = "Ambiguous", "Other quality issue", "Skip"
LABELS = (CORRECT, INCORRECT, UNASSESSABLE, AMBIGUOUS, QUALITY, SKIP)
ISSUES = (
    "Empty image or background", "Occlusion", "Poor image quality", "Multiple objects", "Incorrect crop", "Unexpected object", "Other",
)  # fmt: skip


@dataclass(frozen=True)
class Annotation:
    image_sha256: str  # empty in old exports until it is matched to a run
    dataset: str
    class_id: str
    assigned_class: str
    image_path: str
    annotation: str
    issue: str = ""
    corrected_class: str = ""
    comment: str = ""
    annotated_at: str = ""
    source: str = ""  # the file it came from

    @property
    def key(self) -> Key:
        return self.image_sha256, self.class_id

    def verdict(self) -> tuple[str, str, str]:
        return self.annotation, normalize(self.corrected_class), self.issue


COLUMNS = [f.name for f in fields(Annotation)]


def read(path: Path) -> tuple[list[Annotation], list[str]]:
    """Annotations of one file, and problems with single rows."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter=_delimiter(handle))
            names = reader.fieldnames or []
            lacking = [n for n in ("annotation", "assigned_class") if n not in names]
            if lacking or not ({"image_sha256", "class_id"} <= set(names) or "image_path" in names):
                raise DatasetError(f"{path}: not an annotation export, missing {', '.join(lacking) or 'image_sha256 and class_id'}")
            rows = [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]
    except (OSError, UnicodeDecodeError) as error:
        raise DatasetError(f"cannot read {path}: {error}") from error
    known = {normalize(label): label for label in LABELS}
    result, problems = [], []
    for line, row in enumerate(rows, start=2):
        label = known.get(normalize(row["annotation"]))
        if not label:
            what = f"unknown annotation '{row['annotation']}'" if row["annotation"] else "a comment without an annotation"
            problems.append(f"{path.name}, line {line}: {what}, not used")
            continue
        values = {name: row.get(name, "") for name in COLUMNS} | {"annotation": label, "source": path.name}
        # The export protects spreadsheet users by putting ' in front of formulas.
        values["comment"] = re.sub(r"^'(?=[=+\-@])", "", values["comment"])
        result.append(Annotation(**values))
    return result, problems


def write(path: Path, annotations: list[Annotation]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        for annotation in annotations:
            row = asdict(annotation)
            writer.writerow({k: "'" + v if re.match(r"[=+\-@]", v) else v for k, v in row.items()})


@dataclass
class Merged:
    annotations: dict[Key, Annotation] = field(default_factory=dict)
    conflicts: dict[Key, list[Annotation]] = field(default_factory=dict)  # left out of `annotations`
    repeated: int = 0  # the same judgement given in more than one file
    unmatched: list[Annotation] = field(default_factory=list)  # not an image of this run
    by_path: int = 0  # old exports, matched by path
    notes: list[str] = field(default_factory=list)


def _join(texts: list[str]) -> str:
    return " / ".join(dict.fromkeys(t for t in texts if t))


def _merge_one(group: list[Annotation]) -> Annotation | None:
    """One annotation from several of the same image, or None if they contradict each other."""
    real = [a for a in group if a.annotation != SKIP] or group  # skipping an image is not an opinion
    if len({a.annotation for a in real}) > 1:
        return None
    for name in ("corrected_class", "issue"):
        if len({normalize(getattr(a, name)) for a in real if getattr(a, name)}) > 1:
            return None
    first = lambda name: next((getattr(a, name) for a in reversed(real) if getattr(a, name)), "")
    return replace(
        real[-1], issue=first("issue"), corrected_class=first("corrected_class"), annotated_at=first("annotated_at"),
        comment=_join([a.comment for a in real]), source=_join([a.source for a in real]),
    )  # fmt: skip


def merge(files: list[list[Annotation]], run: Run | None = None, prefer_last: bool = False) -> Merged:
    """Combine files in the given order. Contradictions are set aside unless `prefer_last`."""
    result = Merged()
    by_key = {key(row): row for row in run.rows} if run else {}
    by_path = {(row["image_path"], row["assigned_class"]): row for row in run.rows} if run else {}
    groups: dict[Key, list[Annotation]] = defaultdict(list)
    for one_file in files:
        for a in one_file:
            if a.image_sha256:
                row = by_key.get(a.key)
            else:
                row = by_path.get((a.image_path, a.assigned_class))
                result.by_path += row is not None
            if run and row is None:
                result.unmatched.append(a)
                continue
            if row is not None and not a.image_sha256:
                a = replace(a, image_sha256=row["image_sha256"], class_id=row["class_id"], dataset=run.dataset)
            elif row is not None:
                a = replace(a, image_path=a.image_path or row["image_path"], dataset=a.dataset or run.dataset)
            groups[a.key].append(a)
    for identity, group in groups.items():
        merged = _merge_one(group)
        if merged is None and prefer_last:
            merged = replace(group[-1], source=group[-1].source)
            result.notes.append(f"{_where(group[-1])}: {len(group)} different annotations, used the last one ({merged.annotation})")
        if merged is None:
            result.conflicts[identity] = group
        else:
            result.annotations[identity] = merged
            result.repeated += len(group) - 1
    if run:
        elsewhere = Counter(a.dataset for a in result.annotations.values() if a.dataset != run.dataset)
        for name, count in elsewhere.items():
            result.notes.append(f"{count} annotation(s) were made in dataset '{name}' and apply here because content and class folder are the same")
    return result


def _where(a: Annotation) -> str:
    return a.image_path or f"image {a.image_sha256[:12]}"


def _names(comment: str, label: str) -> bool:
    """Does the comment mention this class? Ignores spaces, so 'pine apple' names 'pineapple'."""
    squashed = re.sub(r"\W+", "", comment.lower())
    return any(re.sub(r"\W+", "", word) in squashed for word in normalize(label).split() if len(word) > 3)


def _names_fully(comment: str, label: str) -> bool:
    words = normalize(comment).split()
    return all(any(w.startswith(part) for w in words) for part in normalize(label).split())


def inconsistencies(annotations: list[Annotation], classes: list[str]) -> list[tuple[Annotation, str]]:
    """Annotations that may be slips. They are reported, never changed."""
    found = []
    for a in annotations:
        same = normalize(a.corrected_class) == normalize(a.assigned_class)
        if a.annotation == INCORRECT and a.corrected_class and same:
            found.append((a, "marked incorrect, but the corrected class is the assigned class"))
        elif a.annotation == CORRECT and a.corrected_class and not same:
            found.append((a, f"marked correct, but a corrected class is given ({a.corrected_class})"))
        elif a.annotation == INCORRECT and a.comment and not a.corrected_class and _names(a.comment, a.assigned_class):
            if not any(_names_fully(a.comment, c) for c in classes if normalize(c) != normalize(a.assigned_class)):
                found.append((a, "marked incorrect, but the comment seems to name the assigned class"))
        elif a.annotation in (UNASSESSABLE, INCORRECT) and re.search(r"\b(label|class) (is )?(correct|right|ok)\b", a.comment.lower()):
            found.append((a, f"marked '{a.annotation}', but the comment calls the label correct"))
    judged = defaultdict(set)
    for a in annotations:
        judged[a.image_sha256].add((a.class_id, a.annotation))
    for a in annotations:
        if a.annotation == CORRECT and len({c for c, label in judged[a.image_sha256] if label == CORRECT}) > 1:
            found.append((a, "the same picture is marked correct in more than one class"))
    return found
