"""Small helpers for reports: tables, numbers, intervals and files."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows] + [""]


def number(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def percent(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def share(part: int, whole: int) -> str:
    """Percentage with its counts, for example 95.0% (19/20)."""
    return "n/a" if not whole else f"{percent(part / whole)} ({part}/{whole})"


def wilson(part: int, whole: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval. Stays informative at 0/n and n/n."""
    if not whole:
        return None
    p = part / whole
    centre = p + z * z / (2 * whole)
    margin = z * math.sqrt(p * (1 - p) / whole + z * z / (4 * whole * whole))
    scale = 1 + z * z / whole
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def share_ci(part: int, whole: int) -> str:
    if not whole:
        return "n/a"
    low, high = wilson(part, whole)
    return f"{share(part, whole)} [{100 * low:.0f}–{100 * high:.0f}]"


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    for limit, divisor, unit in ((90, 1, "s"), (5400, 60, "min"), (172800, 3600, "h")):
        if seconds < limit:
            return f"{seconds / divisor:.1f} {unit}"
    return f"{seconds / 86400:.1f} days"


def megabytes(value: int | None) -> str:
    return "not measured" if value is None else f"{value} MB"


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")


def next_directory(root: Path, prefix: str) -> Path:
    """The first unused `prefix_NNN` below root."""
    numbers = [int(p.name[len(prefix) + 1 :]) for p in root.glob(f"{prefix}_*") if p.name[len(prefix) + 1 :].isdigit()]
    return root / f"{prefix}_{max(numbers, default=0) + 1:03d}"
