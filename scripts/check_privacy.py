"""Check that nothing private is about to leave this computer with the repository or a package.

    python scripts/check_privacy.py                  files that git tracks or would offer to add
    python scripts/check_privacy.py --history        also every version in the git history
    python scripts/check_privacy.py --dist dist/*    contents of built packages

Exit status 1 means that something was found. Private words, such as company or product names,
belong in local/private_terms.txt, which git ignores: one per line, "re:" starts a regular
expression, "#" a comment. A line of code that is a false alarm can carry "privacy-check: ok".

This is a safety net with simple rules. It cannot recognise every private detail.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TERMS = Path("local/private_terms.txt")
ALLOW = "privacy-check: ok"
MAX_BYTES = 300_000

FORBIDDEN_FOLDERS = ("local", "results", "datasets", "dataset", "cache", "reports", "annotations", "embedding_cache", "fixtures", ".venv")
FORBIDDEN_FILES = [
    (r"\.(jpe?g|png|webp|gif|bmp|tiff?|heic|avif|dng)$", "image file"),
    (r"\.(npz|npy|parquet|pkl|pickle|pt|pth|safetensors|onnx|bin|jsonl|sqlite3?|db)$", "embeddings, model weights or stored results"),
    (r"(^|/)(annotations?_|blind_review|anomaly_scores|class_summary|confusions|duplicates|pairs|predictions|filter_)[^/]*\.(csv|json|html|md)$", "generated result"),
    (r"(^|/)(review|pairs|evaluation|neighbours)[^/]*\.(html|json)$", "generated report"),
    (r"(^|/)(\.env[^/]*|id_[a-z0-9]+|[^/]*\.pem|[^/]*\.key|credentials[^/]*|secrets?\.[^/]*)$", "possible credentials"),
    (r"(^|/)\.DS_Store$", "system file with folder names"),
]
ALLOWED_FILES = {"src/visionrigor/templates/review.html", "visionrigor/templates/review.html", "results/.gitkeep"}
# The only pictures that may be published. A person looked at exactly this content, made by
# scripts/make_screenshot.py from the synthetic demo. Any other content or name is reported.
APPROVED_PICTURES = {"7709521eb960ef0dde4eb81b6099d1da40a561b2f6d8f32432e85693d30203d3": "docs/assets/review-demo.png"}

CONTENT = [
    (r"(?<![\w.])/(?:Users|home)/(?!(?:you|user|name|me|runner)\b)[\w.-]+", "path in a home directory"),
    (r"\b[A-Za-z]:\\Users\\[\w.-]+", "path in a home directory"),
    (r"data:image/[a-z+.-]+;base64,[A-Za-z0-9+/]{64}", "embedded picture"),
    (r"[A-Za-z0-9+/]{400}", "long encoded data"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY", "private key"),
    (r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}|\bhf_[A-Za-z0-9]{30,}|\bsk-[\w-]{20,}|\bxox[abprs]-[\w-]{10,}|\bglpat-[\w-]{20}|\bAIza[\w-]{35}", "access token"),
    (r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']", "possible secret"),
    (r"[\w.+-]+@(?!example\.|users\.noreply\.)[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}", "email address"),
]


def git(*command: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *command], check=True, capture_output=True).stdout


def load_terms(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    rules = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if line and not line.startswith("#"):
            # The report names the line, not the word, so its output can be shared.
            pattern = line[3:] if line.startswith("re:") else rf"(?<![^\W_]){re.escape(line)}(?![^\W_])"
            rules.append((f"(?i){pattern}", f"private term, line {number} of {path.name}"))
    return rules


def check(name: str, data: bytes, rules: list[tuple[str, str]]) -> list[str]:
    """Findings for one file. Names the place, does not repeat the private value."""
    if name in APPROVED_PICTURES.values() and APPROVED_PICTURES.get(hashlib.sha256(data).hexdigest()) == name:
        return []
    found = []
    if name not in ALLOWED_FILES:
        folders = name.lower().split("/")[:-1]
        if any(folder in FORBIDDEN_FOLDERS for folder in folders):
            found.append(f"{name}: in a private or generated folder")
        found += [f"{name}: {why}" for pattern, why in FORBIDDEN_FILES if re.search(pattern, name, re.IGNORECASE)]
    if len(data) > MAX_BYTES:
        found.append(f"{name}: unusually large ({len(data) // 1000} kB)")
    for pattern, why in rules:
        if "private term" in why and re.search(pattern, name):
            found.append(f"{name}: {why}, in the file name")
    if b"\0" in data[:8000]:
        return found + ([] if found else [f"{name}: binary file"])
    for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), start=1):
        if ALLOW not in line:
            found += [f"{name}:{number}: {why}" for pattern, why in CONTENT + rules if re.search(pattern, line)]
    return found


def repository_files() -> dict[str, list[bytes]]:
    """Files that are tracked or could be added: from the folder, and as staged."""
    files: dict[str, list[bytes]] = {}
    for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0"):
        if name and (ROOT / name).is_file():
            files.setdefault(name, []).append((ROOT / name).read_bytes())
    for entry in git("ls-files", "-z", "--stage").decode().split("\0"):
        if entry:
            (_, blob, _), name = entry.split("\t")[0].split(), entry.split("\t", 1)[1]
            data = git("cat-file", "blob", blob)
            if data not in files.get(name, []):
                files.setdefault(name, []).append(data)
    return files


def history_files() -> dict[str, list[bytes]]:
    files: dict[str, list[bytes]] = {}
    for line in git("rev-list", "--objects", "--all", "--reflog").decode().splitlines():
        blob, _, name = line.partition(" ")
        if name and git("cat-file", "-t", blob).strip() == b"blob":
            files.setdefault(name, []).append(git("cat-file", "blob", blob))
    return files


def commit_text(rules: list[tuple[str, str]]) -> list[str]:
    """Messages are checked with all rules. Author identities are listed for a decision."""
    found = []
    for entry in git("log", "--all", "--reflog", "--format=%h%x01%B%x00").decode().split("\0"):
        commit, _, message = entry.strip().partition("\x01")
        text = re.sub(r"(?m)^Co-Authored-By: .*$", "", message)
        found += [f"commit {commit}: {why}, in the message" for pattern, why in CONTENT + rules if re.search(pattern, text)]
    return found


def authors() -> list[str]:
    return sorted(set(git("log", "--all", "--format=%an <%ae>%n%cn <%ce>").decode().splitlines()))


def package_files(path: Path) -> dict[str, list[bytes]]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return {i.filename: [archive.read(i)] for i in archive.infolist() if not i.is_dir()}
    with tarfile.open(path) as archive:
        # The first folder is the name and version of the package.
        return {m.name.split("/", 1)[-1]: [archive.extractfile(m).read()] for m in archive.getmembers() if m.isfile()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", action="store_true", help="also check all versions of all files in the git history")
    parser.add_argument("--dist", type=Path, nargs="+", default=[], metavar="FILE", help="check built packages instead of the repository")
    parser.add_argument("--terms", type=Path, default=ROOT / TERMS, help=f"private words (default: {TERMS})")
    args = parser.parse_args(argv)
    rules = load_terms(args.terms)
    sources: list[tuple[str, dict[str, list[bytes]]]] = [(p.name, package_files(p)) for p in args.dist]
    if not args.dist:
        sources.append(("repository", repository_files()))
        if args.history:
            sources.append(("history", history_files()))
    problems = 0
    for title, files in sources:
        findings = sorted({f for name, versions in files.items() for data in versions for f in check(name, data, rules)})
        if title == "history":
            findings += commit_text(rules)
        print(f"{title}: {len(files)} files, {len(findings)} finding(s)")
        for finding in findings:
            print(f"  {finding}")
        problems += len(findings)
    if not args.dist and args.history:
        print("Names in the commits. They become public with the repository:")
        for author in authors():
            print(f"  {author}")
    if not rules:
        print(f"note: no private words configured. Create {TERMS} to check for names of people, companies and products.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
