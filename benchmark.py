"""Benchmark local Ollama vision models on image-text verification.

See README.md for usage, or run: python benchmark.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import dataset as ds
from evaluate import load_experiment, write_reports
from ollama_client import DEFAULT_HOST, OllamaClient, OllamaError, response_metrics, smoke_test

VERSION = "0.0.1"
HERE = Path(__file__).resolve().parent
MAX_CONSECUTIVE_FAILURES = 5
BLOCK = 10  # images per ordering block, see build_tasks


# --- Prompts and responses -------------------------------------------------------


def load_prompt(strategy: str, explain: bool) -> dict:
    version = {"direct": "direct_explain_v1" if explain else "direct_v1", "independent": "independent_v1"}[strategy]
    text = (HERE / "prompts" / f"{version}.txt").read_text(encoding="utf-8").strip()
    return {"version": version, "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}


def render_prompt(template: str, expected_label: str | None) -> str:
    """The expected label is the only pair information that can reach a prompt."""
    if expected_label is None:
        return template
    return template.replace("{expected_label}", " ".join(expected_label.split()))


def response_schema(strategy: str, explain: bool) -> dict:
    if strategy == "independent":
        properties = {"subject": {"type": "string"}}
    else:
        properties = {"verdict": {"type": "string", "enum": list(ds.VERDICTS)}}
        if explain:
            properties["evidence"] = {"type": "string"}
    return {"type": "object", "properties": properties, "required": list(properties)}


def parse_response(strategy: str, raw: str) -> tuple[dict | None, str]:
    """Return (parsed, validation status). Tolerates code fences and surrounding prose."""
    key = "subject" if strategy == "independent" else "verdict"
    decoder, found, position, clean = json.JSONDecoder(), [], 0, True
    while (start := raw.find("{", position)) != -1:
        try:
            value, position = decoder.raw_decode(raw, start)
        except ValueError:
            position = start + 1
            continue
        if isinstance(value, dict) and isinstance(value.get(key), str) and value[key].strip():
            found.append(value)
    if not found:
        return None, "invalid: empty response" if not raw.strip() else f"invalid: no JSON object with '{key}'"
    if len({value[key].strip().upper() for value in found}) > 1:
        return None, "invalid: contradictory answers"
    parsed = found[0]
    parsed[key] = parsed[key].strip()
    if key == "verdict":
        parsed[key] = parsed[key].upper()
        if parsed[key] not in ds.VERDICTS:
            return None, "invalid: unknown verdict"
    try:
        json.loads(raw)
    except ValueError:
        clean = False
    return parsed, "valid" if clean else "extracted from surrounding text"


# --- Tasks -----------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One inference. Holds no original label, pair type or ground truth by design."""

    strategy: str
    image_path: str
    image_sha256: str
    expected_label: str | None  # None for independent identification
    image_error: str = ""


def build_tasks(pairs: list[ds.Pair], strategies: list[str], seed: int) -> dict[str, list[Task]]:
    """Unique inferences per strategy, in a seeded order shared by all models.

    Ollama reuses the prompt cache when consecutive requests share an image, which would
    make the second request look faster than it is. Images are therefore shuffled and
    processed in small blocks: first one label for every image of the block, then the
    next label. A run stopped by a time limit still covers all kinds of pairs. Repeats that
    cannot be avoided, such as many labels for a single image, are left out of latency.
    """
    tasks = {}
    for strategy in strategies:
        by_image: dict[str, dict[str | None, Task]] = {}
        for pair in pairs:
            label = pair.expected_label if strategy == "direct" else None
            task = Task(strategy, pair.image_path, pair.image_sha256, label, pair.image_error)
            by_image.setdefault(pair.image_sha256 or pair.image_path, {}).setdefault(label, task)
        images = [by_image[key] for key in sorted(by_image)]
        random.Random(f"{seed}:order").shuffle(images)
        ordered = []
        for start in range(0, len(images), BLOCK):
            block = [list(image.values()) for image in images[start : start + BLOCK]]
            block.sort(key=len, reverse=True)  # keeps an image with extra labels away from itself
            for turn in range(max(map(len, block))):
                ordered += [labels[turn] for labels in block if turn < len(labels)]
        tasks[strategy] = ordered
    return tasks


def cache_key(task: Task, model_digest: str, prompt_sha256: str, preprocessing: dict, inference: dict) -> str:
    identity = {
        "image": task.image_sha256 or task.image_path,
        "model": model_digest,
        "prompt": prompt_sha256,
        "strategy": task.strategy,
        "expected_label": task.expected_label,
        "preprocessing": preprocessing,
        # Explanations only exist for direct verification.
        "inference": inference if task.strategy == "direct" else {k: v for k, v in inference.items() if k != "explain"},
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


# --- Inference -------------------------------------------------------------------


def run_task(client: OllamaClient, model: dict, task: Task, config: dict, settings: dict, key: str) -> dict:
    """Run one inference. Problems are recorded, never raised."""
    prompt, inference = config["prompts"][task.strategy], config["inference"]
    record = {
        "record_type": "inference",
        "timestamp": _now(),
        "model": model["name"],
        "model_digest": model["digest"],
        "strategy": task.strategy,
        "image_path": task.image_path,
        "image_sha256": task.image_sha256,
        "original_size": None,
        "submitted_size": None,
        "expected_label": task.expected_label,
        "prompt_version": prompt["version"],
        "prompt_sha256": prompt["sha256"],
        "inference": {**inference["options"], **settings, "max_image_size": config["preprocessing"]["max_image_size"]},
        "status": "image_error",
        "validation": "",
        "raw_response": "",
        "parsed": None,
        "error": task.image_error,
        "retry_count": 0,
        "wall_s": 0.0,
        "cache_key": key,
    }
    started = time.perf_counter()
    if not task.image_error:
        try:
            data = (Path(config["source"]["root"]) / task.image_path).read_bytes()
            if hashlib.sha256(data).hexdigest() != task.image_sha256:
                raise ValueError("file changed since the experiment was created")
            image, original, submitted = ds.prepare_image(data, config["preprocessing"]["max_image_size"])
            record["original_size"], record["submitted_size"] = original, submitted
        except Exception as error:  # Pillow raises many types for damaged files
            record["error"] = f"{type(error).__name__}: {error}"
    if record["error"]:
        return record

    explain = inference["explain"]
    for attempt in range(2):
        record["retry_count"] = attempt
        try:
            response = client.chat(
                model["name"],
                render_prompt(prompt["text"], task.expected_label),
                image,
                options=inference["options"],
                schema=response_schema(task.strategy, explain) if settings["structured_output"] else None,
                send_think_false=settings["send_think_false"],
            )
        except OllamaError as error:
            record["status"], record["error"] = "request_failed", str(error)
            if error.retryable:
                continue
            break
        raw = (response.get("message") or {}).get("content") or ""
        parsed, validation = parse_response(task.strategy, raw)
        metrics = response_metrics(response)
        if parsed is None and metrics["done_reason"] == "length":
            validation += " (token limit reached)"
        record |= {
            "status": "ok" if parsed else "invalid_response",
            "validation": validation,
            "raw_response": raw,
            "parsed": parsed,
            "error": "" if parsed else validation,
            **metrics,
        }
        break
    record["wall_s"] = round(time.perf_counter() - started, 4)
    return record


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def is_finished(record: dict) -> bool:
    """Only transport failures and image errors are tried again on resume. An invalid
    answer is a result: at temperature 0 the same request would produce it again."""
    return record["record_type"] == "inference" and record["status"] in ("ok", "invalid_response")


class Progress:
    """Live pace of one model.

    As in the report, the time per image covers all requests made for it, separately for
    each strategy. An image counts as done once all of them are answered.
    """

    def __init__(self, tasks: list[Task], model: str):
        self.model = model
        self.open = Counter(self._image(task) for task in tasks)  # unanswered requests per image
        self.images = Counter(strategy for strategy, _ in self.open)
        self.requests = Counter(task.strategy for task in tasks)
        self.images_done, self.requests_done, self.seconds = Counter(), Counter(), Counter()
        self.updated = self.printed = time.perf_counter()
        self.live = sys.stdout.isatty()

    @staticmethod
    def _image(task: Task) -> tuple[str, str]:
        return task.strategy, task.image_sha256 or task.image_path

    def update(self, task: Task) -> None:
        now, strategy = time.perf_counter(), task.strategy
        self.requests_done[strategy] += 1
        self.seconds[strategy] += now - self.updated
        self.updated = now
        self.open[self._image(task)] -= 1
        self.images_done[strategy] += self.open[self._image(task)] == 0
        last = self.requests_done == self.requests
        if not self.live and not last and now - self.printed < 10:
            return
        self.printed = now
        pace = {s: self.seconds[s] / done for s, done in self.requests_done.items()}
        average = self.seconds.total() / self.requests_done.total()  # for a strategy not started yet
        left = sum((n - self.requests_done[s]) * pace.get(s, average) for s, n in self.requests.items())
        per_image = pace[strategy] * self.requests[strategy] / self.images[strategy]
        name = f"{self.model} {strategy}" if len(self.requests) > 1 else self.model
        minutes, seconds = divmod(round(left), 60)
        line = (
            f"[{self.images_done[strategy]}/{self.images[strategy]}] {name}  {per_image:.2f} s/image | "
            f"{60 / per_image:.1f} images/min | ETA {minutes}m {seconds:02d}s"
        )
        print(f"\r\033[K{line}" if self.live else line, end="\n" if last or not self.live else "", flush=True)


def run_experiment(directory: Path, client: OllamaClient, max_runtime_s: float | None = None) -> bool:
    """Run everything that is still missing. Returns True when nothing is left to do."""
    config, pairs, records = load_experiment(directory)
    tasks = build_tasks(pairs, config["strategies"], config["seed"])
    finished = {r["cache_key"] for r in records if is_finished(r)}
    attempted = {r["cache_key"] for r in records if r["record_type"] == "inference"}
    deadline = time.monotonic() + max_runtime_s if max_runtime_s else None
    complete = True

    path = directory / "predictions.jsonl"
    cut_off = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    with open(path, "a", encoding="utf-8") as output:

        def save(record: dict) -> None:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()

        if cut_off:
            output.write("\n")
        for model in config["models"]:
            pending = []
            for strategy in config["strategies"]:
                for task in tasks[strategy]:
                    args = (config["prompts"][strategy]["sha256"], config["preprocessing"], config["inference"])
                    key = cache_key(task, model["digest"], *args)
                    if key not in finished:
                        pending.append((task, key))
            # Earlier failures go last. Otherwise images that always fail would come first on
            # every resume, trip the consecutive failure limit and block the remaining ones.
            pending.sort(key=lambda item: item[1] in attempted)
            if not pending:
                print(f"{model['name']}: all results present")
                continue
            if deadline and time.monotonic() >= deadline:
                complete = False
                break
            complete &= _run_model(client, model, pending, config, save, deadline)
    return complete


def _run_model(client: OllamaClient, model: dict, pending: list, config: dict, save, deadline: float | None) -> bool:
    name = model["name"]
    try:
        others = [m["name"] for m in client.loaded_models() if m["name"] != name]
        if others:
            print(f"warning: also loaded in Ollama: {', '.join(others)}. Timings and memory may be affected.")
        client.unload(name)  # so that the first request is a real cold start
        print(f"\n{name}: loading and running the vision smoke test")
        check = smoke_test(client, model, config["inference"]["options"], config["preprocessing"]["max_image_size"])
        save({"record_type": "smoke_test", "timestamp": _now(), "model": name, "model_digest": model["digest"], **check})
        for text in check["fallbacks"] + check["warnings"]:
            print(f"{name}: {text}")
        if not check["ok"]:
            print(f"{name}: skipped. {check['error']}")
            return False
        print(f"{name}: cold start {check['cold']['wall_s']:.2f} s, warm {check['warm']['wall_s']:.2f} s")

        progress, failures = Progress([task for task, _ in pending], name), 0
        for task, key in pending:
            if deadline and time.monotonic() >= deadline:
                print(f"\n{name}: time limit reached")
                return False
            record = run_task(client, model, task, config, check["settings"], key)
            save(record)
            progress.update(task)
            failures = failures + 1 if record["status"] == "request_failed" else 0
            if failures == MAX_CONSECUTIVE_FAILURES:
                print(f"\n{name}: stopped after {failures} failed requests in a row. Last error: {record['error']}")
                return False
        return True
    except OllamaError as error:  # server gone while preparing the model: keep going to the report
        print(f"{name}: skipped. {error}")
        return False
    finally:
        try:
            client.unload(name)
        except OllamaError:
            pass


# --- Command line ----------------------------------------------------------------


def _image_size(value: str) -> int | None:
    if value.lower() == "original":
        return None
    if not value.isdigit() or int(value) < 32:
        raise argparse.ArgumentTypeError("must be a pixel count of at least 32, or 'original'")
    return int(value)


def _positive(value: str) -> int:
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument_group("input").add_argument
    add("--dataset", type=Path, help="directory with one subdirectory per class")
    add("--manifest", type=Path, help="CSV with image_path, expected_label and optional ground_truth")
    add("--classes", nargs="+", metavar="CLASS", help="use exactly these class directories")
    add("--class-map", type=Path, help="CSV class_id,description with readable class names")
    add("--max-classes", type=_positive, default=10)
    add("--images-per-class", type=_positive, default=100)
    add("--negative-per-image", type=int, default=0, metavar="N", help="random wrong labels per image")
    add("--confusing-pairs", type=Path, help="CSV of similar class pairs, tested as separate hard negatives")
    add("--aliases", type=Path, help="CSV alias,label for matching independently named subjects")
    add("--seed", type=int, default=42)
    add = parser.add_argument_group("models").add_argument
    add("--model", nargs="+", action="extend", metavar="NAME", help="one or more installed models")
    add("--all-vision-models", action="store_true", help="every installed local model with image support")
    add("--list-models", action="store_true", help="list installed models and exit")
    add("--smoke-test", action="store_true", help="only check image support of the chosen models, no dataset needed")
    add("--host", default=DEFAULT_HOST, help="local Ollama address (default: %(default)s)")
    add = parser.add_argument_group("inference").add_argument
    add("--strategy", choices=["direct", "independent", "both"], default="direct")
    add("--explain", action="store_true", help="ask for one sentence of evidence (direct strategy, slower)")
    add("--max-image-size", type=_image_size, default=512, metavar="PIXELS|original")
    add("--temperature", type=float, default=0)
    add("--num-ctx", type=_positive, default=4096)
    add("--num-predict", type=_positive, help="maximum generated tokens (default: 64, or 128 with --explain)")
    add("--timeout", type=float, default=120, help="seconds per request (default: %(default)s)")
    add = parser.add_argument_group("execution").add_argument
    add("--dry-run", action="store_true", help="show the selection and request counts, write nothing")
    add("--max-runtime", type=float, metavar="MINUTES", help="stop cleanly after this time, resumable")
    add("--output", type=Path, help="experiment directory (default: results/experiment_NNN)")
    add("--resume", type=Path, metavar="DIR", help="continue an experiment with its saved configuration")
    args = parser.parse_args(argv)

    if args.resume:
        allowed = {"resume", "timeout", "max_runtime", "host"}
        changed = [k for k, v in vars(args).items() if k not in allowed and v != parser.get_default(k)]
        if changed:
            parser.error(f"--resume uses the saved configuration, remove: {', '.join(changed)}")
    elif not (args.list_models or args.smoke_test):
        if bool(args.dataset) == bool(args.manifest):
            parser.error("give either --dataset or --manifest")
        if not (args.model or args.all_vision_models or args.dry_run):
            parser.error("give --model or --all-vision-models")
    if args.smoke_test and not (args.model or args.all_vision_models):
        parser.error("--smoke-test needs --model or --all-vision-models")
    if args.model and args.all_vision_models:
        parser.error("give either --model or --all-vision-models")
    if args.manifest and (args.classes or args.class_map or args.negative_per_image or args.confusing_pairs):
        parser.error("class selection, class maps and generated negatives need --dataset")
    if args.negative_per_image < 0:
        parser.error("--negative-per-image cannot be negative")
    if args.explain and args.strategy == "independent":
        parser.error("--explain needs the direct strategy")
    return args


def choose_models(installed: list[dict], names: list[str] | None) -> list[dict]:
    """Requested models, or all local models with vision support. Never cloud models."""
    local = {m["name"]: m for m in installed if not m["remote"]}
    if names:
        chosen = []
        for name in names:
            model = local.get(name) or local.get(f"{name}:latest")
            if not model:
                raise ds.DatasetError(f"model '{name}' is not installed locally. Installed: {', '.join(local) or 'none'}")
            if "vision" not in model["capabilities"]:
                print(f"warning: {name} does not report vision support, the smoke test will decide")
            chosen.append(model)
    else:
        chosen = [m for m in local.values() if "vision" in m["capabilities"]]
        if not chosen:
            raise ds.DatasetError("no installed local model reports vision support")
    unique: dict[str, dict] = {}
    for model in chosen:
        same = unique.setdefault(model["digest"], model)
        if same["name"] != model["name"]:
            print(f"{model['name']} is identical to {same['name']} and is not run twice")
    return list(unique.values())


def print_plan(info: dict, pairs: list[ds.Pair], tasks: dict[str, list[Task]], models: list[dict]) -> None:
    print("Classes:")
    for entry in info["classes"]:
        available = "" if entry["available"] is None else f" of {entry['available']}"
        label = "" if entry["label"] == entry["class_id"] else f" ({entry['label']})"
        print(f"  {entry['class_id']}{label}: {entry['selected']}{available} images")
    for warning in info["warnings"]:
        print(f"  note: {warning}")
    kinds: dict[str, int] = {}
    for pair in pairs:
        kinds[pair.pair_type] = kinds.get(pair.pair_type, 0) + 1
    broken = len({p.image_path for p in pairs if p.image_error})
    print(f"Unique images: {len({p.image_sha256 or p.image_path for p in pairs})}" + (f" ({broken} unreadable)" * bool(broken)))
    print(f"Image-text pairs: {len(pairs)} ({', '.join(f'{v} {k}' for k, v in kinds.items())})")
    per_model = sum(len(t) for t in tasks.values())
    print(f"Requests per model: {per_model} ({', '.join(f'{len(t)} {s}' for s, t in tasks.items())})")
    if models:
        print(f"Models: {', '.join(m['name'] for m in models)}")
        print(f"Total requests: {per_model * len(models)}, plus 2 smoke test requests per model")


def next_directory(root: Path) -> Path:
    numbers = [int(p.name[11:]) for p in root.glob("experiment_*") if p.name[11:].isdigit()]
    return root / f"experiment_{max(numbers, default=0) + 1:03d}"


def create_experiment(args, client: OllamaClient, pairs, info: dict, models: list[dict], strategies: list[str]) -> Path:
    directory = args.output or next_directory(HERE / "results")
    if directory.exists() and any(directory.iterdir()):
        raise ds.DatasetError(f"{directory} is not empty. Use --resume to continue an experiment")
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "version": VERSION,
        "created": _now(),
        "source": {
            "kind": "directory" if args.dataset else "manifest",
            "root": str((args.dataset or args.manifest.parent).resolve()),
        },
        "seed": args.seed,
        "classes": info["classes"],
        "warnings": info["warnings"],
        "known_labels": info["known_labels"],
        "aliases": ds.load_aliases(args.aliases),
        "strategies": strategies,
        "models": models,
        "prompts": {s: load_prompt(s, args.explain) for s in strategies},
        "preprocessing": {"max_image_size": args.max_image_size, "format": "png", "resample": "lanczos"},
        "inference": {
            "options": {
                "temperature": args.temperature,
                "seed": args.seed,
                "num_ctx": args.num_ctx,
                "num_predict": args.num_predict or (128 if args.explain else 64),
                # Models ship with different penalties, which also affect greedy decoding.
                "presence_penalty": 0,
                "frequency_penalty": 0,
                "repeat_penalty": 1,
            },
            "think": False,
            "explain": args.explain,
        },
        "concurrency": 1,
        "ollama_version": client.version(),
        "platform": f"{platform.platform()} Python {platform.python_version()}",
    }
    ds.write_manifest(directory / "manifest.csv", pairs)
    (directory / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return directory


def check_resumable(directory: Path, installed: list[dict]) -> None:
    config, _, _ = load_experiment(directory)
    digests = {m["name"]: m["digest"] for m in installed}
    for model in config["models"]:
        if digests.get(model["name"]) != model["digest"]:
            state = "was updated" if model["name"] in digests else "is no longer installed"
            raise ds.DatasetError(f"{model['name']} {state} since this experiment started. Start a new experiment")


def run(args: argparse.Namespace) -> int:
    client = OllamaClient(args.host, args.timeout)

    if args.list_models:
        installed = client.list_models()
        print(f"{'MODEL':<32}{'SIZE':>9}  {'QUANT':<10}{'VISION':<8}{'THINKING':<10}DIGEST")
        for m in installed:
            flags = ["yes" if c in m["capabilities"] else "no" for c in ("vision", "thinking")]
            note = "  (cloud, never used)" if m["remote"] else ""
            print(f"{m['name']:<32}{m['size_gb']:>6} GB  {m['quantization']:<10}{flags[0]:<8}{flags[1]:<10}{m['digest'][:12]}{note}")
        return 0

    if args.smoke_test:
        options = {"temperature": 0, "num_ctx": args.num_ctx, "num_predict": args.num_predict or 64}
        failed = 0
        for model in choose_models(client.list_models(), args.model):
            client.unload(model["name"])
            check = smoke_test(client, model, options, args.max_image_size)
            client.unload(model["name"])
            failed += not check["ok"]
            print(f"{model['name']}: {'OK' if check['ok'] else 'FAILED ' + check['error']}")
            if check["ok"]:
                cold, warm = check["cold"], check["warm"]
                print(f"  cold {cold['wall_s']:.2f} s (load {cold['load_s']} s), warm {warm['wall_s']:.2f} s")
                print(f"  context {check.get('context_length')}, {check['settings']}")
            for text in check["fallbacks"] + check["warnings"]:
                print(f"  {text}")
        return 1 if failed else 0

    if args.resume:
        directory = args.resume
        check_resumable(directory, client.list_models())
    else:
        strategies = ["direct", "independent"] if args.strategy == "both" else [args.strategy]
        if args.dataset:
            pairs, info = ds.pairs_from_directory(
                args.dataset,
                classes=args.classes,
                max_classes=args.max_classes,
                images_per_class=args.images_per_class,
                seed=args.seed,
                class_map=ds.load_class_map(args.class_map),
                negatives_per_image=args.negative_per_image,
                confusing_pairs=ds.load_confusing_pairs(args.confusing_pairs),
            )
        else:
            pairs, info = ds.pairs_from_manifest(args.manifest)
        wants_models = args.model or args.all_vision_models
        models = choose_models(client.list_models(), args.model) if wants_models else []
        print_plan(info, pairs, build_tasks(pairs, strategies, args.seed), models)
        if args.dry_run:
            print("Dry run: nothing was written and no inference was made.")
            return 0
        directory = create_experiment(args, client, pairs, info, models, strategies)
    print(f"Experiment: {directory}")

    interrupted = complete = False
    try:
        complete = run_experiment(directory, client, args.max_runtime * 60 if args.max_runtime else None)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Completed results are saved.")
    print(f"\nReport: {write_reports(directory)}")
    if not complete:
        print(f"Incomplete. Continue with: python benchmark.py --resume {directory}")
    return 130 if interrupted else 0 if complete else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ds.DatasetError, OllamaError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
