import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import MODEL, FakeClient

from visionrigor import dataset as ds
from visionrigor.vlm import benchmark as bm
from visionrigor.vlm.evaluate import read_records
from visionrigor.vlm.ollama_client import OllamaClient, OllamaError, smoke_test

MATCH = '{"verdict": "MATCH"}'
OPTIONS = {"options": {"temperature": 0, "num_ctx": 4096}, "think": False, "explain": False}


def inferences(directory):
    return [r for r in read_records(directory / "predictions.jsonl") if r["record_type"] == "inference"]


# --- response parsing ---


@pytest.mark.parametrize(
    "raw, verdict, validation",
    [
        ('{"verdict": "MATCH"}', "MATCH", "valid"),
        ('{"verdict": " mismatch "}', "MISMATCH", "valid"),
        ('```json\n{"verdict": "UNCERTAIN"}\n```', "UNCERTAIN", "extracted from surrounding text"),
        ('It is {red}. {"verdict": "MATCH"} Done.', "MATCH", "extracted from surrounding text"),
        ('{"verdict": "MAYBE"}', None, "invalid: unknown verdict"),
        ('{"verdict": "MATCH"} {"verdict": "MISMATCH"}', None, "invalid: contradictory answers"),
        ('{"verdict": "MAT', None, "invalid: no JSON object with 'verdict'"),
        ('{"verdict": 1}', None, "invalid: no JSON object with 'verdict'"),
        ("[1, 2]", None, "invalid: no JSON object with 'verdict'"),
        ("", None, "invalid: empty response"),
    ],
)
def test_parse_verdict(raw, verdict, validation):
    parsed, status = bm.parse_response("direct", raw)
    assert (parsed and parsed["verdict"], status) == (verdict, validation)


def test_parse_subject_keeps_original_wording():
    assert bm.parse_response("independent", '{"subject": " Red Apple "}')[0] == {"subject": "Red Apple"}
    assert bm.parse_response("independent", '{"subject": ""}')[0] is None


# --- prompt isolation ---


def test_prompts_contain_only_the_expected_label(experiment):
    client = FakeClient(lambda prompt, image: MATCH if "verdict" in prompt else '{"subject": "apple"}')
    directory = experiment(client, "--strategy", "both", strategies=("direct", "independent"), negatives_per_image=1)
    bm.run_experiment(directory, client)
    direct = [c["prompt"] for c in client.calls if "verdict" in c["prompt"]]
    independent = [c["prompt"] for c in client.calls if "verdict" not in c["prompt"]]
    assert len(direct) == 28 and len(independent) == 14
    for prompt in direct:
        assert sum(f'"{label}"' in prompt for label in ("apple", "banana", "pear")) == 1
    assert len(set(independent)) == 1
    for prompt in direct + independent:
        for leak in (".png", "/", "data", "original", "synthetic", "ground"):
            assert leak not in prompt
    assert not any(label in independent[0] for label in ("apple", "banana", "pear"))


def test_tasks_cannot_carry_reference_information():
    assert set(bm.Task.__dataclass_fields__) == {"strategy", "image_path", "image_sha256", "expected_label", "image_error"}


def test_label_with_braces_and_newlines_is_inserted_literally():
    assert bm.render_prompt('"{expected_label}" {"verdict"}', "a {b}\n c") == '"a {b} c" {"verdict"}'


# --- tasks and cache identity ---


def test_identification_runs_once_per_unique_image(shapes):
    (shapes / "pear" / "copy.png").write_bytes((shapes / "pear" / "000.png").read_bytes())
    pairs, _ = ds.pairs_from_directory(shapes, negatives_per_image=2)
    tasks = bm.build_tasks(pairs, ["direct", "independent"], 42)
    assert len(tasks["independent"]) == 14  # 15 files, 14 different images
    assert all(t.expected_label is None for t in tasks["independent"])


def test_same_image_is_not_sent_twice_in_a_row(shapes):
    pairs, _ = ds.pairs_from_directory(shapes, negatives_per_image=1)
    pairs.append(replace(pairs[0], expected_label="cherry"))  # one image has more labels than the others
    for seed in range(50):
        order = [t.image_sha256 for t in bm.build_tasks(pairs, ["direct"], seed)["direct"]]
        assert len(order) == 29
        assert all(a != b for a, b in zip(order, order[1:])), f"seed {seed}"
    assert bm.build_tasks(pairs, ["direct"], 42) == bm.build_tasks(pairs, ["direct"], 42)


def test_cache_key_covers_everything_that_matters():
    def key(task=("direct", "a.png", "hash", "apple"), digest="m1", prompt="p1", size=512, **inference):
        return bm.cache_key(bm.Task(*task), digest, prompt, {"max_image_size": size}, {**OPTIONS, **inference})

    base = key()
    assert base == key()
    assert base == key(task=("direct", "renamed.png", "hash", "apple"))  # content counts, not the name
    variants = [
        key(task=("direct", "a.png", "other", "apple")),
        key(task=("direct", "a.png", "hash", "pear")),
        key(task=("independent", "a.png", "hash", None)),
        key(digest="m2"),
        key(prompt="p2"),
        key(size=256),
        key(options={"temperature": 1, "num_ctx": 4096}),
        key(explain=True),
    ]
    assert len({base, *variants}) == len(variants) + 1


# --- running and resuming ---


def test_resume_runs_only_what_is_missing(experiment):
    def interrupted(prompt, image):
        if len(client.calls) == 6:
            raise KeyboardInterrupt
        return MATCH

    client = FakeClient(interrupted)
    directory = experiment(client)
    with pytest.raises(KeyboardInterrupt):
        bm.run_experiment(directory, client)
    assert len(inferences(directory)) == 5
    assert client.unloaded[-1] == MODEL["name"]
    with open(directory / "predictions.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"record_type": "infer')  # crash in the middle of a write

    second = FakeClient(lambda prompt, image: MATCH)
    assert bm.run_experiment(directory, second) is True
    assert len(second.calls) == 14 - 5
    assert len({r["cache_key"] for r in inferences(directory)}) == 14
    # The first record after the cut-off line must not be glued to it and lost.
    assert [r["record_type"] for r in read_records(directory / "predictions.jsonl")].count("smoke_test") == 2

    third = FakeClient(lambda prompt, image: MATCH)
    assert bm.run_experiment(directory, third) is True
    assert third.calls == []


def test_failed_requests_are_retried_once_recorded_and_resumed(experiment):
    def unavailable(prompt, image):
        raise OllamaError("HTTP 500: crashed", 500)

    client = FakeClient(unavailable)
    directory = experiment(client)
    assert bm.run_experiment(directory, client) is False
    records = inferences(directory)
    assert len(records) == bm.MAX_CONSECUTIVE_FAILURES and len(client.calls) == 2 * len(records)
    assert all(r["status"] == "request_failed" and r["retry_count"] == 1 and "crashed" in r["error"] for r in records)

    healthy = FakeClient(lambda prompt, image: MATCH)
    assert bm.run_experiment(directory, healthy) is True
    assert len(healthy.calls) == 14


def test_images_that_always_fail_do_not_block_a_resumed_run(experiment, shapes):
    order = []
    broken = set()

    def answer(prompt, image):
        if len(order) == stop_after:
            raise KeyboardInterrupt
        order.append(image)
        if stop_after and len(order) % 2:  # every second image of the first run, so never two in a row
            broken.add(image)
        if image in broken:
            raise OllamaError("HTTP 400: cannot process this image", 400)
        return MATCH

    stop_after = 10
    directory = experiment(FakeClient(answer))
    with pytest.raises(KeyboardInterrupt):
        bm.run_experiment(directory, FakeClient(answer))
    assert len(broken) == bm.MAX_CONSECUTIVE_FAILURES

    stop_after = None
    assert bm.run_experiment(directory, FakeClient(answer)) is False
    assert len({r["cache_key"] for r in inferences(directory) if r["status"] == "ok"}) == 14 - len(broken)


def test_server_failure_between_models_still_ends_normally(experiment, capsys):
    client = FakeClient(lambda prompt, image: MATCH)

    def loaded_models():
        if client.calls:
            raise OllamaError("cannot reach Ollama")
        return []

    client.loaded_models = loaded_models
    models = (MODEL, {**MODEL, "name": "fake:2b", "digest": "def456"})
    directory = experiment(client, models=models)
    assert bm.run_experiment(directory, client) is False  # and does not raise, so that a report is written
    assert len(inferences(directory)) == 14
    assert "cannot reach Ollama" in capsys.readouterr().out


def test_rejected_request_is_not_retried(experiment):
    def rejected(prompt, image):
        raise OllamaError("HTTP 400: bad", 400)

    client = FakeClient(rejected)
    directory = experiment(client, images_per_class=1)
    bm.run_experiment(directory, client)
    assert len(client.calls) == 3
    assert all(r["retry_count"] == 0 for r in inferences(directory))


def test_invalid_answers_are_kept_as_results(experiment):
    client = FakeClient(lambda prompt, image: "I think it is an apple.")
    directory = experiment(client, images_per_class=1)
    bm.run_experiment(directory, client)
    assert {r["status"] for r in inferences(directory)} == {"invalid_response"}
    assert inferences(directory)[0]["raw_response"] == "I think it is an apple."
    again = FakeClient(lambda prompt, image: MATCH)
    bm.run_experiment(directory, again)
    assert again.calls == []


def test_unreadable_and_changed_images_are_recorded_without_a_request(experiment, shapes):
    (shapes / "pear" / "000.png").write_bytes(b"not an image")
    client = FakeClient(lambda prompt, image: MATCH)
    directory = experiment(client)
    (shapes / "pear" / "001.png").write_bytes((shapes / "apple" / "000.png").read_bytes())
    bm.run_experiment(directory, client)
    broken = {r["image_path"]: r["error"] for r in inferences(directory) if r["status"] == "image_error"}
    assert set(broken) == {"pear/000.png", "pear/001.png"}
    assert "changed" in broken["pear/001.png"]
    assert len(client.calls) == 12


def test_time_limit_stops_cleanly(experiment, ticking_clock):
    client = FakeClient(lambda prompt, image: MATCH)
    directory = experiment(client)
    assert bm.run_experiment(directory, client, max_runtime_s=1e-9) is False
    assert client.calls == []


def progress_lines(tasks, seconds, monkeypatch, capsys):
    """Every progress line of a run in which each request takes the given time of its strategy."""
    clock = [100.0]
    monkeypatch.setattr(bm.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(bm.sys.stdout, "isatty", lambda: True, raising=False)
    progress = bm.Progress(tasks, "fake:1b")
    for task in tasks:
        clock[0] += seconds[task.strategy]
        progress.update(task)
    return capsys.readouterr().out.replace("\033[K", "").strip().split("\r")


def test_progress_is_shown_per_image(monkeypatch, capsys):
    tasks = [bm.Task("direct", f"{n}.png", f"hash{n}", "apple") for n in range(4)]
    lines = progress_lines(tasks, {"direct": 2}, monkeypatch, capsys)
    assert lines[0] == "[1/4] fake:1b  2.00 s/image | 30.0 images/min | ETA 0m 06s"
    assert lines[-1] == "[4/4] fake:1b  2.00 s/image | 30.0 images/min | ETA 0m 00s"


def test_progress_counts_all_requests_of_an_image_per_strategy(monkeypatch, capsys):
    direct = [bm.Task("direct", f"{n}.png", f"hash{n}", label) for label in ("apple", "pear") for n in range(3)]
    named = [bm.Task("independent", f"{n}.png", f"hash{n}", None) for n in range(3)]
    lines = progress_lines(direct + named, {"direct": 2, "independent": 1}, monkeypatch, capsys)
    # Two requests per image: the pace is right from the start, images count once both are answered.
    assert lines[0] == "[0/3] fake:1b direct  4.00 s/image | 15.0 images/min | ETA 0m 16s"
    assert [line.split("]")[0] for line in lines[:6]] == ["[0/3", "[0/3", "[0/3", "[1/3", "[2/3", "[3/3"]
    # The second strategy has its own pace, which the slower first one must not distort.
    assert lines[6] == "[1/3] fake:1b independent  1.00 s/image | 60.0 images/min | ETA 0m 02s"
    assert lines[-1].startswith("[3/3] fake:1b independent") and lines[-1].endswith("ETA 0m 00s")


def test_original_images_are_unchanged(experiment, shapes):
    before = {p: p.read_bytes() for p in shapes.rglob("*.png")}
    client = FakeClient(lambda prompt, image: MATCH)
    bm.run_experiment(experiment(client), client)
    assert before == {p: p.read_bytes() for p in shapes.rglob("*.png")}


def test_records_contain_the_measurements(experiment):
    client = FakeClient(lambda prompt, image: MATCH)
    directory = experiment(client, images_per_class=1)
    bm.run_experiment(directory, client)
    record = inferences(directory)[0]
    assert record["model_digest"] == "abc123" and record["prompt_version"] == "direct_v1"
    assert record["original_size"] == record["submitted_size"] == [80, 60]
    assert record["generated_tokens"] == 8 and record["tokens_per_s"] == 100
    assert record["wall_s"] > 0 and record["inference"]["temperature"] == 0


# --- models and smoke test ---


def test_smoke_test_rejects_a_model_that_ignores_images():
    client = FakeClient(None)
    client.chat = lambda *a, **k: {"message": {"content": '{"color": "red"}'}}
    result = smoke_test(client, MODEL, {}, 512)
    assert not result["ok"] and "no working image input" in result["error"]


def test_smoke_test_drops_unsupported_features():
    client = FakeClient(None)
    original = client.chat

    def picky(*args, **kwargs):
        if kwargs["send_think_false"]:
            raise OllamaError("HTTP 400: does not support thinking", 400)
        if kwargs["schema"]:
            raise OllamaError("HTTP 400: format not supported", 400)
        return original(*args, **kwargs)

    client.chat = picky
    result = smoke_test(client, MODEL, {}, 512)
    assert result["ok"] and len(result["fallbacks"]) == 2
    assert result["settings"] == {"structured_output": False, "send_think_false": False}


def test_choose_models_skips_cloud_text_only_and_duplicates():
    def model(name, digest, vision=True, remote=False):
        return {"name": name, "digest": digest, "capabilities": ["vision"] * vision, "remote": remote}

    installed = [model("a:1", "1"), model("a:copy", "1"), model("text:1", "2", vision=False), model("big:cloud", "3", remote=True)]
    assert [m["name"] for m in bm.choose_models(installed, None)] == ["a:1"]
    with pytest.raises(ds.DatasetError, match="not installed locally"):
        bm.choose_models(installed, ["big:cloud"])


def test_non_local_host_is_refused():
    with pytest.raises(OllamaError, match="non-local"):
        OllamaClient("https://example.com")


@pytest.fixture
def http_server():
    """Start local HTTP servers that answer every request with the given body and headers."""
    servers = []

    def start(body, content_length=None):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.paths.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(content_length or len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        server.paths = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_requests_ignore_proxy_settings(http_server, monkeypatch):
    proxy, proxy_url = http_server(b'{"version": "proxy"}')
    _, ollama_url = http_server(b'{"version": "local"}')
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", proxy_url)
    assert OllamaClient(ollama_url).version() == "local"
    assert proxy.paths == []


def test_truncated_response_is_an_ordinary_error(http_server):
    _, url = http_server(b'{"version"', content_length=500)
    with pytest.raises(OllamaError) as error:
        OllamaClient(url).version()
    assert error.value.retryable


# --- command line ---


def test_dry_run_writes_nothing_and_needs_no_server(shapes, tmp_path, capsys):
    output = tmp_path / "out"
    code = bm.main(["--dataset", str(shapes), "--negative-per-image", "1", "--dry-run", "--output", str(output)])
    text = capsys.readouterr().out
    assert code == 0 and not output.exists()
    assert "Requests per model: 28" in text and "Unique images: 14" in text


def test_resume_refuses_new_settings(tmp_path):
    with pytest.raises(SystemExit):
        bm.parse_args(["--resume", str(tmp_path), "--max-image-size", "256"])
    assert bm.parse_args(["--resume", str(tmp_path), "--max-runtime", "5"]).max_runtime == 5


def test_config_does_not_store_ground_truth_and_is_valid_json(experiment):
    directory = experiment(FakeClient(None))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert config["inference"]["options"]["num_predict"] == 64 and config["inference"]["think"] is False
    assert "ground_truth" not in json.dumps(config)
