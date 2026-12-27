"""DINOv2 image embeddings with a persistent, resumable cache.

torch and transformers are only imported when an embedding is actually missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from visionrigor import dataset as ds
from visionrigor.duplicates import FingerprintCache, fingerprint

try:
    import resource
except ImportError:  # not on Windows. Only the report about memory needs it
    resource = None

# The revision is pinned, so weights and recommended preprocessing cannot change silently.
MODEL = {
    "model": "facebook/dinov2-small",
    "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "dimension": 384,
    "pooling": "normalized CLS token",
    "preprocessing": "model default: shortest edge 256 bicubic, centre crop 224, ImageNet normalisation",
    "cache_format": 1,
}
MODEL_FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]


class EmbeddingError(Exception):
    """A problem that should be shown without a traceback."""


def choose_device(torch, wanted: str) -> str:
    """`auto` is the Apple GPU if there is one. A device that is not available is replaced by the CPU."""
    available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    if wanted == "auto":
        return "mps" if available["mps"] else "cpu"
    if not available[wanted]:
        print(f"{wanted} is not available on this computer, using the CPU")
        return "cpu"
    return wanted


class DinoEncoder:
    """Turns PIL images into L2-normalized embeddings, on the Apple GPU if there is one."""

    def __init__(self, device: str = "auto", download: bool = False):
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "0" if download else "1"
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoImageProcessor, Dinov2Model
            from transformers.utils import logging
        except ImportError as error:
            raise EmbeddingError(f"{error}. Install the extra packages: pip install -e '.[embeddings]' in the folder of VisionRigor") from error
        started = time.perf_counter()
        try:
            folder = snapshot_download(
                MODEL["model"], revision=MODEL["revision"], allow_patterns=MODEL_FILES, token=False,
                local_files_only=not download,
            )  # fmt: skip
        except Exception as error:  # huggingface_hub raises many types
            hint = "" if download else " It is not on this computer yet. Add --download-model to fetch it once (88 MB)."
            raise EmbeddingError(f"cannot load {MODEL['model']}.{hint} ({type(error).__name__})") from error
        self.download_s = time.perf_counter() - started if download else 0.0
        logging.disable_progress_bar()
        self.torch = torch
        self.device = choose_device(torch, device)
        self.processor = AutoImageProcessor.from_pretrained(folder, backend="pil")
        self.model = Dinov2Model.from_pretrained(folder).eval().to(self.device)
        self.preprocess_s = 0.0

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        started = time.perf_counter()
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        self.preprocess_s += time.perf_counter() - started
        try:
            vectors = self._forward(pixels)
        except RuntimeError as error:
            if self.device == "cpu":
                raise
            print(f"{self.device} failed, continuing on the CPU: {error}")
            self.device = "cpu"
            self.model.to("cpu")
            vectors = self._forward(pixels)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _forward(self, pixels) -> np.ndarray:
        with self.torch.inference_mode():
            return self.model(pixel_values=pixels.to(self.device)).pooler_output.float().cpu().numpy()

    def gpu_memory(self) -> int | None:
        return self.torch.mps.driver_allocated_memory() if self.device == "mps" else None


class EmbeddingCache:
    """Embeddings by image content, in one folder per model configuration.

    Every batch is one small file that is written completely or not at all. An interrupted
    run therefore loses at most one batch, and changed images or settings are never mixed up.
    """

    def __init__(self, root: Path, identity: dict = MODEL):
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        self.directory = root / f"{identity['model'].split('/')[-1]}-{key}"
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "model.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        self.vectors: dict[str, np.ndarray] = {}
        for path in sorted(self.directory.glob("*.npz")):
            with np.load(path, allow_pickle=False) as shard:
                self.vectors.update(zip(shard["images"].tolist(), shard["vectors"]))

    def add(self, images: list[str], vectors: np.ndarray) -> None:
        name = hashlib.sha256("".join(images).encode()).hexdigest()[:20]
        temporary = self.directory / f"{name}.tmp"
        with open(temporary, "wb") as handle:
            np.savez(handle, images=np.array(images), vectors=vectors.astype(np.float32))
        temporary.replace(self.directory / f"{name}.npz")
        self.vectors.update(zip(images, vectors))

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.directory.glob("*.npz"))

    def log_run(self, run: dict) -> None:
        with open(self.directory / "runs.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(run) + "\n")

    def runs(self) -> list[dict]:
        path = self.directory / "runs.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def peak_memory_mb() -> int | None:
    """Peak memory of this process, or None where Python cannot tell."""
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6)  # Linux reports KiB


def extract(
    files: dict[str, Path],
    cache: EmbeddingCache,
    make_encoder,
    *,
    batch_size: int = 16,
    cooldown: float = 0.0,
    deadline: float | None = None,
    prints: FingerprintCache | None = None,
) -> tuple[dict[str, str], bool]:
    """Embed every image that is not cached yet. Returns (errors by image hash, complete).

    With `prints`, the fingerprint is taken from the same decoded image.
    """
    missing = [sha for sha in files if sha not in cache.vectors]
    if not missing:
        print(f"Embeddings: all {len(files)} in the cache, model not loaded")
        return {}, True
    print(f"Embeddings: {len(files) - len(missing)} cached, {len(missing)} to compute")
    started = time.perf_counter()
    encoder = make_encoder()
    download_s = getattr(encoder, "download_s", 0.0)
    init_s = time.perf_counter() - started - download_s

    errors: dict[str, str] = {}
    done, complete, decode_s, encode_s, first_batch_s, cooldown_s = 0, True, 0.0, 0.0, None, 0.0
    print_s, reported = 0.0, time.monotonic()
    started = time.perf_counter()
    try:
        for start in range(0, len(missing), batch_size):
            if deadline and time.monotonic() >= deadline:
                complete = False
                break
            if start and cooldown:
                time.sleep(cooldown)
                cooldown_s += cooldown
            batch_started = time.perf_counter()
            keys, images = [], []
            for sha in missing[start : start + batch_size]:
                try:
                    data = files[sha].read_bytes()
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError("file changed since it was listed")
                    images.append(ds.open_image(data)[0])
                    keys.append(sha)
                except Exception as error:  # Pillow raises many types for damaged files
                    errors[sha] = f"{type(error).__name__}: {error}"
            decoded = time.perf_counter()
            decode_s += decoded - batch_started
            if keys and prints is not None:
                prints.add(keys, [fingerprint(image) for image in images])
                print_s += time.perf_counter() - decoded
                decoded = time.perf_counter()
            if keys:
                cache.add(keys, encoder(images))
                done += len(keys)
            encode_s += time.perf_counter() - decoded
            first_batch_s = first_batch_s or time.perf_counter() - batch_started
            if time.monotonic() - reported > 10:
                reported = time.monotonic()
                left = (len(missing) - done) * (time.perf_counter() - started) / max(done, 1)
                print(f"  {done} of {len(missing)} images, about {left:.0f} s left", flush=True)
    finally:  # also log an interrupted run
        wall_s = time.perf_counter() - started - cooldown_s
        if done:
            cache.log_run(
                {
                    "images": done,
                    "device": getattr(encoder, "device", "unknown"),
                    "batch_size": batch_size,
                    "download_s": round(download_s, 3),
                    "initialization_s": round(init_s, 3),
                    "extraction_s": round(wall_s, 3),
                    "of_which_reading_and_decoding_s": round(decode_s, 3),
                    "of_which_fingerprints_s": round(print_s, 3),
                    "of_which_preprocessing_model_and_cache_s": round(encode_s, 3),
                    "of_which_preprocessing_s": round(getattr(encoder, "preprocess_s", 0.0), 3),
                    "first_batch_s": round(first_batch_s or 0, 3),
                    "cooldown_s": round(cooldown_s, 3),
                    "images_per_s": round(done / wall_s, 1),
                    "peak_process_memory_mb": peak_memory_mb(),
                    "gpu_memory_mb": round((getattr(encoder, "gpu_memory", lambda: None)() or 0) / 1e6) or None,
                }
            )
            print(f"Embeddings: {done} images in {wall_s:.1f} s ({done / wall_s:.0f} images/s), setup {init_s:.1f} s")
    return errors, complete
