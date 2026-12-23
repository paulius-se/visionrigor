"""Minimal client for the local Ollama REST API, plus a vision smoke test."""

from __future__ import annotations

import base64
import http.client
import io
import json
import random
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from PIL import Image, ImageDraw

DEFAULT_HOST = "http://localhost:11434"
KEEP_ALIVE = "15m"
# Never use a configured HTTP proxy: requests contain images and must stay on this machine.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        """Connection problems, timeouts and server errors. Not rejected requests."""
        return self.status is None or self.status >= 500


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 120):
        if urlparse(host).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise OllamaError(f"refusing non-local host {host}: images must stay on this machine")
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.host + path, data, {"Content-Type": "application/json"})
        try:
            with _OPENER.open(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise OllamaError(f"HTTP {error.code}: {detail}", error.code) from error
        except TimeoutError as error:
            raise OllamaError(f"timed out after {timeout or self.timeout:.0f} s") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise OllamaError(f"timed out after {timeout or self.timeout:.0f} s") from error
            raise OllamaError(f"cannot reach Ollama at {self.host}, is it running? ({error.reason})") from error
        except (OSError, ValueError, http.client.HTTPException) as error:  # connection resets, truncated bodies
            raise OllamaError(f"{type(error).__name__}: {error}") from error

    def version(self) -> str:
        return self._request("/api/version", timeout=10).get("version", "unknown")

    def list_models(self) -> list[dict]:
        """Installed local models. Cloud-proxied entries are marked with remote=True."""
        models = []
        for entry in self._request("/api/tags", timeout=10).get("models", []):
            name, details = entry["name"], entry.get("details") or {}
            capabilities = entry.get("capabilities")
            if capabilities is None:  # older Ollama versions
                capabilities = self._request("/api/show", {"model": name}, 10).get("capabilities") or []
            models.append(
                {
                    "name": name,
                    "digest": entry.get("digest", ""),
                    "size_gb": round(entry.get("size", 0) / 1e9, 1),
                    "quantization": details.get("quantization_level", ""),
                    "format": details.get("format", ""),
                    "capabilities": capabilities,
                    "remote": bool(entry.get("remote_host") or entry.get("remote_model")) or name.endswith("cloud"),
                }
            )
        return models

    def loaded_models(self) -> list[dict]:
        return self._request("/api/ps", timeout=10).get("models", [])

    def unload(self, model: str) -> None:
        self._request("/api/generate", {"model": model, "keep_alive": 0}, 30)

    def chat(
        self,
        model: str,
        prompt: str,
        image_png: bytes,
        *,
        options: dict,
        schema: dict | None,
        send_think_false: bool,
        timeout: float | None = None,
    ) -> dict:
        body = {
            "model": model,
            "stream": False,
            "keep_alive": KEEP_ALIVE,
            "options": options,
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image_png).decode()]}],
        }
        if schema is not None:
            body["format"] = schema
        if send_think_false:
            body["think"] = False
        return self._request("/api/chat", body, timeout)


def response_metrics(response: dict) -> dict:
    """Ollama's own timing metrics, in seconds. Missing values stay None."""

    def seconds(key: str) -> float | None:
        value = response.get(key)
        return None if value is None else round(value / 1e9, 4)

    tokens, generation = response.get("eval_count"), seconds("eval_duration")
    return {
        "load_s": seconds("load_duration"),
        "prompt_eval_s": seconds("prompt_eval_duration"),
        "prompt_tokens": response.get("prompt_eval_count"),
        "cached_prompt_tokens": response.get("prompt_eval_cached_count"),
        "generation_s": generation,
        "generated_tokens": tokens,
        "tokens_per_s": round(tokens / generation, 1) if tokens and generation else None,
        "done_reason": response.get("done_reason"),
    }


def _color_image(color: str, max_size: int) -> bytes:
    size = (max_size, max_size * 3 // 4)
    # A slightly different background every time, so that Ollama cannot answer from its cache.
    image = Image.new("RGB", size, tuple(random.randint(225, 255) for _ in range(3)))
    ImageDraw.Draw(image).ellipse((size[0] // 4, size[1] // 5, size[0] * 3 // 4, size[1] * 4 // 5), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def smoke_test(client: OllamaClient, model: dict, options: dict, max_size: int | None) -> dict:
    """Check that the model really sees images, and find the request features it accepts.

    Two generated images that differ only in colour are described. A model that ignores
    images cannot get both right. The first request is the cold start, the second one is
    the warm-up. Features the backend rejects are dropped and recorded as fallbacks.
    """
    name = model["name"]
    settings = {"structured_output": True, "send_think_false": "thinking" in model["capabilities"]}
    result = {"ok": False, "error": "", "settings": settings, "fallbacks": [], "warnings": []}
    schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
    prompt = 'What color is the large shape in this image? Return only JSON: {"color": "<color name>"}'
    load_timeout = max(client.timeout, 300)  # large models can take minutes to load from disk

    for phase, color in (("cold", "red"), ("warm", "blue")):
        while True:
            started = time.perf_counter()
            try:
                response = client.chat(
                    name,
                    prompt,
                    _color_image(color, max_size or 1024),
                    options=options,
                    schema=schema if settings["structured_output"] else None,
                    send_think_false=settings["send_think_false"],
                    timeout=load_timeout,
                )
                break
            except OllamaError as error:
                rejected = error.status is not None and 400 <= error.status < 500 and error.status != 404
                if rejected and settings["send_think_false"] and "format" not in str(error).lower():
                    settings["send_think_false"] = False
                    result["fallbacks"].append("think parameter rejected, omitted")
                elif rejected and settings["structured_output"]:
                    settings["structured_output"] = False
                    result["fallbacks"].append("structured output rejected, relying on the prompt")
                else:
                    result["error"] = str(error)
                    return result
        wall = round(time.perf_counter() - started, 4)
        message = response.get("message") or {}
        result[phase] = {"wall_s": wall, "raw_response": message.get("content", ""), **response_metrics(response)}
        if message.get("thinking") and not result["warnings"]:
            result["warnings"].append("model generated reasoning tokens although thinking was not requested")
        if color not in message.get("content", "").lower():
            result["error"] = f"no working image input: {color} shape described as {message.get('content', '')[:80]!r}"
            return result
    try:
        for loaded in client.loaded_models():
            if loaded.get("name") == name:
                result["context_length"] = loaded.get("context_length")
    except OllamaError:
        pass  # informational only
    result["ok"] = True
    return result
