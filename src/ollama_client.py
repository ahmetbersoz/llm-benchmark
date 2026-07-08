"""Thin client around the Ollama HTTP API (/api/tags, /api/generate)."""

import json
import time

import requests


class OllamaClient:
    """Minimal Ollama API client used by the benchmarks."""

    def __init__(self, host, timeout=900):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def list_models(self):
        """Return the list of locally available model tags."""
        r = requests.get(f"{self.host}/api/tags", timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return [m["name"] for m in data.get("models", [])]

    def generate(self, model, prompt, options=None, system=None):
        """Non-streaming generation.

        Returns the full JSON response, which includes the timing fields
        (eval_count, eval_duration, prompt_eval_duration, load_duration, ...).
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options or {},
        }
        if system:
            payload["system"] = system
        r = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def generate_stream(self, model, prompt, options=None, system=None):
        """Streaming generation used to measure time-to-first-token (TTFT).

        Returns a tuple (response_text, ttft_seconds, final_chunk) where
        `final_chunk` is the last streamed message (done=true) and carries the
        same timing fields as the non-streaming response.
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": options or {},
        }
        if system:
            payload["system"] = system

        start = time.perf_counter()
        ttft = None
        text_parts = []
        final = {}

        with requests.post(
            f"{self.host}/api/generate",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")
                # First non-empty token marks the TTFT boundary.
                if token and ttft is None:
                    ttft = time.perf_counter() - start
                if token:
                    text_parts.append(token)
                if chunk.get("done"):
                    final = chunk

        # Fallback in case the model produced no tokens at all.
        if ttft is None:
            ttft = time.perf_counter() - start

        return "".join(text_parts), ttft, final
