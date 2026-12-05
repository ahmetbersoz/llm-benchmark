"""Thin client around the Ollama HTTP API (/api/tags, /api/generate)."""

import json
import time

import requests


class OllamaClient:
    """Minimal Ollama API client used by the benchmarks.

    `think` controls Ollama's reasoning mode for thinking-capable models:
      None            -> the field is not sent (model default)
      True / False    -> thinking on / off
      "low"|"medium"|"high" -> reasoning effort (e.g. gpt-oss)
    Models that reject the field (non-thinking models answer HTTP 400) are
    remembered and retried without it, so one setting works for a mixed list.
    """

    def __init__(self, host, timeout=900):
        self.host = host.rstrip("/")
        self.timeout = timeout
        # Models that answered "does not support thinking" - never send think again.
        self.think_unsupported = set()

    def list_models(self):
        """Return the list of locally available model tags."""
        r = requests.get(f"{self.host}/api/tags", timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return [m["name"] for m in data.get("models", [])]

    # ------------------------------------------------------------------ helpers
    def _payload(self, model, prompt, stream, options, system, think):
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "options": options or {},
        }
        if system:
            payload["system"] = system
        if think is not None and model not in self.think_unsupported:
            payload["think"] = think
        return payload

    def _post(self, payload, stream):
        """POST /api/generate, retrying once without `think` if the model rejects it."""
        url = f"{self.host}/api/generate"
        r = requests.post(url, json=payload, stream=stream, timeout=self.timeout)
        if r.status_code == 400 and "think" in payload and "think" in r.text.lower():
            r.close()
            self.think_unsupported.add(payload["model"])
            payload = dict(payload)
            payload.pop("think", None)
            r = requests.post(url, json=payload, stream=stream, timeout=self.timeout)
        r.raise_for_status()
        return r

    # --------------------------------------------------------------- generation
    def generate(self, model, prompt, options=None, system=None, think=None):
        """Non-streaming generation.

        Returns the full JSON response, which includes the timing fields
        (eval_count, eval_duration, prompt_eval_duration, load_duration, ...),
        `done_reason` ("stop" or "length") and, for thinking models, `thinking`.
        """
        payload = self._payload(model, prompt, False, options, system, think)
        r = self._post(payload, stream=False)
        return r.json()

    def generate_stream(self, model, prompt, options=None, system=None, think=None):
        """Streaming generation used to measure time-to-first-token (TTFT).

        Returns a tuple (response_text, ttft_seconds, final_chunk, extra):
          * ttft_seconds - time until the first *visible* answer token.
          * final_chunk  - the last streamed message (done=true) with Ollama's
                           timing fields.
          * extra        - {"first_token_s": time until the first token of any
                           kind (thinking or answer), "thinking_chars": length of
                           the streamed thinking text}.
        """
        payload = self._payload(model, prompt, True, options, system, think)

        start = time.perf_counter()
        ttft = None
        first_any = None
        text_parts = []
        thinking_chars = 0
        final = {}

        with self._post(payload, stream=True) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")
                thought = chunk.get("thinking", "")
                now = time.perf_counter() - start
                if (token or thought) and first_any is None:
                    first_any = now
                # First non-empty answer token marks the TTFT boundary.
                if token and ttft is None:
                    ttft = now
                if token:
                    text_parts.append(token)
                if thought:
                    thinking_chars += len(thought)
                if chunk.get("done"):
                    final = chunk

        # Fallback in case the model produced no visible tokens at all.
        end = time.perf_counter() - start
        if ttft is None:
            ttft = end
        if first_any is None:
            first_any = end

        extra = {"first_token_s": first_any, "thinking_chars": thinking_chars}
        return "".join(text_parts), ttft, final, extra
