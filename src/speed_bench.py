"""Speed benchmark.

For every (model, prompt size) pair the benchmark runs one optional warmup
generation followed by N measured repeats, and reports mean + standard
deviation of the throughput / latency metrics.

All measurements come from a single streaming generation per repeat:
  * TTFT is measured on the client from the first streamed token.
  * The remaining metrics come from the final (done=true) chunk, which carries
    Ollama's own timing fields (eval_count, eval_duration, prompt_eval_*,
    load_duration, total_duration). Durations are in nanoseconds.
"""

import statistics


def _safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _metrics_from_final(final, ttft, extra=None):
    """Turn one Ollama response into a flat metrics dict (seconds / tok-per-sec)."""
    extra = extra or {}
    eval_count = final.get("eval_count", 0) or 0
    eval_duration = final.get("eval_duration", 0) or 0                  # ns
    prompt_eval_count = final.get("prompt_eval_count", 0) or 0
    prompt_eval_duration = final.get("prompt_eval_duration", 0) or 0    # ns
    load_duration = final.get("load_duration", 0) or 0                  # ns
    total_duration = final.get("total_duration", 0) or 0               # ns

    return {
        "gen_tokens_per_sec": _safe_div(eval_count, eval_duration / 1e9),
        "prompt_tokens_per_sec": _safe_div(prompt_eval_count, prompt_eval_duration / 1e9),
        "eval_count": eval_count,
        "prompt_eval_count": prompt_eval_count,
        "load_duration_s": load_duration / 1e9,
        "prompt_eval_duration_s": prompt_eval_duration / 1e9,
        "eval_duration_s": eval_duration / 1e9,
        "total_duration_s": total_duration / 1e9,
        "ttft_s": ttft,
        # Time to the first token of any kind (thinking included).
        "first_token_s": extra.get("first_token_s", ttft),
        "thinking_chars": extra.get("thinking_chars", 0),
        "done_reason": final.get("done_reason"),
    }


# Metrics that are averaged (mean + std) across repeats.
_AGG_KEYS = [
    "gen_tokens_per_sec",
    "prompt_tokens_per_sec",
    "load_duration_s",
    "prompt_eval_duration_s",
    "eval_duration_s",
    "total_duration_s",
    "ttft_s",
    "first_token_s",
    "thinking_chars",
]


def _aggregate(runs):
    """Compute mean/std for each metric across the measured repeats."""
    agg = {"repeats": len(runs), "runs": runs}
    for key in _AGG_KEYS:
        vals = [r[key] for r in runs]
        agg[f"{key}_mean"] = statistics.mean(vals) if vals else 0.0
        agg[f"{key}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    agg["eval_count_mean"] = statistics.mean([r["eval_count"] for r in runs]) if runs else 0
    agg["prompt_eval_count_mean"] = (
        statistics.mean([r["prompt_eval_count"] for r in runs]) if runs else 0
    )
    return agg


def run_speed_benchmark(client, models, prompts, options, repeats=3, warmup=True,
                        think_for=None, log=print):
    """Run the speed benchmark.

    Args:
        client: OllamaClient instance.
        models: list of model tags.
        prompts: dict of {size_name: prompt_text}.
        options: dict of Ollama generation options (already including num_predict).
        repeats: number of measured repeats per (model, prompt).
        warmup: run one discarded generation first to absorb model load time.
        think_for: callable model -> think value (None = not sent).
        log: callable used for progress output.

    Returns:
        dict {model: {size_name: aggregated_metrics}}.
    """
    think_for = think_for or (lambda _m: None)
    results = {}
    for model in models:
        results[model] = {}
        think = think_for(model)
        for size_name, prompt_text in prompts.items():
            log(f"  [speed] {model} / {size_name} prompt (think={think})")
            if warmup:
                log("    warmup ...")
                client.generate_stream(model, prompt_text, options=options, think=think)

            runs = []
            for i in range(repeats):
                _text, ttft, final, extra = client.generate_stream(
                    model, prompt_text, options=options, think=think
                )
                m = _metrics_from_final(final, ttft, extra)
                runs.append(m)
                log(
                    f"    run {i + 1}/{repeats}: "
                    f"gen={m['gen_tokens_per_sec']:.1f} tok/s, "
                    f"prompt={m['prompt_tokens_per_sec']:.1f} tok/s, "
                    f"ttft={m['ttft_s']:.3f}s, load={m['load_duration_s']:.3f}s"
                )
            results[model][size_name] = _aggregate(runs)
    return results
