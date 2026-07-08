#!/usr/bin/env python3
"""Ollama local LLM benchmark - main entry point.

Runs the speed and/or quality benchmarks defined in config.yaml against a local
(or remote) Ollama server and writes a timestamped, hardware-tagged JSON file
into results/.

Examples:
    python benchmark.py
    python benchmark.py --speed-only --label r740
    python benchmark.py --models qwen2.5:7b llama3.1:8b
    OLLAMA_HOST=http://gpu-box:11434 python benchmark.py --label gpu
"""

import argparse
import sys
from datetime import datetime

from src.config import load_config
from src.hardware import get_hardware_info
from src.ollama_client import OllamaClient
from src.quality_bench import run_quality_benchmark
from src.results import save_results
from src.speed_bench import run_speed_benchmark


def _load_prompts(prompt_paths):
    """Load prompt text from the files listed in config's speed.prompts."""
    prompts = {}
    for size_name, path in prompt_paths.items():
        with open(path, "r", encoding="utf-8") as f:
            prompts[size_name] = f.read()
    return prompts


def _filter_available(requested, available, log):
    """Keep only requested models that are actually pulled; warn about the rest.

    Matches exact tags and also tolerates a missing ":latest" suffix.
    """
    available_set = set(available)
    kept = []
    for model in requested:
        if model in available_set or f"{model}:latest" in available_set:
            kept.append(model)
        else:
            log(f"WARNING: model '{model}' not found on the server - skipping. "
                f"Pull it with: ollama pull {model}")
    return kept


def main():
    parser = argparse.ArgumentParser(description="Ollama local LLM benchmark")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config")
    parser.add_argument("--speed-only", action="store_true", help="Run only the speed benchmark")
    parser.add_argument("--quality-only", action="store_true", help="Run only the quality benchmark")
    parser.add_argument("--models", nargs="*", help="Override the model list from the config")
    parser.add_argument("--label", default=None, help="Optional label prefix for the result file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    host = cfg["ollama"]["host"]
    timeout = cfg["ollama"].get("request_timeout", 900)
    client = OllamaClient(host, timeout=timeout)

    print(f"Ollama host: {host}")

    # Verify the server is reachable and discover available models.
    try:
        available = client.list_models()
    except Exception as exc:
        print(f"ERROR: cannot reach Ollama at {host}: {exc}")
        sys.exit(1)

    requested = args.models if args.models else cfg.get("models", [])
    models = _filter_available(requested, available, print)
    if not models:
        print("ERROR: none of the requested models are available. Nothing to do.")
        sys.exit(1)

    print(f"Models to benchmark: {', '.join(models)}")

    hardware = get_hardware_info()
    print(f"Machine: {hardware['hostname']} | {hardware['os']} | "
          f"{hardware['cpu_logical_cores']} threads | {hardware['ram_total_gb']} GB RAM | "
          f"GPU: {hardware['gpu']}")

    ollama_options = cfg.get("ollama_options", {})
    speed_cfg = cfg.get("speed", {})
    quality_cfg = cfg.get("quality", {})

    run_speed = not args.quality_only
    run_quality = not args.speed_only

    result = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "label": args.label,
            "ollama_host": host,
            "config_file": args.config,
        },
        "hardware": hardware,
        "config": {
            "models": models,
            "ollama_options": ollama_options,
            "speed": speed_cfg,
        },
        "speed": {},
        "quality": {},
    }

    # ---- Speed benchmark -----------------------------------------------------
    if run_speed:
        print("\n=== Speed benchmark ===")
        prompts = _load_prompts(speed_cfg.get("prompts", {}))
        speed_options = dict(ollama_options)
        speed_options["num_predict"] = speed_cfg.get("max_tokens", 256)
        result["speed"] = run_speed_benchmark(
            client,
            models,
            prompts,
            speed_options,
            repeats=speed_cfg.get("repeats", 3),
            warmup=speed_cfg.get("warmup", True),
        )

    # ---- Quality benchmark ---------------------------------------------------
    if run_quality:
        print("\n=== Quality benchmark ===")
        quality_options = dict(ollama_options)
        quality_options["num_predict"] = quality_cfg.get("max_tokens", 512)
        result["quality"] = run_quality_benchmark(
            client,
            models,
            quality_cfg.get("tests", {}),
            quality_options,
        )

    path = save_results(result, label=args.label)
    print(f"\nDone. Results written to: {path}")
    print("Generate a comparison report with:")
    print(f"    python compare_report.py {path} <other_result.json>")


if __name__ == "__main__":
    main()
