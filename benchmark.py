#!/usr/bin/env python3
"""Ollama local LLM benchmark - main entry point.

Runs the speed and/or quality benchmarks defined in config.yaml against a local
(or remote) Ollama server and writes a timestamped, hardware-tagged JSON file
into results/.

Examples:
    python benchmark.py
    python benchmark.py --speed-only --label r740
    python benchmark.py --models qwen2.5:7b llama3.1:8b
    python benchmark.py --list-suites
    python benchmark.py --quality-only --suite ktp_hard --think false
    python benchmark.py --quality-only --suite ktp_hard --categories sql code_exec
    OLLAMA_HOST=http://gpu-box:11434 python benchmark.py --label gpu
"""

import argparse
import json
import os
import sys
from datetime import datetime

from src.config import load_config
from src.hardware import get_hardware_info
from src.ollama_client import OllamaClient
from src.quality_bench import describe_suites, load_suites, run_quality_benchmark, select_tests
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


def parse_think(value):
    """Turn a CLI/config think value into what Ollama expects.

    true/false -> bool, low/medium/high -> str, default/none/null -> None.
    """
    if value is None or isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ("true", "on", "yes", "1"):
        return True
    if v in ("false", "off", "no", "0"):
        return False
    if v in ("low", "medium", "high"):
        return v
    if v in ("default", "none", "null", ""):
        return None
    raise ValueError(f"invalid think value '{value}' "
                     "(use true, false, low, medium, high or default)")


def make_think_resolver(cfg, cli_value):
    """Return model -> think. CLI value wins over config; per-model overrides
    in `think_overrides` win over the global `think` setting."""
    overrides = {k: parse_think(v) for k, v in (cfg.get("think_overrides") or {}).items()}
    if cli_value is not None:
        global_think = parse_think(cli_value)
        overrides = {}  # an explicit CLI choice applies to every model
    else:
        global_think = parse_think(cfg.get("think"))

    def think_for(model):
        return overrides.get(model, global_think)

    return think_for


def main():
    parser = argparse.ArgumentParser(description="Ollama local LLM benchmark")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config")
    parser.add_argument("--speed-only", action="store_true", help="Run only the speed benchmark")
    parser.add_argument("--quality-only", action="store_true", help="Run only the quality benchmark")
    parser.add_argument("--models", nargs="*", help="Override the model list from the config")
    parser.add_argument("--label", default=None, help="Optional label prefix for the result file")
    parser.add_argument("--suite", "--suites", dest="suites", nargs="+", default=None,
                        help="Quality suites to run (default: quality.default_suites). "
                             "Example: --suite ktp_hard")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Only run these quality categories")
    parser.add_argument("--ids", nargs="+", default=None,
                        help="Only run these question ids")
    parser.add_argument("--think", default=None,
                        help="Thinking mode: true, false, low, medium, high or default "
                             "(overrides `think` in the config)")
    parser.add_argument("--list-suites", action="store_true",
                        help="List the quality suites and their categories, then exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    config_dir = os.path.dirname(os.path.abspath(args.config))
    quality_cfg = cfg.get("quality", {})

    # ---- Quality test selection (validated before touching the server) -------
    suites = load_suites(quality_cfg, config_dir)
    if args.list_suites:
        print(describe_suites(suites))
        return

    run_speed = not args.quality_only
    run_quality = not args.speed_only

    selected = []
    if run_quality:
        suite_names = args.suites or quality_cfg.get("default_suites") or list(suites)
        try:
            selected = select_tests(suites, suite_names, args.categories, args.ids)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)
        if not selected:
            print("ERROR: the suite/category/id filters selected no questions.")
            sys.exit(1)
    else:
        suite_names = []

    try:
        think_for = make_think_resolver(cfg, args.think)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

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
    print("Thinking: " + ", ".join(f"{m}={think_for(m)}" for m in models))
    if run_quality:
        print(f"Quality suites: {', '.join(suite_names)} - {len(selected)} questions "
              f"x {len(models)} models")

    hardware = get_hardware_info()
    print(f"Machine: {hardware['hostname']} | {hardware['os']} | "
          f"{hardware['cpu_logical_cores']} threads | {hardware['ram_total_gb']} GB RAM | "
          f"GPU: {hardware['gpu']}")

    ollama_options = cfg.get("ollama_options", {})
    speed_cfg = cfg.get("speed", {})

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
            "think": {m: think_for(m) for m in models},
            "speed": speed_cfg if run_speed else None,
            "quality": {
                "suites": suite_names,
                "categories": args.categories,
                "ids": args.ids,
                "questions": len(selected),
            } if run_quality else None,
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
            think_for=think_for,
        )

    # ---- Quality benchmark ---------------------------------------------------
    if run_quality:
        print("\n=== Quality benchmark ===")
        os.makedirs("results", exist_ok=True)
        checkpoint = os.path.join("results", f"_partial_{args.label or 'run'}.json")

        def save_checkpoint(model, model_result):
            # Long CPU runs take hours: keep finished models safe on disk.
            result["quality"][model] = model_result
            with open(checkpoint, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False, default=str)
            print(f"    checkpoint written: {checkpoint}")

        result["quality"] = run_quality_benchmark(
            client,
            models,
            selected,
            suites,
            dict(ollama_options),
            quality_cfg=quality_cfg,
            think_for=think_for,
            on_model_done=save_checkpoint,
        )
        if os.path.exists(checkpoint):
            os.remove(checkpoint)

    path = save_results(result, label=args.label)
    print(f"\nDone. Results written to: {path}")
    print("Generate a comparison report with:")
    print(f"    python compare_report.py {path} <other_result.json>")


if __name__ == "__main__":
    main()
