"""Quality benchmark.

Questions live in *suites*: YAML files listed under `quality.suites` in the
config (e.g. `basic` and `ktp_hard`). A run can use every suite or only the
ones chosen with `--suite`, and can be narrowed further with `--categories`
or `--ids`.

Suite file format::

    name: ktp_hard
    description: ...
    max_tokens: 2048          # optional, overrides quality.max_tokens
    system: "..."             # optional system prompt for every question
    answer_instruction: "..." # appended to prompts whose check is answer_*
    contexts:                 # optional shared text blocks
      event_log: |
        ...
    categories:
      process_mining:
        - id: pm_variants
          context: event_log  # prepended to the prompt
          prompt: "..."
          check: answer_numeric
          expected: 5

Grading is in src/grading.py.
"""

import os
import time

import yaml

from src.grading import grade

# ---------------------------------------------------------------- suites


def _load_suite_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "categories" not in data:
        raise ValueError(f"suite file {path} has no 'categories' section")
    return data


def load_suites(quality_cfg, config_dir="."):
    """Return {suite_name: suite_dict} for every suite the config knows about.

    Backwards compatible: an inline `quality.tests` block (old config format)
    becomes a suite called `basic` unless a `basic` suite file is configured.
    """
    suites = {}
    for name, path in (quality_cfg.get("suites") or {}).items():
        full = path if os.path.isabs(path) else os.path.join(config_dir, path)
        suite = _load_suite_file(full)
        suite.setdefault("name", name)
        suite["_path"] = path
        suites[name] = suite
    if quality_cfg.get("tests") and "basic" not in suites:
        suites["basic"] = {"name": "basic", "categories": quality_cfg["tests"], "_path": "config.yaml"}
    return suites


def select_tests(suites, suite_names=None, categories=None, ids=None):
    """Flatten the chosen suites into a list of (suite_name, category, test).

    suite_names/categories/ids: optional lists used as filters.
    """
    chosen = []
    names = suite_names or list(suites)
    unknown = [n for n in names if n not in suites]
    if unknown:
        raise ValueError(f"unknown suite(s): {', '.join(unknown)}. "
                         f"Available: {', '.join(suites)}")
    cat_filter = set(categories) if categories else None
    id_filter = set(ids) if ids else None
    for name in names:
        for category, tests in suites[name]["categories"].items():
            if cat_filter and category not in cat_filter:
                continue
            for test in tests or []:
                if id_filter and test.get("id") not in id_filter:
                    continue
                chosen.append((name, category, test))
    return chosen


def describe_suites(suites):
    """Human-readable listing used by `--list-suites`."""
    lines = []
    for name, suite in suites.items():
        cats = suite["categories"]
        total = sum(len(t or []) for t in cats.values())
        lines.append(f"{name}  ({total} questions, file: {suite.get('_path')})")
        if suite.get("description"):
            lines.append(f"    {suite['description'].strip()}")
        for cat, tests in cats.items():
            lines.append(f"    - {cat}: {len(tests or [])}")
    return "\n".join(lines)


def build_prompt(suite, test):
    """Assemble the final prompt: shared context + question + answer format."""
    parts = []
    ctx_name = test.get("context")
    if ctx_name:
        contexts = suite.get("contexts") or {}
        if ctx_name not in contexts:
            raise ValueError(f"test {test.get('id')} uses unknown context '{ctx_name}'")
        parts.append(contexts[ctx_name].rstrip())
    parts.append(test["prompt"].rstrip())
    prompt = "\n\n".join(parts)
    instruction = test.get("answer_instruction", suite.get("answer_instruction"))
    if instruction and str(test.get("check", "")).startswith("answer_"):
        prompt = prompt + "\n\n" + instruction.strip()
    return prompt


# ------------------------------------------------------------------ runner


def _pct(passed, total):
    return round(100.0 * passed / total, 1) if total else 0.0


def run_quality_benchmark(client, models, selected, suites, base_options,
                          quality_cfg=None, think_for=None, on_model_done=None, log=print):
    """Run the quality benchmark.

    Args:
        client: OllamaClient instance.
        models: list of model tags.
        selected: list of (suite_name, category, test) from select_tests().
        suites: dict from load_suites() (for per-suite settings).
        base_options: Ollama options (num_predict is set per suite).
        quality_cfg: the `quality` config section.
        think_for: callable model -> think value (None = not sent).
        on_model_done: optional callback(model, model_result) for checkpoints.
        log: callable used for progress output.

    Returns:
        dict {model: {"categories", "suites", "overall", "details"}} - the
        `categories`/`overall`/`details` keys keep the original result format.
    """
    quality_cfg = quality_cfg or {}
    think_for = think_for or (lambda _m: None)
    default_max = quality_cfg.get("max_tokens", 512)
    answer_max = quality_cfg.get("answer_max_chars", 1500)
    allow_exec = quality_cfg.get("allow_code_execution", True)
    code_timeout = quality_cfg.get("code_timeout_s", 10)

    results = {}
    for model in models:
        think = think_for(model)
        log(f"  [quality] {model} (think={think}) - {len(selected)} questions")
        cat_stats = {}
        suite_stats = {}
        details = []
        t_model = time.perf_counter()

        for idx, (suite_name, category, test) in enumerate(selected, 1):
            suite = suites[suite_name]
            options = dict(base_options)
            options["num_predict"] = test.get("max_tokens", suite.get("max_tokens", default_max))
            system = test.get("system", suite.get("system"))
            prompt = build_prompt(suite, test)

            t0 = time.perf_counter()
            meta = {}
            try:
                resp = client.generate(model, prompt, options=options, system=system, think=think)
                answer = resp.get("response", "") or ""
                meta = {
                    "done_reason": resp.get("done_reason"),
                    "eval_count": resp.get("eval_count"),
                    "thinking_chars": len(resp.get("thinking", "") or ""),
                }
                g = grade(test, answer, allow_code_execution=allow_exec, code_timeout=code_timeout)
                ok, extracted, note = g.passed, g.extracted, g.note
                if not ok and not answer.strip() and meta.get("done_reason") == "length":
                    note = "empty answer: token limit reached (likely spent on thinking)"
            except Exception as exc:  # network / model errors -> failed test
                answer = f"<error: {exc}>"
                ok, extracted, note = False, None, "request failed"
            elapsed = time.perf_counter() - t0

            for bucket, key in ((cat_stats, category), (suite_stats, suite_name)):
                b = bucket.setdefault(key, {"passed": 0, "total": 0})
                b["total"] += 1
                b["passed"] += 1 if ok else 0

            check = test.get("check")
            small_expected = check not in ("python_exec", "sql_exec")
            details.append(
                {
                    "suite": suite_name,
                    "category": category,
                    "id": test.get("id"),
                    "check": check,
                    "expected": test.get("expected") if small_expected else None,
                    "passed": ok,
                    "extracted": extracted,
                    "note": note,
                    "duration_s": round(elapsed, 2),
                    **meta,
                    # Truncated so result files stay manageable.
                    "answer": answer[:answer_max],
                }
            )
            mark = "PASS" if ok else "FAIL"
            extra = f" - {note}" if (note and not ok) else ""
            log(f"    [{idx}/{len(selected)}] {mark} {suite_name}/{test.get('id')} "
                f"({elapsed:.1f}s){extra}")

        for bucket in (cat_stats, suite_stats):
            for v in bucket.values():
                v["pct"] = _pct(v["passed"], v["total"])
        total_passed = sum(v["passed"] for v in cat_stats.values())
        total_count = sum(v["total"] for v in cat_stats.values())
        results[model] = {
            "think": think,
            "categories": cat_stats,
            "suites": suite_stats,
            "overall": {
                "passed": total_passed,
                "total": total_count,
                "pct": _pct(total_passed, total_count),
            },
            "duration_s": round(time.perf_counter() - t_model, 1),
            "details": details,
        }
        for cat, v in cat_stats.items():
            log(f"    {cat}: {v['passed']}/{v['total']}")
        log(f"    overall: {total_passed}/{total_count} ({_pct(total_passed, total_count)}%)")
        if on_model_done:
            on_model_done(model, results[model])
    return results
