"""Quality benchmark.

Runs a set of deterministic question / expected-answer tests defined in the
config and scores each answer automatically. Only checks that can be verified
programmatically are used (exact match, contains, regex, numeric, JSON parse).
"""

import json
import re


def _norm(text):
    """Lowercase + collapse whitespace for lenient text comparison."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _all_numbers(text):
    """Extract all numbers from text (commas as thousands separators removed)."""
    cleaned = text.replace(",", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def _try_parse_json(text):
    """Best-effort JSON extraction.

    Tries the raw text first, then a ```json fenced block, then the first
    {...} or [...] span. Returns the parsed object or None.
    """
    candidates = [text.strip()]

    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1).strip())

    span = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if span:
        candidates.append(span.group(1).strip())

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def grade(test, response):
    """Return True if `response` passes the check described by `test`."""
    ctype = test.get("check", "contains")
    expected = test.get("expected")
    resp = response.strip()

    if ctype == "exact_match":
        return _norm(resp) == _norm(expected)

    if ctype == "contains":
        return _norm(expected) in _norm(resp)

    if ctype == "regex":
        return re.search(expected, resp, re.IGNORECASE | re.DOTALL) is not None

    if ctype == "numeric":
        tol = test.get("tolerance", 1e-6)
        try:
            target = float(expected)
        except (TypeError, ValueError):
            return False
        return any(abs(n - target) <= tol for n in _all_numbers(resp))

    if ctype == "json_valid":
        obj = _try_parse_json(resp)
        if obj is None:
            return False
        required = test.get("required_keys", [])
        if required:
            if not isinstance(obj, dict):
                return False
            return all(k in obj for k in required)
        return True

    if ctype == "keywords_all":
        return all(_norm(k) in _norm(resp) for k in (expected or []))

    if ctype == "keywords_any":
        return any(_norm(k) in _norm(resp) for k in (expected or []))

    # Unknown check type -> treated as a failure so it is visible in the report.
    return False


def run_quality_benchmark(client, models, tests_by_category, options, log=print):
    """Run the quality benchmark.

    Args:
        client: OllamaClient instance.
        models: list of model tags.
        tests_by_category: dict {category: [test, ...]} from the config.
        options: Ollama generation options for quality answers.
        log: callable used for progress output.

    Returns:
        dict {model: {"categories": {...}, "overall": {...}, "details": [...]}}.
    """
    results = {}
    for model in models:
        log(f"  [quality] {model}")
        categories = {}
        details = []
        total_passed = 0
        total_count = 0

        for category, tests in tests_by_category.items():
            passed = 0
            for test in tests:
                try:
                    resp = client.generate(model, test["prompt"], options=options)
                    answer = resp.get("response", "")
                    ok = grade(test, answer)
                except Exception as exc:  # network / model errors -> failed test
                    answer = f"<error: {exc}>"
                    ok = False

                passed += 1 if ok else 0
                details.append(
                    {
                        "category": category,
                        "id": test.get("id"),
                        "check": test.get("check"),
                        "expected": test.get("expected"),
                        "passed": ok,
                        # Truncated so result files stay small.
                        "answer": answer[:500],
                    }
                )
            count = len(tests)
            categories[category] = {
                "passed": passed,
                "total": count,
                "pct": round(100.0 * passed / count, 1) if count else 0.0,
            }
            total_passed += passed
            total_count += count
            log(f"    {category}: {passed}/{count}")

        results[model] = {
            "categories": categories,
            "overall": {
                "passed": total_passed,
                "total": total_count,
                "pct": round(100.0 * total_passed / total_count, 1) if total_count else 0.0,
            },
            "details": details,
        }
    return results
