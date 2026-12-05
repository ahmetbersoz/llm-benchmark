#!/usr/bin/env python3
"""Validate the quality suites without calling any model.

Checks that
  * every suite loads, ids are unique and contexts exist;
  * every check type is known and has the fields it needs;
  * a correct reply passes and an empty or wrong reply fails, for EVERY
    question (python_exec / sql_exec use the reference solutions in
    tools/reference_solutions.py, so the hidden tests and expected SQL rows
    are proven correct);
  * the grader parses common reply styles ("**ANSWER:** C", "£750,000", ...).

Usage:
    python tools/validate_suites.py [--config config.yaml]
Exit code 0 means everything passed.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config  # noqa: E402
from src.grading import grade  # noqa: E402
from src.quality_bench import build_prompt, load_suites  # noqa: E402
import reference_solutions as refs  # noqa: E402

KNOWN = {
    "exact_match", "contains", "regex", "numeric", "json_valid", "keywords_all",
    "keywords_any", "answer_numeric", "answer_choice", "answer_exact", "answer_set",
    "answer_regex", "json_match", "python_exec", "sql_exec",
}

failures = []


def fail(msg):
    failures.append(msg)
    print("  FAIL", msg)


def good_reply(test):
    """Build a reply that must pass, or None if we cannot build one."""
    c, exp, tid = test.get("check"), test.get("expected"), test.get("id")
    if c == "answer_numeric":
        return f"Some working...\nANSWER: {exp}"
    if c == "answer_choice":
        return f"Reasoning.\n**ANSWER:** {exp}"
    if c == "answer_exact":
        return f"ANSWER: {exp[0] if isinstance(exp, list) else exp}"
    if c == "answer_set":
        return "ANSWER: " + ", ".join(reversed(exp))
    if c == "json_match":
        return "```json\n" + json.dumps(exp) + "\n```"
    if c == "python_exec":
        code = refs.PYTHON.get(tid)
        return f"```python\n{code}\n```" if code else None
    if c == "sql_exec":
        q = refs.SQL.get(tid)
        return f"```sql\n{q}\n```" if q else None
    return None


def bad_replies(test):
    """Replies that must fail."""
    c, exp = test.get("check"), test.get("expected")
    out = [""]
    if c == "answer_numeric":
        out.append(f"ANSWER: {float(exp) + 1000}")
        out.append(f"The answer is {exp}.")  # no ANSWER line -> must fail
    elif c == "answer_choice":
        other = "B" if str(exp).upper() != "B" else "C"
        out.append(f"ANSWER: {other}")
    elif c in ("answer_exact", "answer_set"):
        out.append("ANSWER: something else entirely")
    elif c == "json_match":
        out.append('{"unrelated": 1}')
    elif c == "python_exec":
        name = test.get("entry_point", "f")
        out.append(f"```python\ndef {name}(*a, **k):\n    return None\n```")
    elif c == "sql_exec":
        out.append("```sql\nSELECT 1\n```")
    return out


def validate_suite(name, suite, seen_ids, allow_exec):
    print(f"\nSuite '{name}'")
    count = 0
    for category, tests in suite["categories"].items():
        for test in tests or []:
            count += 1
            tid = test.get("id")
            if not tid:
                fail(f"{name}/{category}: question without id")
                continue
            if tid in seen_ids:
                fail(f"duplicate id {tid}")
            seen_ids.add(tid)
            check = test.get("check")
            if check not in KNOWN:
                fail(f"{tid}: unknown check '{check}'")
                continue
            try:
                build_prompt(suite, test)
            except Exception as exc:
                fail(f"{tid}: prompt cannot be built ({exc})")
            if check == "python_exec" and not test.get("tests"):
                fail(f"{tid}: python_exec without tests")
            if check == "sql_exec" and not (test.get("setup") and "expected_rows" in test):
                fail(f"{tid}: sql_exec needs setup and expected_rows")

            good = good_reply(test)
            if good is not None:
                g = grade(test, good, allow_code_execution=allow_exec)
                if not g.passed:
                    fail(f"{tid}: correct reply was graded as FAIL ({g.note})")
            elif check.startswith(("answer_", "json_match", "python_exec", "sql_exec")):
                fail(f"{tid}: no reference reply available")
            for bad in bad_replies(test):
                g = grade(test, bad, allow_code_execution=allow_exec)
                if g.passed:
                    fail(f"{tid}: wrong reply {bad[:40]!r} was graded as PASS")
    print(f"  {count} questions checked")
    return count


def grader_self_tests():
    print("\nGrader self-tests")
    cases = [
        ({"check": "answer_numeric", "expected": 750000}, "x\n**ANSWER:** £750,000", True),
        ({"check": "answer_numeric", "expected": 53.3, "tolerance": 0.06}, "ANSWER: 53.3%", True),
        ({"check": "answer_numeric", "expected": 5}, "ANSWER: 5\nANSWER: 6", False),
        ({"check": "answer_numeric", "expected": -2}, "ANSWER: −2", True),
        ({"check": "answer_choice", "expected": "C"}, "Final answer: C) Two months", True),
        ({"check": "answer_choice", "expected": "C"}, "ANSWER: Option B", False),
        ({"check": "answer_set", "expected": ["Wind", "Party Wall"]}, "ANSWER: party wall and Wind.", True),
        ({"check": "answer_set", "expected": ["Wind"]}, "ANSWER: Wind, Solar PV", False),
        ({"check": "answer_exact", "expected": ["HAYIR"]}, "Hayır çünkü...\nANSWER: HAYIR", True),
        ({"check": "answer_exact", "expected": ["2025-05-10"]}, "<think>ANSWER: 2025-05-11</think>ANSWER: `2025-05-10`", True),
        ({"check": "json_match", "expected": {"a": [1, 2], "b": "X"}}, 'Here: {"b": "x", "a": [2, 1], "c": 0}', True),
        ({"check": "json_match", "expected": {"a": [1, 2]}}, '{"a": [1, 2, 3]}', False),
    ]
    for test, reply, want in cases:
        got = grade(test, reply).passed
        if got != want:
            fail(f"grader: {test['check']} on {reply!r} -> {got}, expected {want}")
    print(f"  {len(cases)} cases checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    qcfg = cfg.get("quality", {})
    suites = load_suites(qcfg, os.path.dirname(os.path.abspath(args.config)))
    allow_exec = True  # references are our own code

    seen = set()
    total = 0
    for name, suite in suites.items():
        total += validate_suite(name, suite, seen, allow_exec)
    grader_self_tests()

    print(f"\n{total} questions in {len(suites)} suites.")
    if failures:
        print(f"{len(failures)} problem(s) found.")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
