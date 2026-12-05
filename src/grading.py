"""Automatic grading of quality-benchmark answers.

Every check returns a `GradeResult(passed, extracted, note)`:
  * passed    - bool
  * extracted - what the grader read from the answer (shown in the results so
                failures are easy to diagnose)
  * note      - short explanation for failures (e.g. "no ANSWER line")

Check types
-----------
Original (lenient, search the whole answer):
  exact_match, contains, regex, numeric, json_valid, keywords_all, keywords_any

Strict (read only the final "ANSWER: ..." line of the reply):
  answer_numeric  - number on the ANSWER line equals `expected` (`tolerance`
                    absolute, or `rel_tolerance`)
  answer_choice   - first option letter (A-F) on the ANSWER line equals `expected`
  answer_exact    - normalized ANSWER text equals `expected` (str or list of
                    accepted aliases)
  answer_set      - comma/semicolon separated items on the ANSWER line equal the
                    set `expected` (order-free, case-insensitive)
  answer_regex    - `expected` regex matches the ANSWER text

Structured:
  json_match      - the reply parses as JSON and contains `expected` (a dict);
                    nested dicts are subset-matched, lists are order-free
  python_exec     - Python code from the reply is run together with `tests`
                    (assert statements); passes if the process exits with 0
  sql_exec        - SQL from the reply is run on an in-memory SQLite database
                    built from `setup`; the rows must equal `expected_rows`
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import namedtuple

GradeResult = namedtuple("GradeResult", ["passed", "extracted", "note"])


# ----------------------------------------------------------------- utilities
def _norm(text):
    """Lowercase + collapse whitespace for lenient text comparison."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _norm_item(text):
    """Normalize one short answer item: case, quotes, markdown, end punctuation."""
    s = _norm(text)
    s = s.strip("*`_\"'“”‘’ ")
    s = s.rstrip(".;:!")
    return s.strip()


def strip_thinking(text):
    """Remove inline <think>...</think> blocks some models emit in the answer."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)


def _all_numbers(text):
    """Extract all numbers from text (commas as thousands separators removed)."""
    cleaned = text.replace(",", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def parse_number(text):
    """Parse the first number in `text`, tolerating £/$/%, thousands commas and
    the unicode minus sign. Returns float or None."""
    if text is None:
        return None
    s = str(text).replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,234,567 -> 1234567
    s = s.replace(" ", "")
    m = re.search(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", s)
    return float(m.group(0)) if m else None


_ANSWER_RE = re.compile(
    r"^[\W_]*(?:final\s+)?answer[\s*_]*[:：][\s*_]*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_answer(text):
    """Return the text of the LAST 'ANSWER: ...' line, or None."""
    matches = _ANSWER_RE.findall(strip_thinking(text))
    if not matches:
        return None
    ans = matches[-1].strip().strip("*`_ ").strip()
    # "ANSWER: <42>" -> "42"
    if ans.startswith("<") and ans.endswith(">"):
        ans = ans[1:-1].strip()
    return ans


def try_parse_json(text):
    """Best-effort JSON extraction.

    Tries the raw text first, then a ```json fenced block, then the first
    {...} or [...] span. Returns the parsed object or None.
    """
    text = strip_thinking(text)
    candidates = [text.strip()]

    for fence in re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE):
        candidates.append(fence.strip())

    span = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if span:
        candidates.append(span.group(1).strip())

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def _split_items(text):
    """Split an ANSWER line into items on commas, semicolons, pipes or ' and '."""
    parts = re.split(r"[,;|\n]|\band\b", text, flags=re.IGNORECASE)
    return [p for p in (_norm_item(x) for x in parts) if p]


# --------------------------------------------------------------- json_match
def _values_equal(expected, got):
    if isinstance(expected, bool):
        return got is expected or (isinstance(got, str) and _norm(got) == str(expected).lower())
    if isinstance(expected, (int, float)):
        if isinstance(got, bool):
            return False
        num = got if isinstance(got, (int, float)) else parse_number(got)
        return num is not None and abs(float(num) - float(expected)) <= 1e-6
    if expected is None:
        return got is None
    return _norm_item(got) == _norm_item(expected)


def json_contains(expected, got):
    """True if `got` contains everything in `expected` (see module docstring)."""
    if isinstance(expected, dict):
        if not isinstance(got, dict):
            return False
        lower_keys = {str(k).lower(): v for k, v in got.items()}
        for key, exp_val in expected.items():
            if key in got:
                val = got[key]
            elif str(key).lower() in lower_keys:
                val = lower_keys[str(key).lower()]
            else:
                return False
            if not json_contains(exp_val, val):
                return False
        return True
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        remaining = list(got)
        for exp_item in expected:
            for i, cand in enumerate(remaining):
                if json_contains(exp_item, cand):
                    del remaining[i]
                    break
            else:
                return False
        return True
    return _values_equal(expected, got)


# -------------------------------------------------------------- python_exec
def extract_code(text, entry_point=None):
    """Pick the Python code from a reply: the fenced block that defines
    `entry_point` if there is one, else the last fenced block, else the text."""
    text = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        if entry_point:
            for block in blocks:
                if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", block):
                    return block
        return blocks[-1]
    # No fence: drop any trailing ANSWER line and use the rest.
    return re.sub(r"(?im)^\s*answer\s*:.*$", "", text).strip()


def _run_python(code, tests, timeout):
    with tempfile.TemporaryDirectory(prefix="llmbench_") as tmp:
        path = os.path.join(tmp, "solution_test.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
            f.write("\n\n# ---- benchmark tests ----\n")
            f.write(tests)
            f.write("\nprint('ALL_TESTS_PASSED')\n")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"
        if proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout:
            return True, ""
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"exit code {proc.returncode}")[:300]


# ----------------------------------------------------------------- sql_exec
def extract_sql(text):
    """Pick the SQL query from a reply (```sql fence, else the text)."""
    text = strip_thinking(text)
    blocks = re.findall(r"```(?:sql|sqlite)?[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    sql = blocks[-1] if blocks else text
    sql = re.sub(r"(?im)^\s*answer\s*:.*$", "", sql)
    # Keep the last statement that reads data (models sometimes add comments
    # or repeat the schema).
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    selects = [s for s in statements if re.match(r"(?is)^\s*(--[^\n]*\n\s*)*(with|select)\b", s)]
    return (selects[-1] if selects else (statements[-1] if statements else "")).strip()


def _norm_cell(value, digits):
    if isinstance(value, str):
        num = None
        if re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", value):
            num = float(value)
        if num is None:
            return value.strip().lower()
        value = num
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), digits)
    return value


def _norm_rows(rows, digits):
    return [tuple(_norm_cell(v, digits) for v in row) for row in rows]


def _run_sql(setup, query, expected_rows, ordered, digits):
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup)
        try:
            rows = conn.execute(query).fetchall()
        except Exception as exc:
            return False, f"SQL error: {exc}"[:300]
    finally:
        conn.close()
    got = _norm_rows(rows, digits)
    exp = _norm_rows(expected_rows, digits)
    if not ordered:
        got = sorted(got, key=repr)
        exp = sorted(exp, key=repr)
    if got == exp:
        return True, ""
    return False, f"rows {got[:6]} != expected {exp[:6]}"[:300]


# -------------------------------------------------------------------- grade
def grade(test, response, allow_code_execution=True, code_timeout=10):
    """Grade one reply. Returns GradeResult."""
    ctype = test.get("check", "contains")
    expected = test.get("expected")
    resp = strip_thinking(response or "").strip()

    # ---- original lenient checks ------------------------------------------
    if ctype == "exact_match":
        return GradeResult(_norm(resp) == _norm(expected), resp[:80], "")

    if ctype == "contains":
        return GradeResult(_norm(expected) in _norm(resp), None, "")

    if ctype == "regex":
        return GradeResult(re.search(expected, resp, re.IGNORECASE | re.DOTALL) is not None, None, "")

    if ctype == "numeric":
        tol = test.get("tolerance", 1e-6)
        try:
            target = float(expected)
        except (TypeError, ValueError):
            return GradeResult(False, None, "bad expected value")
        return GradeResult(any(abs(n - target) <= tol for n in _all_numbers(resp)), None, "")

    if ctype == "json_valid":
        obj = try_parse_json(resp)
        if obj is None:
            return GradeResult(False, None, "no parsable JSON")
        required = test.get("required_keys", [])
        if required:
            if not isinstance(obj, dict):
                return GradeResult(False, None, "JSON is not an object")
            return GradeResult(all(k in obj for k in required), None, "")
        return GradeResult(True, None, "")

    if ctype == "keywords_all":
        return GradeResult(all(_norm(k) in _norm(resp) for k in (expected or [])), None, "")

    if ctype == "keywords_any":
        return GradeResult(any(_norm(k) in _norm(resp) for k in (expected or [])), None, "")

    # ---- strict ANSWER-line checks ----------------------------------------
    if ctype.startswith("answer_"):
        ans = extract_answer(resp)
        if ans is None:
            return GradeResult(False, None, "no 'ANSWER:' line")

        if ctype == "answer_numeric":
            num = parse_number(ans)
            if num is None:
                return GradeResult(False, ans, "no number on ANSWER line")
            target = float(expected)
            if "rel_tolerance" in test:
                ok = abs(num - target) <= abs(target) * float(test["rel_tolerance"])
            else:
                ok = abs(num - target) <= float(test.get("tolerance", 1e-6))
            return GradeResult(ok, num, "" if ok else f"got {num}, expected {target}")

        if ctype == "answer_choice":
            m = re.search(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", ans)
            letter = m.group(1) if m else None
            ok = letter == str(expected).strip().upper()
            return GradeResult(ok, letter, "" if ok else f"got {letter}")

        if ctype == "answer_exact":
            accepted = expected if isinstance(expected, list) else [expected]
            ok = _norm_item(ans) in {_norm_item(a) for a in accepted}
            return GradeResult(ok, ans, "")

        if ctype == "answer_set":
            got = set(_split_items(ans))
            exp = {_norm_item(x) for x in (expected or [])}
            ok = got == exp
            note = "" if ok else f"missing {sorted(exp - got)}, extra {sorted(got - exp)}"
            return GradeResult(ok, sorted(got), note)

        if ctype == "answer_regex":
            ok = re.search(expected, ans, re.IGNORECASE) is not None
            return GradeResult(ok, ans, "")

        return GradeResult(False, ans, f"unknown check '{ctype}'")

    # ---- structured checks --------------------------------------------------
    if ctype == "json_match":
        obj = try_parse_json(resp)
        if obj is None:
            return GradeResult(False, None, "no parsable JSON")
        ok = json_contains(expected, obj)
        return GradeResult(ok, obj if len(json.dumps(obj, default=str)) < 400 else None,
                           "" if ok else "JSON values differ from expected")

    if ctype == "python_exec":
        if not allow_code_execution:
            return GradeResult(False, None, "code execution disabled (quality.allow_code_execution)")
        code = extract_code(resp, test.get("entry_point"))
        if not code.strip():
            return GradeResult(False, None, "no code found")
        ok, note = _run_python(code, test.get("tests", ""), test.get("timeout", code_timeout))
        return GradeResult(ok, None, note)

    if ctype == "sql_exec":
        query = extract_sql(resp)
        if not query:
            return GradeResult(False, None, "no SQL found")
        ok, note = _run_sql(
            test.get("setup", ""),
            query,
            test.get("expected_rows", []),
            test.get("ordered", False),
            test.get("round", 2),
        )
        return GradeResult(ok, query[:300], note)

    # Unknown check type -> treated as a failure so it is visible in the report.
    return GradeResult(False, None, f"unknown check '{ctype}'")
