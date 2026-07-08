"""Persist benchmark results as timestamped JSON in the results/ folder."""

import json
import os
import re
from datetime import datetime


def save_results(result, results_dir="results", label=None):
    """Write `result` to results/<[label_]host_timestamp>.json and return the path."""
    os.makedirs(results_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    host = result.get("hardware", {}).get("hostname", "unknown")
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", str(host))

    prefix = f"{label}_" if label else ""
    filename = f"{prefix}{host}_{ts}.json"
    path = os.path.join(results_dir, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return path
