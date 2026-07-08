#!/usr/bin/env python3
"""Generate an HTML comparison report from two or more benchmark result files.

Usage:
    python compare_report.py results/r740_*.json results/gpu_*.json
    python compare_report.py --output report.html results/a.json results/b.json

The report lays the runs side by side: hardware summary, speed metrics
(generation tok/s, prompt tok/s, load time, TTFT) per model and prompt size,
and quality scores per category. Charts are rendered with matplotlib and
embedded into the single self-contained HTML file as base64 PNGs.
"""

import argparse
import base64
import glob
import html
import io
import json
import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # headless backend; no display required
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_runs(paths):
    """Load result JSON files into (label, data) tuples."""
    runs = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        label = data.get("meta", {}).get("label")
        host = data.get("hardware", {}).get("hostname", "unknown")
        if not label:
            label = host
        # Disambiguate identical labels by appending the file name.
        runs.append({"label": label, "file": os.path.basename(path), "data": data})
    return runs


def _unique_labels(runs):
    """Ensure run labels are unique for use in tables and charts."""
    seen = {}
    for run in runs:
        base = run["label"]
        if base in seen:
            seen[base] += 1
            run["label"] = f"{base} ({run['file']})"
        else:
            seen[base] = 1
    return runs


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _grouped_bar(title, ylabel, categories, series):
    """Build a grouped bar chart.

    categories: x-axis group labels (e.g. model names).
    series: dict {series_label: [values aligned with categories]}.
    Returns a base64 PNG, or None if there is nothing to plot.
    """
    if not categories or not series:
        return None

    n_groups = len(categories)
    n_series = len(series)
    width = 0.8 / max(n_series, 1)
    x = list(range(n_groups))

    fig, ax = plt.subplots(figsize=(max(6, n_groups * 1.6), 4.2))
    for i, (label, values) in enumerate(series.items()):
        offsets = [xi + (i - (n_series - 1) / 2) * width for xi in x]
        ax.bar(offsets, values, width=width, label=label)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    return _fig_to_base64(fig)


def build_speed_chart(runs, prompt_size, metric_key, title, ylabel):
    """One grouped bar chart for a given prompt size and speed metric.

    Groups are models; series are runs.
    """
    models = _all_models(runs)
    series = {}
    for run in runs:
        speed = run["data"].get("speed", {})
        values = []
        for model in models:
            entry = speed.get(model, {}).get(prompt_size, {})
            values.append(entry.get(metric_key, 0.0))
        series[run["label"]] = values
    return _grouped_bar(title, ylabel, models, series)


def build_quality_chart(runs):
    """Grouped bar chart of overall quality percentage. Groups: models."""
    models = _all_models(runs)
    series = {}
    for run in runs:
        quality = run["data"].get("quality", {})
        values = []
        for model in models:
            values.append(quality.get(model, {}).get("overall", {}).get("pct", 0.0))
        series[run["label"]] = values
    return _grouped_bar("Quality - overall pass rate", "% passed", models, series)


# ---------------------------------------------------------------------------
# Helpers over the data
# ---------------------------------------------------------------------------
def _all_models(runs):
    """Union of all model tags across runs, preserving first-seen order."""
    models = []
    for run in runs:
        for source in ("speed", "quality"):
            for model in run["data"].get(source, {}):
                if model not in models:
                    models.append(model)
    return models


def _all_prompt_sizes(runs):
    sizes = []
    for run in runs:
        for model_data in run["data"].get("speed", {}).values():
            for size in model_data:
                if size not in sizes:
                    sizes.append(size)
    return sizes


def _all_categories(runs):
    cats = []
    for run in runs:
        for model_data in run["data"].get("quality", {}).values():
            for cat in model_data.get("categories", {}):
                if cat not in cats:
                    cats.append(cat)
    return cats


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------
def _esc(value):
    return html.escape(str(value))


def _table(headers, rows):
    out = ["<table>", "<thead><tr>"]
    out += [f"<th>{_esc(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _hardware_section(runs):
    headers = ["Field"] + [run["label"] for run in runs]
    fields = [
        ("Hostname", "hostname"),
        ("OS", "os"),
        ("CPU", "cpu"),
        ("Logical cores", "cpu_logical_cores"),
        ("RAM (GB)", "ram_total_gb"),
        ("GPU", "gpu"),
    ]
    rows = []
    for label, key in fields:
        row = [_esc(label)]
        for run in runs:
            val = run["data"].get("hardware", {}).get(key, "-")
            if isinstance(val, list):
                val = "; ".join(val)
            row.append(_esc(val))
        rows.append(row)

    # Timestamp row from meta.
    ts_row = ["Timestamp"] + [
        _esc(run["data"].get("meta", {}).get("timestamp", "-")) for run in runs
    ]
    rows.append(ts_row)
    return _table(headers, rows)


def _speed_section(runs):
    models = _all_models(runs)
    sizes = _all_prompt_sizes(runs)
    if not sizes:
        return "<p>No speed data.</p>"

    parts = []
    metric_cols = [
        ("gen_tokens_per_sec", "Gen tok/s"),
        ("prompt_tokens_per_sec", "Prompt tok/s"),
        ("ttft_s", "TTFT (s)"),
        ("load_duration_s", "Load (s)"),
        ("total_duration_s", "Total (s)"),
    ]

    for size in sizes:
        headers = ["Model", "Run"] + [label for _, label in metric_cols]
        rows = []
        for model in models:
            for run in runs:
                entry = run["data"].get("speed", {}).get(model, {}).get(size)
                if not entry:
                    continue
                row = [_esc(model), _esc(run["label"])]
                for key, _ in metric_cols:
                    mean = entry.get(f"{key}_mean", 0.0)
                    std = entry.get(f"{key}_std", 0.0)
                    row.append(f"{mean:.2f} <span class='std'>&plusmn;{std:.2f}</span>")
                rows.append(row)
        parts.append(f"<h3>Prompt size: {_esc(size)}</h3>")
        parts.append(_table(headers, rows))

        # Charts for this prompt size.
        gen = build_speed_chart(
            runs, size, "gen_tokens_per_sec_mean",
            f"Generation speed - {size} prompt", "tokens/sec",
        )
        prm = build_speed_chart(
            runs, size, "prompt_tokens_per_sec_mean",
            f"Prompt processing speed - {size} prompt", "tokens/sec",
        )
        for img in (gen, prm):
            if img:
                parts.append(f"<img class='chart' src='data:image/png;base64,{img}' />")

    return "".join(parts)


def _quality_section(runs):
    models = _all_models(runs)
    cats = _all_categories(runs)
    if not cats:
        return "<p>No quality data.</p>"

    headers = ["Model", "Run"] + [c for c in cats] + ["Overall"]
    rows = []
    for model in models:
        for run in runs:
            qdata = run["data"].get("quality", {}).get(model)
            if not qdata:
                continue
            row = [_esc(model), _esc(run["label"])]
            for cat in cats:
                c = qdata.get("categories", {}).get(cat)
                row.append(f"{c['passed']}/{c['total']}" if c else "-")
            overall = qdata.get("overall", {})
            row.append(f"<b>{overall.get('pct', 0.0):.0f}%</b>")
            rows.append(row)

    out = [_table(headers, rows)]
    chart = build_quality_chart(runs)
    if chart:
        out.append(f"<img class='chart' src='data:image/png;base64,{chart}' />")
    return "".join(out)


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ollama Benchmark Comparison</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
         margin: 24px; color: #1a1a1a; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #666; margin-top: 0; }}
  h2 {{ border-bottom: 2px solid #ddd; padding-bottom: 4px; margin-top: 36px; }}
  table {{ border-collapse: collapse; margin: 12px 0 20px; font-size: 14px; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
  th {{ background: #f2f2f2; }}
  tr:nth-child(even) td {{ background: #fafafa; }}
  .std {{ color: #999; font-size: 11px; }}
  .chart {{ display: block; max-width: 760px; width: 100%; margin: 8px 0 24px; }}
  .files {{ font-size: 12px; color: #888; }}
</style>
</head>
<body>
<h1>Ollama Benchmark Comparison</h1>
<p class="sub">Generated {generated}</p>
<p class="files">Sources: {files}</p>

<h2>Hardware</h2>
{hardware}

<h2>Speed</h2>
{speed}

<h2>Quality</h2>
{quality}
</body>
</html>
"""


def build_html(runs):
    files = ", ".join(_esc(run["file"]) for run in runs)
    return PAGE_TEMPLATE.format(
        generated=_esc(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        files=files,
        hardware=_hardware_section(runs),
        speed=_speed_section(runs),
        quality=_quality_section(runs),
    )


def _expand_paths(patterns):
    """Expand globs (helps on Windows shells that do not expand them)."""
    paths = []
    for pattern in patterns:
        matched = glob.glob(pattern)
        paths.extend(sorted(matched) if matched else [pattern])
    return paths


def main():
    parser = argparse.ArgumentParser(description="Build an HTML benchmark comparison report")
    parser.add_argument("inputs", nargs="+", help="Result JSON files (globs allowed)")
    parser.add_argument("-o", "--output", default="report.html", help="Output HTML path")
    args = parser.parse_args()

    paths = _expand_paths(args.inputs)
    if not paths:
        parser.error("no input files matched")

    runs = _unique_labels(load_runs(paths))
    html_doc = build_html(runs)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html_doc)

    print(f"Report written to: {args.output} ({len(runs)} run(s) compared)")


if __name__ == "__main__":
    main()
