# Ollama LLM Benchmark

Benchmark and compare local LLMs served by [Ollama](https://ollama.com), across
different machines (e.g. a CPU-only server vs. a GPU workstation). It measures
**speed** (generation and prompt-processing throughput, model load time, total
time, and time-to-first-token) and **quality** (a deterministic, auto-scored
question set), writes hardware-tagged JSON results, and produces a side-by-side
HTML comparison report.

The intended workflow: `git clone` this repo onto each machine, run the same
benchmark, then collect the JSON files and generate one comparison report.

## What it measures

**Speed** — from Ollama's own timing fields (`eval_count`, `eval_duration`,
`prompt_eval_duration`, `load_duration`, `total_duration`) plus a client-side
time-to-first-token measured over a streaming request:

- Generation speed (tokens/sec)
- Prompt processing speed (tokens/sec)
- Model load time
- Total time
- Time to first token (TTFT)

Each model is tested against **short (~50 tokens)**, **medium (~500 tokens)**
and **long (~2000 tokens)** prompts. A warmup run absorbs model load time, then
N measured repeats (default 3) are averaged with standard deviation.

**Quality** — a small config-defined set of question / expected-answer pairs
across categories (math, logic, Turkish comprehension, coding, JSON formatting).
Only mechanically-checkable answers are used (exact match, contains, regex,
numeric tolerance, JSON parse), so scoring is fully automatic. The starter set
is intentionally small — extend it in `config.yaml`.

## Requirements

- Python 3.8+
- [Ollama](https://ollama.com) installed and running on the target machine(s)
- The models you want to test, already pulled (`ollama pull <model>`)

Works on **Windows Server 2016** and **Linux**. GPU detection uses `nvidia-smi`
if present; CPU-only machines simply report no GPU.

## Installation

```bash
git clone <this-repo-url> llm-benchmark
cd llm-benchmark

# (recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Make sure Ollama is running and the models in `config.yaml` are pulled:

```bash
ollama pull gemma4:12b
ollama pull qwen2.5:7b
# ... etc
```

## Configuration

Everything is controlled by `config.yaml`:

- `ollama.host` — Ollama base URL. **Overridden by the `OLLAMA_HOST`
  environment variable** if set.
- `models` — the list of model tags to benchmark.
- `ollama_options` — generation parameters passed to Ollama, e.g. `num_thread`
  (set to the machine's thread count, such as 32 on the Xeon 4215R), `num_ctx`,
  `temperature`, `seed`.
- `speed` — `repeats`, `warmup`, `max_tokens`, and the prompt files.
- `quality.tests` — the question set, grouped by category.

## Usage

### 1. Run the benchmark on each machine

```bash
# Run everything (speed + quality) using config.yaml
python benchmark.py

# Give the run a label so result files are easy to tell apart
python benchmark.py --label r740

# Speed only / quality only
python benchmark.py --speed-only --label r740
python benchmark.py --quality-only

# Override the model list on the command line
python benchmark.py --models qwen2.5:7b llama3.1:8b

# Point at a remote Ollama host without editing the config
# Windows PowerShell:
$env:OLLAMA_HOST = "http://gpu-box:11434"; python benchmark.py --label gpu
# Linux:
OLLAMA_HOST=http://gpu-box:11434 python benchmark.py --label gpu
```

Each run writes a timestamped file into `results/`, e.g.
`results/r740_R740SRV_20260708_141530.json`, tagged with the machine's hardware.

### 2. Copy the JSON files together

Collect the result files from both machines into one `results/` folder (or any
folder) on a single machine.

### 3. Generate the comparison report

```bash
python compare_report.py results/r740_*.json results/gpu_*.json
# custom output name:
python compare_report.py -o compare.html results/a.json results/b.json
```

This produces a single self-contained `report.html` with hardware, speed and
quality tables plus bar charts (matplotlib PNGs embedded inline). Open it in any
browser. You can compare two machines, two models, or any number of runs.

## Project layout

```
llm-benchmark/
├── benchmark.py          # main entry point (speed + quality)
├── compare_report.py     # builds the HTML comparison report
├── config.yaml           # models, host, repeats, options, quality tests
├── requirements.txt
├── prompts/              # short/medium/long prompt files
├── src/
│   ├── config.py         # YAML load + OLLAMA_HOST override
│   ├── hardware.py       # machine + GPU info
│   ├── ollama_client.py  # /api/tags and /api/generate (stream + non-stream)
│   ├── speed_bench.py    # speed measurement + aggregation
│   ├── quality_bench.py  # quality tests + automatic grading
│   └── results.py        # timestamped JSON output
└── results/              # output JSON (git-ignored)
```

## Notes

- The models listed in `config.yaml` are examples. Edit them freely; the
  benchmark warns and skips any model that is not pulled on the server.
- For fair comparison between machines, keep `config.yaml` identical on both,
  adjusting only `ollama_options.num_thread` to each machine if desired.
- Quality results are made as deterministic as possible with `temperature: 0`
  and a fixed `seed`, but small variation between machines is still possible.
- Prompt token counts are approximate; adjust the files in `prompts/` to your
  needs.
