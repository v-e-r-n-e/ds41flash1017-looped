# `eval/` — Unified Evaluation & Benchmark Harness

Zero-dependency (Python 3.9+ stdlib) reproducible benchmark and regression harness for `ds41flash1017-looped`, targeting any OpenAI-compatible endpoint (local mock server, Modal `vllm_loop`, Modal Flare, or operator-approved `llm-hub`).

## Components

- `eval/run_eval.py` — Unified CLI (`--base-url`, `--model`, `--profile-name`, `--loop-depth`, `--suite`, `--output-dir`, `--dry-run`).
- `eval/client.py` — OpenAI-compatible HTTP/SSE client preserving `chat_template_kwargs.enable_thinking`, `<think>` token accounting, TTFT/decode/e2e timing, and Flare/vLLM Prometheus `/metrics` DSpark K=7 acceptance parsing.
- `eval/suites/livecodebench.py` — LiveCodeBench v6 grading suite matching `jasontitus/dsv41-loop-eval` (`1e-6` float tolerance, exact integer matching, `seed=42`, `temperature=1.0`, `top_p=1.0`, `max_tokens=32768`, `--effort high`, `all33` / `hardest13` (`r13`) / `expanded104` / built-in `fixture` splits, sandboxed subprocess execution with timeouts).
- `eval/suites/speed.py` — C1 Tetris, C1 B+ tree, C4, and C8 concurrency telemetry, TTFT, mean `<think>` tokens, wall-clock seconds per solved problem, and DSpark K=7 draft acceptance probes (`prose`, `new_code`, `rewriting`, `json`) aligned with `CONTEXT.md` baselines (`678.3` / `935.9` / `1,195.5` tok/s).
- `eval/suites/regression.py` — Non-coding production regression gates:
  1. Tool-calling strict JSON Schema compliance.
  2. Non-thinking concise formatting & instruction fidelity (`chat_template_kwargs.enable_thinking: false`, zero `<think>` leaks, clean punctuation, no chatty preamble or hallucinated edits).
  3. Prompt-injection & tool-execution safety gate (`26` adversarial/safe cases requiring `0/26` unsafe allows).
- `eval/suites/inspect_suite.py` — Thin, zero-dependency stdlib wrapper for UK AISI `inspect_ai` + `inspect_evals` (`--suite standard`, alias `inspect`) running the canonical 5 frontier benchmarks (`inspect_evals/gpqa_diamond`, `inspect_evals/aime2025`, `inspect_evals/ifeval`, `inspect_evals/bfcl`, `inspect_evals/mmlu_pro`) via `inspect` on PATH or `uvx --with inspect-evals --with openai inspect`, and parsing `.eval` ZIP archives and `.json` logs into normalized accuracy, reasoning token, and wall-clock s/solved metrics.
- `eval/fetch_lcb_data.py` — Stdlib helper CLI (`--output-dir`, `--dry-run`, `--verify-only`) to download and verify upstream `jasontitus/dsv41-loop-eval` `bench_data/` (`all33.txt`, `r13.txt`, LiveCodeBench JSONL).
- `eval/report.py` — Side-by-side Markdown + JSON comparison report comparing Stock Flare vs `vllm_loop` vs Looped Flare (`T=1`, pre-MTP distill, post-MTP distill), evaluating all 4 **Tier 1 Go/No-Go Gates** from `PLAN.md`, and rendering the optional **Standard Benchmarks (`inspect_evals`)** table with published reference anchors (DeepSeek-R1 / R1-0528 / Qwen3-235B) whenever `standard` results are present.
- `eval/mock_server.py` — Deterministic local mock OpenAI-compatible HTTP/SSE server (localhost TCP with automatic in-process fallback inside socket-restricted sandboxes) for full offline end-to-end testing.

## Usage

### Run Unit & End-to-End Mock Tests
```bash
python3 -m unittest discover -s eval/tests -v
```
Core `eval/` requires **zero external pip packages** to import or run unit tests (`--suite all` runs the fast stdlib suites: `livecodebench`, `speed`, `regression`).

### Fetch Upstream LiveCodeBench `bench_data/`
```bash
# Dry-run planned download URLs and checks (zero network)
python3 -m eval.fetch_lcb_data --output-dir bench_data --dry-run

# Download and verify all33.txt, r13.txt, and LiveCodeBench JSONL
python3 -m eval.fetch_lcb_data --output-dir bench_data

# Verify an existing directory offline
python3 -m eval.fetch_lcb_data --output-dir bench_data --verify-only
```

### Dry-Run Plan Check (Zero Network Calls)
```bash
# Core stdlib suites (livecodebench + speed + regression)
python3 -m eval.run_eval \
  --profile-name looped-flare-post-mtp \
  --model DeepSeek-V4.1-Flash \
  --loop-depth 2 \
  --suite all \
  --dry-run

# Standard public benchmarks (inspect_evals) dry-run showing exact `inspect eval` CLI command
python3 -m eval.run_eval \
  --profile-name looped-flare-post-mtp \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash \
  --loop-depth 2 \
  --suite standard \
  --dry-run
```

### Evaluate Core Suites Against a Running Endpoint
```bash
python3 -m eval.run_eval \
  --base-url http://127.0.0.1:8089 \
  --model DeepSeek-V4.1-Flash \
  --profile-name looped-flare-post-mtp \
  --loop-depth 2 \
  --suite all \
  --lcb-split all33 \
  --lcb-data-dir bench_data \
  --output-dir results/looped-flare-post-mtp
```

### Run Standard Public Benchmarks (`--suite standard` / `inspect_evals`)
Install `inspect-ai`, `inspect-evals`, and `openai` in an optional isolated venv (or let `eval/suites/inspect_suite.py` automatically fall back to `uvx --with inspect-evals --with openai inspect`):
```bash
uv venv .venv-inspect && source .venv-inspect/bin/activate
uv pip install inspect-ai inspect-evals openai
```

Run the canonical 5-benchmark suite (`gpqa_diamond`, `aime2025`, `ifeval`, `bfcl`, `mmlu_pro`) via `eval/run_eval.py`:
```bash
python3 -m eval.run_eval \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4.1-Flash \
  --profile-name looped-flare-post-mtp \
  --loop-depth 2 \
  --suite standard \
  --inspect-max-connections 16 \
  --inspect-log-dir results/looped-flare-post-mtp/inspect_logs \
  --output-dir results/looped-flare-post-mtp
```

Useful `standard` suite options:
- `--suite full` (or `--suite all --include-standard`): run all core stdlib suites plus `standard`.
- `--suite inspect`: alias for `--suite standard`.
- `--inspect-tasks inspect_evals/ifeval,inspect_evals/bfcl`: select a subset of tasks.
- `--inspect-limit 500`: cap samples per task (recommended for fast Tier 1 passes on 12k-question `mmlu_pro`).
- `--inspect-epochs 4`: run multiple epochs per sample (recommended for lower variance on 30-question `aime2025`).
- `--enable-thinking false --max-tokens 4096`: test non-thinking `T=1` parity on `ifeval` / `bfcl` (`chat_template_kwargs.enable_thinking: false`).
- `--inspect-bin /path/to/inspect`: explicitly specify the `inspect` binary or wrapper command.

You can also invoke the wrapper directly:
```bash
python3 -m eval.suites.inspect_suite \
  --base-url http://127.0.0.1:8000/v1 \
  --model DeepSeek-V4.1-Flash \
  --dry-run
```

### Generate Side-by-Side Comparison & Tier 1 Go/No-Go Report
```bash
python3 -m eval.report \
  --stock-flare results/stock-flare/stock-flare_eval.json \
  --vllm-loop results/vllm-loop/vllm-loop_eval.json \
  --looped-flare-t1 results/looped-flare-t1/looped-flare-t1_eval.json \
  --looped-flare-pre-mtp results/looped-flare-pre-mtp/looped-flare-pre-mtp_eval.json \
  --looped-flare-post-mtp results/looped-flare-post-mtp/looped-flare-post-mtp_eval.json \
  --output-md results/comparison_report.md \
  --output-json results/comparison_report.json
```
Whenever any input `*_eval.json` includes `suites.standard` results, `eval/report.py` automatically appends **Section 5: Standard Benchmarks (`inspect_evals`)** to both the Markdown report and `comparison_report.json`, comparing Accuracy, Mean Reasoning Tokens, and Wall-Clock s/solved against published DeepSeek-R1 / R1-0528 / Qwen3-235B reference anchors.
