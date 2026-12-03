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
- `eval/report.py` — Side-by-side Markdown + JSON comparison report comparing Stock Flare vs `vllm_loop` vs Looped Flare (`T=1`, pre-MTP distill, post-MTP distill) and evaluating all 4 **Tier 1 Go/No-Go Gates** from `PLAN.md`.
- `eval/mock_server.py` — Deterministic local mock OpenAI-compatible HTTP/SSE server (localhost TCP with automatic in-process fallback inside socket-restricted sandboxes) for full offline end-to-end testing.

## Usage

### Run Unit & End-to-End Mock Tests
```bash
python3 -m unittest discover -s eval/tests -v
```

### Dry-Run Plan Check (Zero Network Calls)
```bash
python3 -m eval.run_eval \
  --profile-name looped-flare-post-mtp \
  --model DeepSeek-V4.1-Flash \
  --loop-depth 2 \
  --suite all \
  --dry-run
```

### Evaluate Against a Running Endpoint (e.g., Local Mock or Modal)
```bash
python3 -m eval.run_eval \
  --base-url http://127.0.0.1:8089 \
  --model DeepSeek-V4.1-Flash \
  --profile-name looped-flare-post-mtp \
  --loop-depth 2 \
  --suite all \
  --lcb-split all33 \
  --lcb-data-dir /path/to/dsv41-loop-eval/bench_data \
  --output-dir results/looped-flare-post-mtp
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
