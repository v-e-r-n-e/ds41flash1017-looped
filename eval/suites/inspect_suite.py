#!/usr/bin/env python3
"""Zero-dependency stdlib wrapper for UK AISI `inspect_ai` + `inspect_evals`.

Integrates frontier public benchmarks (`gpqa_diamond`, `aime2025`, `ifeval`,
`bfcl`, `mmlu_pro`) against any OpenAI-compatible HTTP endpoint (Modal Flare,
Modal `vllm_loop`, local mock, or operator-approved `llm-hub`) while keeping
core `eval/` strictly Python 3.9+ stdlib-only.

Supports:
  - Building exact `inspect eval` CLI invocations (`-M responses_api=false`,
    `--model openai/<model>`, `--model-base-url <url>/v1`,
    `--extra-body '{"chat_template_kwargs": {"enable_thinking": ...}}'`,
    `--max-tokens 32768`, `--temperature 1.0`, `--top-p 1.0`, `--seed 42`,
    `--log-format json`).
  - Auto-resolving `inspect` on PATH or falling back to
    `uvx --from inspect-ai --with inspect-evals --with git+https://github.com/josejg/instruction_following_eval --with openai inspect`.
  - Parsing both `.eval` ZIP archives (`header.json`, `reductions.json`,
    `samples/*.json`) and plain `.json` Inspect logs into normalized metrics.
  - `--dry-run` mode returning the exact planned CLI command and config without
    invoking `inspect` or issuing network calls.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import zipfile

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval import CANONICAL_MODEL_NAME, LCB_LOCKED_DEFAULTS

CANONICAL_INSPECT_TASKS: Tuple[str, ...] = (
    "inspect_evals/gpqa_diamond",
    "inspect_evals/aime2025",
    "inspect_evals/ifeval",
    "inspect_evals/bfcl",
    "inspect_evals/mmlu_pro",
)

CANONICAL_TASK_SHORT_KEYS: Tuple[str, ...] = (
    "gpqa_diamond",
    "aime2025",
    "ifeval",
    "bfcl",
    "mmlu_pro",
)

# Published frontier reference anchors (from board #28 / public model cards)
PUBLISHED_REFERENCE_ANCHORS: Dict[str, Dict[str, Any]] = {
    "gpqa_diamond": {
        "label": "GPQA Diamond",
        "task": "inspect_evals/gpqa_diamond",
        "domain": "PhD STEM reasoning (198 Qs)",
        "deepseek_r1": 0.715,
        "deepseek_r1_0528": 0.810,
        "qwen3_235b": 0.811,
        "anchor_summary": "R1 71.5% / R1-0528 ~81.0% / Qwen3-235B ~81.1%",
    },
    "aime2025": {
        "label": "AIME 2025",
        "task": "inspect_evals/aime2025",
        "domain": "Competition math (30 Qs)",
        "deepseek_r1": 0.798,
        "deepseek_r1_0528": 0.875,
        "qwen3_235b": 0.923,
        "anchor_summary": "R1(24) 79.8% / R1-0528 87.5% / Qwen3-235B 92.3%",
    },
    "ifeval": {
        "label": "IFEval",
        "task": "inspect_evals/ifeval",
        "domain": "Instruction & format adherence (541 prompts)",
        "deepseek_r1": 0.833,
        "deepseek_r1_0528": 0.855,
        "qwen3_235b": 0.878,
        "anchor_summary": "R1 83.3% / R1-0528 ~83-88% / Qwen3-235B 87.8%",
    },
    "bfcl": {
        "label": "BFCL",
        "task": "inspect_evals/bfcl",
        "domain": "Function calling & multi-turn tools",
        "deepseek_r1": None,
        "deepseek_r1_0528": 0.638,
        "qwen3_235b": 0.719,
        "anchor_summary": "R1-0528(v3) ~63.8% / Qwen3-235B(v3) 71.9%",
    },
    "mmlu_pro": {
        "label": "MMLU-Pro",
        "task": "inspect_evals/mmlu_pro",
        "domain": "10-choice broad reasoning (12k Qs)",
        "deepseek_r1": 0.840,
        "deepseek_r1_0528": 0.845,
        "qwen3_235b": 0.844,
        "anchor_summary": "R1 84.0% / R1-0528 ~84-85% / Qwen3-235B 84.4%",
    },
}

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ACCURACY_METRIC_PRIORITY: Tuple[str, ...] = (
    "accuracy",
    "final_acc",
    "prompt_level_strict_acc",
    "inst_level_strict_acc",
    "prompt_level_loose_acc",
    "pass_at_1",
    "pass@1",
    "mean",
    "score",
)


def normalize_task_name(task: str) -> str:
    """Normalize short canonical task names to `inspect_evals/<task>`."""
    cleaned = task.strip()
    if not cleaned:
        raise ValueError("Empty Inspect task name")
    if "/" not in cleaned and cleaned.lower() in CANONICAL_TASK_SHORT_KEYS:
        return f"inspect_evals/{cleaned.lower()}"
    return cleaned


def task_short_key(task: str) -> str:
    """Extract canonical short key (e.g. `inspect_evals/gpqa_diamond` -> `gpqa_diamond`)."""
    cleaned = task.strip()
    if "/" in cleaned:
        cleaned = cleaned.split("/", 1)[1]
    return cleaned.lower()


def parse_tasks_arg(raw_tasks: Optional[Union[Sequence[str], str]]) -> List[str]:
    """Parse comma-separated string or sequence of task identifiers."""
    if raw_tasks is None:
        return list(CANONICAL_INSPECT_TASKS)
    if isinstance(raw_tasks, str):
        parts = [p.strip() for p in raw_tasks.split(",") if p.strip()]
    else:
        parts = []
        for item in raw_tasks:
            for p in str(item).split(","):
                p = p.strip()
                if p:
                    parts.append(p)
    if not parts:
        return list(CANONICAL_INSPECT_TASKS)
    out: List[str] = []
    for p in parts:
        norm = normalize_task_name(p)
        if norm not in out:
            out.append(norm)
    return out


def normalize_openai_base_url(base_url: str) -> str:
    """Ensure an OpenAI-compatible base URL ends with `/v1` when non-empty."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


_DEFAULT_UVX_INSPECT_ARGS: Tuple[str, ...] = (
    "--from",
    "inspect-ai",
    "--with",
    "inspect-evals",
    "--with",
    "git+https://github.com/josejg/instruction_following_eval",
    "--with",
    "openai",
    "inspect",
)


def resolve_inspect_prefix(
    inspect_bin: Optional[str] = None,
    *,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[List[str], bool]:
    """Resolve the `inspect` CLI command prefix and whether the executable exists.

    Precedence:
      1. Explicit `inspect_bin` override (file path or shell command string).
      2. `inspect` found on PATH.
      3. `uvx --from inspect-ai --with inspect-evals --with git+https://github.com/josejg/instruction_following_eval --with openai inspect`
         when `uvx` is on PATH.
      4. Planned fallback `["uvx", "--from", "inspect-ai", "--with", "inspect-evals",
         "--with", "git+https://github.com/josejg/instruction_following_eval",
         "--with", "openai", "inspect"]` with `available=False` (allows `--dry-run`
         without either installed).
    """
    which = which_fn or shutil.which
    if inspect_bin and inspect_bin.strip():
        raw = inspect_bin.strip()
        if os.path.isfile(raw):
            return [raw], True
        tokens = shlex.split(raw)
        if not tokens:
            raise ValueError(f"Invalid --inspect-bin value: {inspect_bin!r}")
        exe = tokens[0]
        available = bool(os.path.isfile(exe) or which(exe))
        return tokens, available

    inspect_path = which("inspect")
    if inspect_path:
        return [inspect_path], True

    uvx_path = which("uvx")
    if uvx_path:
        return [uvx_path, *_DEFAULT_UVX_INSPECT_ARGS], True

    return ["uvx", *_DEFAULT_UVX_INSPECT_ARGS], False


def build_inspect_eval_command(
    *,
    base_url: str,
    model: str = CANONICAL_MODEL_NAME,
    tasks: Optional[Union[Sequence[str], str]] = None,
    enable_thinking: bool = True,
    max_tokens: int = int(LCB_LOCKED_DEFAULTS["max_tokens"]),
    temperature: float = float(LCB_LOCKED_DEFAULTS["temperature"]),
    top_p: float = float(LCB_LOCKED_DEFAULTS["top_p"]),
    seed: int = int(LCB_LOCKED_DEFAULTS["seed"]),
    max_connections: int = 16,
    limit: Optional[int] = None,
    epochs: Optional[int] = None,
    log_dir: Optional[str] = None,
    inspect_bin: Optional[str] = None,
    loop_depth: int = 1,
    send_loop_depth: bool = False,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Construct the exact `inspect eval` CLI argv list and normalized config dict."""
    resolved_tasks = parse_tasks_arg(tasks)
    prefix, binary_available = resolve_inspect_prefix(inspect_bin, which_fn=which_fn)

    model_spec = model if "/" in model else f"openai/{model}"
    norm_base_url = normalize_openai_base_url(base_url) or "http://127.0.0.1:8000/v1"

    extra_body: Dict[str, Any] = {
        "chat_template_kwargs": {
            "enable_thinking": bool(enable_thinking),
        }
    }
    if send_loop_depth:
        extra_body["loop_depth"] = int(loop_depth)

    cmd: List[str] = list(prefix) + ["eval"]
    cmd.extend(resolved_tasks)
    cmd.extend(
        [
            "--model",
            model_spec,
            "--model-base-url",
            norm_base_url,
            "-M",
            "responses_api=false",
            "--extra-body",
            json.dumps(extra_body, separators=(", ", ": ")),
            "--max-tokens",
            str(int(max_tokens)),
            "--temperature",
            str(float(temperature)),
            "--top-p",
            str(float(top_p)),
            "--seed",
            str(int(seed)),
            "--max-connections",
            str(int(max_connections)),
            "--log-format",
            "json",
        ]
    )
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError(f"limit must be > 0, got {limit}")
        cmd.extend(["--limit", str(int(limit))])
    if epochs is not None:
        if int(epochs) <= 0:
            raise ValueError(f"epochs must be > 0, got {epochs}")
        cmd.extend(["--epochs", str(int(epochs))])
    if log_dir:
        cmd.extend(["--log-dir", str(log_dir)])

    config: Dict[str, Any] = {
        "tasks": resolved_tasks,
        "model": model_spec,
        "base_url": norm_base_url,
        "responses_api": False,
        "extra_body": extra_body,
        "enable_thinking": bool(enable_thinking),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "max_connections": int(max_connections),
        "limit": int(limit) if limit is not None else None,
        "epochs": int(epochs) if epochs is not None else None,
        "log_dir": str(log_dir) if log_dir else None,
        "log_format": "json",
        "binary_prefix": prefix,
        "binary_available": binary_available,
    }
    return cmd, config


def _parse_iso_timestamp(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def _score_value_to_float(val: Any) -> Optional[float]:
    """Convert Inspect score value (`C`/`I`/`P`, bool, float, int, or metric dict) to [0, 1]."""
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        tok = val.strip().upper()
        if tok in ("C", "CORRECT", "PASS", "TRUE", "YES", "1"):
            return 1.0
        if tok in ("I", "INCORRECT", "FAIL", "FALSE", "NO", "0"):
            return 0.0
        if tok in ("P", "PARTIAL"):
            return 0.5
        try:
            return float(tok)
        except ValueError:
            return None
    if isinstance(val, dict):
        for key in _ACCURACY_METRIC_PRIORITY:
            if key in val:
                parsed = _score_value_to_float(val[key])
                if parsed is not None:
                    return parsed
        nums = [
            parsed
            for k, v in val.items()
            if "stderr" not in str(k).lower()
            for parsed in [_score_value_to_float(v)]
            if parsed is not None
        ]
        if nums:
            return float(statistics.mean(nums))
    return None


def _extract_usage_tokens(usage_obj: Any) -> Tuple[Optional[int], Optional[int]]:
    """Extract (reasoning_tokens, total_tokens) from an Inspect model_usage dict."""
    if not isinstance(usage_obj, dict):
        return None, None

    # Handle single usage dict directly or nested {model_name: usage_dict}
    if any(
        k in usage_obj
        for k in ("total_tokens", "input_tokens", "output_tokens", "reasoning_tokens")
    ):
        entries = [usage_obj]
    else:
        entries = [v for v in usage_obj.values() if isinstance(v, dict)]

    if not entries:
        return None, None

    reasoning_sum = 0
    has_reasoning = False
    total_sum = 0
    has_total = False

    for entry in entries:
        rt = entry.get("reasoning_tokens")
        if rt is None and isinstance(entry.get("output_tokens_details"), dict):
            rt = entry["output_tokens_details"].get("reasoning_tokens")
        if isinstance(rt, (int, float)):
            reasoning_sum += int(rt)
            has_reasoning = True

        tt = entry.get("total_tokens")
        if tt is None:
            inp = entry.get("input_tokens")
            out = entry.get("output_tokens")
            if isinstance(inp, (int, float)) or isinstance(out, (int, float)):
                tt = int(inp or 0) + int(out or 0)
        if isinstance(tt, (int, float)):
            total_sum += int(tt)
            has_total = True

    return (reasoning_sum if has_reasoning else None), (total_sum if has_total else None)


def _estimate_sample_reasoning_tokens_from_output(sample: Dict[str, Any]) -> Optional[int]:
    """Fallback reasoning token estimate from sample output reasoning blocks or `<think>`."""
    output = sample.get("output")
    if not isinstance(output, dict):
        return None
    choices = output.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    msg = (choices[0] or {}).get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return None

    chunks: List[str] = []
    if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"].strip():
        chunks.append(msg["reasoning_content"])

    content = msg.get("content")
    if isinstance(content, str):
        for match in _THINK_BLOCK_RE.findall(content):
            if match.strip():
                chunks.append(match)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "reasoning" and isinstance(block.get("reasoning"), str):
                    chunks.append(block["reasoning"])
                elif block.get("type") == "text" and isinstance(block.get("text"), str):
                    for match in _THINK_BLOCK_RE.findall(block["text"]):
                        if match.strip():
                            chunks.append(match)

    if not chunks:
        return None
    text = "\n".join(chunks).strip()
    if not text:
        return None
    # Deterministic ~4 chars/token approximation when explicit token counters are absent
    return max(1, (len(text) + 3) // 4)


def _extract_accuracy_from_results(results: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Extract (accuracy, stderr) from Inspect `header.results.scores`."""
    scores = results.get("scores")
    if not isinstance(scores, list) or not scores:
        return None, None

    for score_entry in scores:
        if not isinstance(score_entry, dict):
            continue
        metrics = score_entry.get("metrics")
        if not isinstance(metrics, dict):
            continue

        stderr_val: Optional[float] = None
        for sk in ("stderr", "std"):
            m_err = metrics.get(sk)
            if isinstance(m_err, dict) and isinstance(m_err.get("value"), (int, float)):
                stderr_val = float(m_err["value"])
                break

        for key in _ACCURACY_METRIC_PRIORITY:
            if key in metrics:
                metric_obj = metrics[key]
                raw_val = metric_obj.get("value") if isinstance(metric_obj, dict) else metric_obj
                parsed = _score_value_to_float(raw_val)
                if parsed is not None:
                    return parsed, stderr_val

        # Fallback: first numeric metric that isn't stderr/std
        for mk, metric_obj in metrics.items():
            if mk.lower() in ("stderr", "std"):
                continue
            raw_val = metric_obj.get("value") if isinstance(metric_obj, dict) else metric_obj
            parsed = _score_value_to_float(raw_val)
            if parsed is not None:
                return parsed, stderr_val

    return None, None


def _extract_sample_scores_from_reductions(reductions: Any) -> List[float]:
    if not isinstance(reductions, list):
        return []
    for entry in reductions:
        if not isinstance(entry, dict):
            continue
        samples = entry.get("samples")
        if not isinstance(samples, list) or not samples:
            continue
        vals: List[float] = []
        for s in samples:
            if isinstance(s, dict):
                v = _score_value_to_float(s.get("value"))
                if v is not None:
                    vals.append(v)
        if vals:
            return vals
    return []


def _extract_sample_scores_from_samples(samples: List[Dict[str, Any]]) -> List[float]:
    vals: List[float] = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        scores = sample.get("scores")
        if isinstance(scores, dict) and scores:
            for scorer_obj in scores.values():
                raw = scorer_obj.get("value") if isinstance(scorer_obj, dict) else scorer_obj
                parsed = _score_value_to_float(raw)
                if parsed is not None:
                    vals.append(parsed)
                    break
        elif "score" in sample:
            raw = sample["score"]
            if isinstance(raw, dict):
                raw = raw.get("value")
            parsed = _score_value_to_float(raw)
            if parsed is not None:
                vals.append(parsed)
    return vals


def parse_inspect_log(log_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse an Inspect `.eval` ZIP archive or plain `.json` log into normalized metrics.

    Returns a dictionary containing:
      - `task`, `task_key`, `status`, `model`, `log_file`
      - `accuracy` (float in [0, 1] or None), `stderr` (float or None)
      - `samples` (int), `solved` (float/int or None)
      - `mean_reasoning_tokens` (float or None)
      - `mean_total_tokens` (float or None)
      - `wall_clock_seconds` (float or None)
      - `seconds_per_solved` (float or None)
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Inspect log file not found: {path}")

    header: Dict[str, Any] = {}
    reductions: Any = None
    samples_list: List[Dict[str, Any]] = []

    if path.suffix.lower() == ".eval" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "header.json" in names:
                header = json.loads(zf.read("header.json").decode("utf-8"))
            elif "_journal/start.json" in names:
                header = json.loads(zf.read("_journal/start.json").decode("utf-8"))
            else:
                raise ValueError(f"Invalid .eval archive (missing header.json): {path}")

            if "reductions.json" in names:
                reductions = json.loads(zf.read("reductions.json").decode("utf-8"))

            sample_members = sorted(
                n for n in names if n.startswith("samples/") and n.endswith(".json")
            )
            for member in sample_members:
                obj = json.loads(zf.read(member).decode("utf-8"))
                if isinstance(obj, dict):
                    samples_list.append(obj)
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError(f"Expected JSON object in Inspect log: {path}")
        header = doc
        reductions = doc.get("reductions")
        raw_samples = doc.get("samples")
        if isinstance(raw_samples, list):
            samples_list = [s for s in raw_samples if isinstance(s, dict)]

    eval_meta = header.get("eval") if isinstance(header.get("eval"), dict) else {}
    results = header.get("results") if isinstance(header.get("results"), dict) else {}
    stats = header.get("stats") if isinstance(header.get("stats"), dict) else {}

    raw_task = str(eval_meta.get("task") or path.stem)
    norm_task = normalize_task_name(raw_task)
    short_key = task_short_key(norm_task)
    status = str(header.get("status") or "unknown")
    model = str(eval_meta.get("model") or "")

    # Accuracy & sample counts
    accuracy, stderr = _extract_accuracy_from_results(results)
    red_scores = _extract_sample_scores_from_reductions(reductions)
    sample_scores = _extract_sample_scores_from_samples(samples_list)

    if accuracy is None:
        if red_scores:
            accuracy = float(statistics.mean(red_scores))
        elif sample_scores:
            accuracy = float(statistics.mean(sample_scores))

    sample_count: Optional[int] = None
    for candidate in (
        results.get("completed_samples"),
        results.get("total_samples"),
        (eval_meta.get("dataset") or {}).get("samples")
        if isinstance(eval_meta.get("dataset"), dict)
        else None,
        len(samples_list) if samples_list else None,
        len(red_scores) if red_scores else None,
    ):
        if isinstance(candidate, int) and candidate > 0:
            sample_count = candidate
            break
    if sample_count is None:
        sample_count = 0

    solved_count: Optional[float] = None
    if red_scores:
        solved_count = float(sum(red_scores))
    elif sample_scores:
        solved_count = float(sum(sample_scores))
    elif accuracy is not None and sample_count > 0:
        solved_count = float(accuracy * sample_count)

    # Token accounting: prefer per-sample usage when available, else aggregate stats.model_usage
    per_sample_reasoning: List[int] = []
    per_sample_total: List[int] = []
    per_sample_times: List[float] = []

    for sample in samples_list:
        s_usage = sample.get("model_usage")
        if not s_usage and isinstance(sample.get("output"), dict):
            s_usage = sample["output"].get("usage")
        rt, tt = _extract_usage_tokens(s_usage)
        if rt is None:
            rt = _estimate_sample_reasoning_tokens_from_output(sample)
        if rt is not None:
            per_sample_reasoning.append(rt)
        if tt is not None:
            per_sample_total.append(tt)

        t_val = sample.get("total_time")
        if t_val is None:
            t_val = sample.get("working_time")
        if isinstance(t_val, (int, float)) and t_val >= 0:
            per_sample_times.append(float(t_val))

    agg_reasoning, agg_total = _extract_usage_tokens(stats.get("model_usage"))

    mean_reasoning_tokens: Optional[float] = None
    if per_sample_reasoning:
        mean_reasoning_tokens = round(float(statistics.mean(per_sample_reasoning)), 2)
    elif agg_reasoning is not None and sample_count > 0:
        mean_reasoning_tokens = round(float(agg_reasoning) / float(sample_count), 2)

    mean_total_tokens: Optional[float] = None
    if per_sample_total:
        mean_total_tokens = round(float(statistics.mean(per_sample_total)), 2)
    elif agg_total is not None and sample_count > 0:
        mean_total_tokens = round(float(agg_total) / float(sample_count), 2)

    # Wall-clock elapsed time
    wall_clock_seconds: Optional[float] = None
    dt_start = _parse_iso_timestamp(stats.get("started_at"))
    dt_end = _parse_iso_timestamp(stats.get("completed_at"))
    if dt_start is not None and dt_end is not None:
        elapsed = (dt_end - dt_start).total_seconds()
        if elapsed >= 0:
            wall_clock_seconds = round(elapsed, 4)
    elif per_sample_times:
        wall_clock_seconds = round(float(sum(per_sample_times)), 4)

    seconds_per_solved: Optional[float] = None
    if wall_clock_seconds is not None and solved_count is not None and solved_count > 0:
        seconds_per_solved = round(wall_clock_seconds / solved_count, 4)

    return {
        "task": norm_task,
        "task_key": short_key,
        "status": status,
        "model": model,
        "accuracy": round(accuracy, 6) if accuracy is not None else None,
        "stderr": round(stderr, 6) if stderr is not None else None,
        "samples": int(sample_count),
        "solved": round(solved_count, 4) if solved_count is not None else None,
        "mean_reasoning_tokens": mean_reasoning_tokens,
        "mean_total_tokens": mean_total_tokens,
        "wall_clock_seconds": wall_clock_seconds,
        "seconds_per_solved": seconds_per_solved,
        "log_file": str(path),
    }


def parse_inspect_log_dir(
    log_dir: Union[str, Path],
    *,
    allowed_files: Optional[Sequence[Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Parse all `.eval` and `.json` Inspect logs in a directory, keyed by `task_key`.

    When multiple logs exist for the same task, prefers the newest file by mtime
    (and `.eval` over `.json` on ties).
    """
    root = Path(log_dir)
    if not root.exists():
        return {}

    if allowed_files is not None:
        candidates = [Path(p) for p in allowed_files if Path(p).is_file()]
    else:
        candidates = [
            p
            for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in (".eval", ".json")
        ]

    # Sort oldest -> newest so newer logs overwrite older ones for the same task_key
    candidates.sort(key=lambda p: (p.stat().st_mtime, 1 if p.suffix.lower() == ".eval" else 0, p.name))

    parsed_by_task: Dict[str, Dict[str, Any]] = {}
    for fp in candidates:
        try:
            rec = parse_inspect_log(fp)
        except (ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile):
            continue
        parsed_by_task[rec["task_key"]] = rec
    return parsed_by_task


def _summarize_task_metrics(
    requested_tasks: Sequence[str],
    tasks_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    accs = [t["accuracy"] for t in tasks_map.values() if t.get("accuracy") is not None]
    r_toks = [
        t["mean_reasoning_tokens"]
        for t in tasks_map.values()
        if t.get("mean_reasoning_tokens") is not None
    ]
    t_toks = [
        t["mean_total_tokens"]
        for t in tasks_map.values()
        if t.get("mean_total_tokens") is not None
    ]
    walls = [
        t["wall_clock_seconds"]
        for t in tasks_map.values()
        if t.get("wall_clock_seconds") is not None
    ]
    sps = [
        t["seconds_per_solved"]
        for t in tasks_map.values()
        if t.get("seconds_per_solved") is not None
    ]
    return {
        "tasks_requested": len(requested_tasks),
        "tasks_completed": len(tasks_map),
        "mean_accuracy": round(float(statistics.mean(accs)), 6) if accs else None,
        "mean_reasoning_tokens": round(float(statistics.mean(r_toks)), 2) if r_toks else None,
        "mean_total_tokens": round(float(statistics.mean(t_toks)), 2) if t_toks else None,
        "total_wall_clock_seconds": round(float(sum(walls)), 4) if walls else None,
        "mean_seconds_per_solved": round(float(statistics.mean(sps)), 4) if sps else None,
    }


def run_inspect_suite(
    *,
    base_url: str,
    model: str = CANONICAL_MODEL_NAME,
    tasks: Optional[Union[Sequence[str], str]] = None,
    enable_thinking: bool = True,
    max_tokens: int = int(LCB_LOCKED_DEFAULTS["max_tokens"]),
    temperature: float = float(LCB_LOCKED_DEFAULTS["temperature"]),
    top_p: float = float(LCB_LOCKED_DEFAULTS["top_p"]),
    seed: int = int(LCB_LOCKED_DEFAULTS["seed"]),
    max_connections: int = 16,
    limit: Optional[int] = None,
    epochs: Optional[int] = None,
    log_dir: Optional[str] = None,
    inspect_bin: Optional[str] = None,
    api_key_env: str = "OPENAI_API_KEY",
    loop_depth: int = 1,
    send_loop_depth: bool = False,
    dry_run: bool = False,
    timeout_s: Optional[float] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
    runner_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Dict[str, Any]:
    """Run (or dry-run) UK AISI `inspect eval` across the requested standard benchmarks."""
    run_cmd = runner_fn or subprocess.run
    resolved_log_dir = str(log_dir or Path("results") / "inspect_logs")
    cmd, config = build_inspect_eval_command(
        base_url=base_url,
        model=model,
        tasks=tasks,
        enable_thinking=enable_thinking,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_connections=max_connections,
        limit=limit,
        epochs=epochs,
        log_dir=resolved_log_dir,
        inspect_bin=inspect_bin,
        loop_depth=loop_depth,
        send_loop_depth=send_loop_depth,
        which_fn=which_fn,
    )

    base_result: Dict[str, Any] = {
        "suite": "standard",
        "harness": "inspect_ai",
        "dry_run": bool(dry_run),
        "model": model,
        "base_url": config["base_url"],
        "enable_thinking": bool(enable_thinking),
        "command": cmd,
        "command_shell": shlex.join(cmd),
        "log_dir": resolved_log_dir,
        "config": config,
        "tasks": {},
        "summary": _summarize_task_metrics(config["tasks"], {}),
        "published_reference_anchors": PUBLISHED_REFERENCE_ANCHORS,
    }

    if dry_run:
        return base_result

    if not base_url or not base_url.strip():
        raise ValueError("--base-url is required to execute inspect_suite when not using --dry-run")

    if not config["binary_available"]:
        raise FileNotFoundError(
            "Neither `inspect` nor `uvx` was found on PATH. Install `inspect-ai`, "
            "`inspect-evals`, and `openai` in a venv (e.g. `uv pip install inspect-ai "
            "inspect-evals openai`) or pass `--inspect-bin`."
        )

    log_path = Path(resolved_log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    before_files = {
        p.resolve(): p.stat().st_mtime
        for p in log_path.iterdir()
        if p.is_file() and p.suffix.lower() in (".eval", ".json")
    }

    env = dict(os.environ)
    env["OPENAI_BASE_URL"] = config["base_url"]
    if not env.get("OPENAI_API_KEY"):
        env["OPENAI_API_KEY"] = env.get(api_key_env) or "EMPTY"

    t0 = time.monotonic()
    proc = run_cmd(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = round(time.monotonic() - t0, 4)

    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-2000:]
        stdout_tail = (proc.stdout or "").strip()[-1000:]
        raise RuntimeError(
            f"`inspect eval` exited with code {proc.returncode}.\n"
            f"Command: {shlex.join(cmd)}\n"
            f"Stderr: {stderr_tail}\n"
            f"Stdout: {stdout_tail}"
        )

    new_or_updated = [
        p
        for p in log_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".eval", ".json")
        and (p.resolve() not in before_files or p.stat().st_mtime > before_files[p.resolve()])
    ]
    tasks_map = parse_inspect_log_dir(
        log_path,
        allowed_files=new_or_updated if new_or_updated else None,
    )

    # Order tasks canonically (requested order first, then any additional logs)
    ordered_tasks: Dict[str, Dict[str, Any]] = {}
    for req_task in config["tasks"]:
        key = task_short_key(req_task)
        if key in tasks_map:
            ordered_tasks[key] = tasks_map[key]
    for key, val in tasks_map.items():
        if key not in ordered_tasks:
            ordered_tasks[key] = val

    base_result["tasks"] = ordered_tasks
    base_result["summary"] = _summarize_task_metrics(config["tasks"], ordered_tasks)
    base_result["subprocess_elapsed_seconds"] = elapsed_s
    return base_result


def _parse_bool(raw: str) -> bool:
    low = str(raw).strip().lower()
    if low in ("true", "1", "yes", "y", "on"):
        return True
    if low in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean true/false, got {raw!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run UK AISI inspect_ai + inspect_evals against an OpenAI-compatible endpoint."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible endpoint base URL (e.g. http://127.0.0.1:8000/v1).",
    )
    parser.add_argument(
        "--model",
        default=CANONICAL_MODEL_NAME,
        help=f"Served model ID (default: {CANONICAL_MODEL_NAME}).",
    )
    parser.add_argument(
        "--inspect-tasks",
        default=",".join(CANONICAL_INSPECT_TASKS),
        help="Comma-separated inspect_evals tasks.",
    )
    parser.add_argument("--inspect-limit", type=int, default=None, help="Max samples per task.")
    parser.add_argument("--inspect-epochs", type=int, default=None, help="Epochs per sample.")
    parser.add_argument(
        "--inspect-max-connections",
        type=int,
        default=16,
        help="Max concurrent HTTP requests (default: 16).",
    )
    parser.add_argument(
        "--inspect-log-dir",
        default="results/inspect_logs",
        help="Directory for Inspect .eval/.json logs.",
    )
    parser.add_argument(
        "--inspect-bin",
        default="",
        help="Optional explicit path or command prefix for `inspect`.",
    )
    parser.add_argument(
        "--enable-thinking",
        type=_parse_bool,
        default=True,
        help="Set chat_template_kwargs.enable_thinking (true or false; default: true).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(LCB_LOCKED_DEFAULTS["max_tokens"]),
        help="Max completion tokens (default: 32768).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(LCB_LOCKED_DEFAULTS["temperature"]),
        help="Sampling temperature (default: 1.0).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=float(LCB_LOCKED_DEFAULTS["top_p"]),
        help="Sampling top_p (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(LCB_LOCKED_DEFAULTS["seed"]),
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact planned `inspect eval` command + config without invoking `inspect`.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_inspect_suite(
        base_url=args.base_url,
        model=args.model,
        tasks=args.inspect_tasks,
        enable_thinking=args.enable_thinking,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        max_connections=args.inspect_max_connections,
        limit=args.inspect_limit,
        epochs=args.inspect_epochs,
        log_dir=args.inspect_log_dir,
        inspect_bin=args.inspect_bin or None,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
