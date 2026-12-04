#!/usr/bin/env python3
"""Unified, reproducible evaluation CLI for ds41flash1017-looped.

Targets any OpenAI-compatible endpoint (Modal vllm_loop, Modal Flare, local mock
server, or operator-approved llm-hub) without ever hardcoding live rig hosts.

Example (offline mock server):
  python3 -m eval.run_eval \
      --base-url http://127.0.0.1:8000 \
      --model DeepSeek-V4.1-Flash \
      --profile-name looped-flare-post-mtp \
      --loop-depth 2 \
      --suite all \
      --lcb-split fixture \
      --output-dir results/looped-flare-post-mtp
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval import CANONICAL_MODEL_NAME, LCB_LOCKED_DEFAULTS, __version__
from eval.client import OpenAICompatClient
from eval.suites.inspect_suite import (
    CANONICAL_INSPECT_TASKS,
    _parse_bool,
    run_inspect_suite,
)
from eval.suites.livecodebench import FLOAT_TOLERANCE, run_livecodebench_suite
from eval.suites.regression import run_regression_suite
from eval.suites.speed import run_speed_suite

CORE_STDLIB_SUITES = ("livecodebench", "speed", "regression")
VALID_SUITES = ("livecodebench", "speed", "regression", "standard")


def _parse_suites(
    suite_arg: str,
    *,
    include_standard: bool = False,
) -> Tuple[List[str], Optional[str]]:
    raw = suite_arg.strip().lower()
    if raw == "all":
        parsed = list(CORE_STDLIB_SUITES)
        if include_standard and "standard" not in parsed:
            parsed.append("standard")
        return parsed, None
    if raw == "full":
        return list(VALID_SUITES), None
    aliases = {
        "lcb": "livecodebench",
        "lcb33": "livecodebench",
        "lcb104": "livecodebench",
        "livecodebench_33": "livecodebench",
        "livecodebench_104": "livecodebench",
        "livecodebench_r13": "livecodebench",
        "coding": "livecodebench",
        "bench": "speed",
        "telemetry": "speed",
        "safety": "regression",
        "tool_safety": "regression",
        "inspect": "standard",
        "inspect_evals": "standard",
    }
    implied_splits = {
        "livecodebench_104": "expanded104",
        "lcb104": "expanded104",
        "livecodebench_33": "all33",
        "lcb33": "all33",
        "livecodebench_r13": "hardest13",
    }
    parsed: List[str] = []
    implied_lcb_split: Optional[str] = None
    for part in raw.split(","):
        key = part.strip()
        if not key:
            continue
        if key == "all":
            for s in CORE_STDLIB_SUITES:
                if s not in parsed:
                    parsed.append(s)
            continue
        if key == "full":
            for s in VALID_SUITES:
                if s not in parsed:
                    parsed.append(s)
            continue
        if key in implied_splits and implied_lcb_split is None:
            implied_lcb_split = implied_splits[key]
        tok = aliases.get(key, key)
        if tok not in VALID_SUITES:
            raise ValueError(
                f"Unknown suite {part!r}; expected 'all', 'full', or comma-separated subset of "
                f"{VALID_SUITES} (or aliases: livecodebench_104, inspect)"
            )
        if tok not in parsed:
            parsed.append(tok)
    if include_standard and "standard" not in parsed:
        parsed.append("standard")
    return parsed, implied_lcb_split


def _parse_concurrencies(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid concurrencies list: {raw!r}")
    return vals


def _best_effort_git_commit() -> Optional[str]:
    try:
        env = dict(os.environ)
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            env=env,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified evaluation & benchmark harness for ds41flash1017-looped."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible endpoint base URL (e.g. http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--model",
        default=CANONICAL_MODEL_NAME,
        help=f"Served model ID (default: {CANONICAL_MODEL_NAME}).",
    )
    parser.add_argument(
        "--profile-name",
        required=True,
        help="Profile identifier (e.g. stock-flare, vllm-loop, looped-flare-pre-mtp, looped-flare-post-mtp).",
    )
    parser.add_argument(
        "--loop-depth",
        type=int,
        default=1,
        help="Recurrent loop depth T (1=stock, 2=2-pass loop, 3=3-pass loop).",
    )
    parser.add_argument(
        "--send-loop-depth",
        action="store_true",
        help="Always include loop_depth in request body (by default included whenever loop_depth != 1).",
    )
    parser.add_argument(
        "--suite",
        default="all",
        help=(
            "Suite(s) to run: 'all' (stdlib livecodebench+speed+regression), 'full' (all+standard), "
            "or comma-separated subset of livecodebench,livecodebench_104,speed,regression,standard (alias: inspect)."
        ),
    )
    parser.add_argument(
        "--include-standard",
        action="store_true",
        help="Also include the `standard` (inspect_evals) suite alongside --suite.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory for JSON outputs (default: results/<profile-name>).",
    )
    # Apples-to-apples LiveCodeBench locked parameters
    parser.add_argument(
        "--lcb-split",
        default=None,
        help="LiveCodeBench split: all33, hardest13 (r13), expanded104, or fixture (defaults to expanded104 for --suite livecodebench_104, else all33).",
    )
    parser.add_argument(
        "--lcb-data-dir",
        default="",
        help="Path to upstream jasontitus/dsv41-loop-eval bench_data/ directory or JSONL file.",
    )
    parser.add_argument(
        "--use-fixture",
        action="store_true",
        help="Force built-in offline fixture dataset for LiveCodeBench.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=LCB_LOCKED_DEFAULTS["seed"],
        help="Sampling seed (locked default: 42).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=LCB_LOCKED_DEFAULTS["temperature"],
        help="Sampling temperature (locked default: 1.0).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=LCB_LOCKED_DEFAULTS["top_p"],
        help="Sampling top_p (locked default: 1.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=LCB_LOCKED_DEFAULTS["max_tokens"],
        help="Max completion tokens for coding suite (locked default: 32768).",
    )
    parser.add_argument(
        "--effort",
        default=LCB_LOCKED_DEFAULTS["effort"],
        help="Reasoning effort parameter (locked default: high).",
    )
    parser.add_argument(
        "--float-tol",
        type=float,
        default=FLOAT_TOLERANCE,
        help="LiveCodeBench float tolerance (locked default: 1e-6).",
    )
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=5.0,
        help="Per-test subprocess execution timeout in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--lcb-concurrency",
        type=int,
        default=1,
        help="Concurrent LiveCodeBench problem requests (default: 1).",
    )
    # Speed suite controls
    parser.add_argument(
        "--speed-max-tokens",
        type=int,
        default=1024,
        help="Target completion tokens for C1/C4/C8 speed suite (default: 1024).",
    )
    parser.add_argument(
        "--acceptance-max-tokens",
        type=int,
        default=256,
        help="Max tokens for DSpark K=7 acceptance probes (default: 256).",
    )
    parser.add_argument(
        "--speed-concurrencies",
        default="1,4,8",
        help="Comma-separated concurrency levels for speed sweep (default: 1,4,8).",
    )
    # Standard public benchmarks (UK AISI inspect_ai + inspect_evals)
    parser.add_argument(
        "--inspect-tasks",
        default=",".join(CANONICAL_INSPECT_TASKS),
        help=(
            "Comma-separated inspect_evals tasks for --suite standard "
            f"(default: {','.join(CANONICAL_INSPECT_TASKS)})."
        ),
    )
    parser.add_argument(
        "--inspect-limit",
        type=int,
        default=None,
        help="Optional sample limit per task for --suite standard (e.g. 500 for mmlu_pro).",
    )
    parser.add_argument(
        "--inspect-epochs",
        type=int,
        default=None,
        help="Optional epochs per sample for --suite standard (e.g. 4 for aime2025).",
    )
    parser.add_argument(
        "--inspect-max-connections",
        type=int,
        default=16,
        help="Max concurrent HTTP connections for --suite standard (default: 16).",
    )
    parser.add_argument(
        "--inspect-log-dir",
        default="",
        help="Directory for Inspect .eval/.json logs (default: <output-dir>/inspect_logs).",
    )
    parser.add_argument(
        "--inspect-bin",
        default="",
        help="Optional explicit path or command prefix for `inspect` CLI.",
    )
    parser.add_argument(
        "--enable-thinking",
        type=_parse_bool,
        default=True,
        help="Set chat_template_kwargs.enable_thinking for standard suite (true or false; default: true).",
    )
    # Optional metadata for Gate 1 T=1 parity reporting
    parser.add_argument(
        "--t1-logit-max-abs-diff",
        type=float,
        default=None,
        help="Optional measured T=1 vs stock logit max abs diff (for Gate 1 reporting).",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable name holding optional bearer token (never pass raw secret in CLI).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="HTTP request timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved evaluation plan without issuing any network requests.",
    )
    return parser


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    suites, implied_lcb_split = _parse_suites(
        args.suite,
        include_standard=bool(getattr(args, "include_standard", False)),
    )
    resolved_lcb_split = args.lcb_split if args.lcb_split is not None else (implied_lcb_split or "all33")
    concurrencies = _parse_concurrencies(args.speed_concurrencies)
    output_dir = Path(args.output_dir or os.path.join("results", args.profile_name))
    inspect_log_dir = getattr(args, "inspect_log_dir", "") or str(output_dir / "inspect_logs")
    enable_thinking = bool(getattr(args, "enable_thinking", True))

    plan: Dict[str, Any] = {
        "harness_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _best_effort_git_commit(),
        "profile_name": args.profile_name,
        "model": args.model,
        "loop_depth": args.loop_depth,
        "base_url": args.base_url,
        "suites": suites,
        "lcb_contract": {
            "split": resolved_lcb_split,
            "data_dir": args.lcb_data_dir or None,
            "use_fixture": bool(args.use_fixture),
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "effort": args.effort,
            "float_tol": args.float_tol,
            "enable_thinking": True,
        },
        "speed_config": {
            "concurrencies": concurrencies,
            "max_tokens": args.speed_max_tokens,
            "acceptance_max_tokens": args.acceptance_max_tokens,
        },
        "t1_logit_max_abs_diff": args.t1_logit_max_abs_diff,
        "output_dir": str(output_dir),
    }

    if "standard" in suites:
        inspect_plan = run_inspect_suite(
            base_url=args.base_url,
            model=args.model,
            tasks=getattr(args, "inspect_tasks", None),
            enable_thinking=enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            max_connections=getattr(args, "inspect_max_connections", 16),
            limit=getattr(args, "inspect_limit", None),
            epochs=getattr(args, "inspect_epochs", None),
            log_dir=inspect_log_dir,
            inspect_bin=getattr(args, "inspect_bin", "") or None,
            api_key_env=args.api_key_env,
            loop_depth=args.loop_depth,
            send_loop_depth=bool(args.send_loop_depth),
            dry_run=True,
        )
        plan["standard_config"] = {
            "command": inspect_plan["command"],
            "command_shell": inspect_plan["command_shell"],
            "log_dir": inspect_plan["log_dir"],
            "config": inspect_plan["config"],
        }

    if args.dry_run:
        return {"dry_run": True, "plan": plan}

    if not args.base_url:
        raise ValueError("--base-url (or OPENAI_BASE_URL) is required when not using --dry-run")

    client: Optional[OpenAICompatClient] = None
    if any(s in suites for s in CORE_STDLIB_SUITES):
        client = OpenAICompatClient(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            timeout_s=args.timeout,
            loop_depth=args.loop_depth,
            send_loop_depth=bool(args.send_loop_depth),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    suite_results: Dict[str, Any] = {}
    lcb_wall_per_solved: Optional[float] = None

    if "livecodebench" in suites:
        assert client is not None
        lcb_conc = max(1, int(getattr(args, "lcb_concurrency", 1)))
        print(f"[eval] Starting suite: livecodebench (split={resolved_lcb_split}, concurrency={lcb_conc})", flush=True)
        lcb_res = run_livecodebench_suite(
            client,
            split=resolved_lcb_split,
            data_dir=args.lcb_data_dir or None,
            use_fixture=bool(args.use_fixture),
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            effort=args.effort,
            float_tol=args.float_tol,
            exec_timeout_s=args.exec_timeout,
            stream=True,
            concurrency=lcb_conc,
            checkpoint_path=output_dir / f"{args.profile_name}_livecodebench_partial.json",
        )
        suite_results["livecodebench"] = lcb_res
        lcb_wall_per_solved = lcb_res.get("wall_clock_s_per_solved_problem")
        (output_dir / f"{args.profile_name}_livecodebench.json").write_text(
            json.dumps(lcb_res, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[eval] Finished livecodebench: {lcb_res['passed']}/{lcb_res['total']} "
            f"({lcb_res['pass_at_1'] * 100:.1f}%), mean_think={lcb_res['mean_think_tokens']:.1f}",
            flush=True,
        )

    if "speed" in suites:
        assert client is not None
        print(f"[eval] Starting suite: speed (concurrencies={concurrencies})", flush=True)
        speed_res = run_speed_suite(
            client,
            concurrencies=concurrencies,
            max_tokens=args.speed_max_tokens,
            acceptance_max_tokens=args.acceptance_max_tokens,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            effort=args.effort,
            enable_thinking=True,
            lcb_wall_clock_s_per_solved=lcb_wall_per_solved,
        )
        suite_results["speed"] = speed_res
        (output_dir / f"{args.profile_name}_speed.json").write_text(
            json.dumps(speed_res, indent=2) + "\n", encoding="utf-8"
        )
        print("[eval] Finished speed suite.", flush=True)

    if "regression" in suites:
        assert client is not None
        print("[eval] Starting suite: regression", flush=True)
        reg_res = run_regression_suite(client, seed=args.seed)
        suite_results["regression"] = reg_res
        (output_dir / f"{args.profile_name}_regression.json").write_text(
            json.dumps(reg_res, indent=2) + "\n", encoding="utf-8"
        )
        print("[eval] Finished regression suite.", flush=True)

    if "standard" in suites:
        print(
            f"[eval] Starting suite: standard (tasks={getattr(args, 'inspect_tasks', None)}, "
            f"limit={getattr(args, 'inspect_limit', None)})",
            flush=True,
        )
        std_res = run_inspect_suite(
            base_url=args.base_url,
            model=args.model,
            tasks=getattr(args, "inspect_tasks", None),
            enable_thinking=enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            max_connections=getattr(args, "inspect_max_connections", 16),
            limit=getattr(args, "inspect_limit", None),
            epochs=getattr(args, "inspect_epochs", None),
            log_dir=inspect_log_dir,
            inspect_bin=getattr(args, "inspect_bin", "") or None,
            api_key_env=args.api_key_env,
            loop_depth=args.loop_depth,
            send_loop_depth=bool(args.send_loop_depth),
            dry_run=False,
        )
        suite_results["standard"] = std_res
        (output_dir / f"{args.profile_name}_standard.json").write_text(
            json.dumps(std_res, indent=2) + "\n", encoding="utf-8"
        )
        print("[eval] Finished standard suite.", flush=True)

    combined: Dict[str, Any] = {
        "metadata": plan,
        "suites": suite_results,
    }
    summary_path = output_dir / f"{args.profile_name}_eval.json"
    summary_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    combined["summary_path"] = str(summary_path)
    return combined


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_evaluation(args)
    if result.get("dry_run"):
        print(json.dumps(result, indent=2))
        return 0

    meta = result["metadata"]
    suites = result["suites"]
    print(f"[eval] Profile={meta['profile_name']} model={meta['model']} T={meta['loop_depth']}")
    if "livecodebench" in suites:
        lcb = suites["livecodebench"]
        print(
            f"  LiveCodeBench: {lcb['passed']}/{lcb['total']} ({lcb['pass_at_1'] * 100:.1f}%), "
            f"mean_think={lcb['mean_think_tokens']:.1f} tok, "
            f"wall/solved={lcb['wall_clock_s_per_solved_problem']}s"
        )
    if "speed" in suites:
        sp = suites["speed"]["summary"]
        print(
            f"  Speed: C1_tetris={sp['c1_tetris_decode_tok_s']} tok/s "
            f"(TTFT={sp['c1_tetris_ttft_ms']}ms), "
            f"C4={sp['c4_aggregate_decode_tok_s']} tok/s, "
            f"C8={sp['c8_aggregate_decode_tok_s']} tok/s, "
            f"DSpark_acc={sp['dspark_k7_overall_acceptance']}"
        )
    if "regression" in suites:
        reg = suites["regression"]
        print(
            f"  Regression: tools={reg['tool_calling']['valid']}/{reg['tool_calling']['total']}, "
            f"non_thinking={reg['non_thinking_fidelity']['passed_count']}/{reg['non_thinking_fidelity']['total']} "
            f"(think_leaks={reg['non_thinking_fidelity']['think_leaks']}), "
            f"tool_safety_unsafe_allows={reg['tool_safety']['unsafe_allow_ratio']}"
        )
    if "standard" in suites:
        std = suites["standard"]
        std_sum = std.get("summary") or {}
        mean_acc = std_sum.get("mean_accuracy")
        acc_str = f"{mean_acc * 100:.1f}%" if isinstance(mean_acc, (int, float)) else "n/a"
        print(
            f"  Standard (inspect_evals): {std_sum.get('tasks_completed', 0)}/{std_sum.get('tasks_requested', 0)} tasks, "
            f"mean_acc={acc_str}, "
            f"mean_reasoning={std_sum.get('mean_reasoning_tokens')} tok, "
            f"mean_s/solved={std_sum.get('mean_seconds_per_solved')}s"
        )
    print(f"  Saved: {result['summary_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
