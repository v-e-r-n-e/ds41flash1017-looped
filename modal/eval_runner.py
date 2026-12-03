"""Isolated 4-GPU Modal A/B eval runner for Stock, ``vllm_loop``, and Looped Flare.

Spins up an isolated 4-GPU Modal OpenAI-compatible serving endpoint on demand,
persists all eval JSONs, server logs, and UK AISI ``inspect_ai`` ``.eval``
archives onto the persistent Modal Volume ``dsv41-eval-results`` (``/vol/results``),
and drives ``python3 -m eval.run_eval`` with apples-to-apples flags:
  - ``--base-url``
  - ``--model DeepSeek-V4.1-Flash`` (canonical served model name)
  - ``--profile-name``
  - ``--loop-depth``
  - ``--suite`` (including ``standard`` and ``full`` for ``inspect_evals``)
  - ``--output-dir``
  - ``--inspect-tasks`` / ``--inspect-limit`` / ``--inspect-epochs`` (when set)

Preserves ``chat_template_kwargs.enable_thinking`` and enforces Tier 1 budget
caps (<= $300), VRAM checks, and the ``DS41_ALLOW_PAID_MODAL=1`` remote guard
before launching any 4-GPU container.

Usage (local dry-run):
  python3 modal/eval_runner.py --profile stock --dry-run
  python3 modal/eval_runner.py --profile vllm_loop --loop-depth 2 --suite standard --dry-run
  python3 modal/eval_runner.py --profile flare_loop --loop-depth 2 --suite full --dry-run
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = str(_THIS_DIR.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_local_modal_submodules() -> Tuple[Any, Any, Any]:
    """Import local ``_sdk``, ``config``, and ``cost`` without colliding with third-party ``modal``."""
    if __package__ in ("modal", "ds41_modal"):
        pkg = __package__
    else:
        existing = sys.modules.get("modal")
        mfile = getattr(existing, "__file__", None) if existing is not None else None
        is_local = (
            existing is not None
            and mfile is not None
            and os.path.realpath(str(Path(mfile).resolve().parent)) == os.path.realpath(str(_THIS_DIR))
        )
        if is_local:
            pkg = "modal"
        else:
            if "ds41_modal" not in sys.modules:
                mod = types.ModuleType("ds41_modal")
                mod.__path__ = [str(_THIS_DIR)]
                mod.__file__ = str(_THIS_DIR / "__init__.py")
                mod.__package__ = "ds41_modal"
                sys.modules["ds41_modal"] = mod
            pkg = "ds41_modal"
    return (
        importlib.import_module(f"{pkg}._sdk"),
        importlib.import_module(f"{pkg}.config"),
        importlib.import_module(f"{pkg}.cost"),
    )


_sdk_mod, _cfg_mod, _cost_mod = _import_local_modal_submodules()
HAS_REAL_MODAL_SDK = _sdk_mod.HAS_REAL_MODAL_SDK
is_remote_launch_allowed = _sdk_mod.is_remote_launch_allowed
modal_sdk = _sdk_mod.modal_sdk

ADAPTER_REPO = _cfg_mod.ADAPTER_REPO
BASE_MODEL_REPO = _cfg_mod.BASE_MODEL_REPO
BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
CANONICAL_SERVED_MODEL = _cfg_mod.CANONICAL_SERVED_MODEL
CHAT_TEMPLATE_THINKING_KEY = _cfg_mod.CHAT_TEMPLATE_THINKING_KEY
CHECKPOINTS_MOUNT_PATH = _cfg_mod.CHECKPOINTS_MOUNT_PATH
CHECKPOINTS_VOLUME_NAME = _cfg_mod.CHECKPOINTS_VOLUME_NAME
DEFAULT_ADAPTER_VARIANT = _cfg_mod.DEFAULT_ADAPTER_VARIANT
FLARE_IMAGE = _cfg_mod.FLARE_IMAGE
FLARE_REPO = _cfg_mod.FLARE_REPO
FLARE_REVISION = _cfg_mod.FLARE_REVISION
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
RESULTS_MOUNT_PATH = _cfg_mod.RESULTS_MOUNT_PATH
RESULTS_VOLUME_NAME = _cfg_mod.RESULTS_VOLUME_NAME
WEIGHTS_MOUNT_PATH = _cfg_mod.WEIGHTS_MOUNT_PATH
WEIGHTS_VOLUME_NAME = _cfg_mod.WEIGHTS_VOLUME_NAME
assert_no_secrets = _cfg_mod.assert_no_secrets

CostEstimate = _cost_mod.CostEstimate
VRAMBudget = _cost_mod.VRAMBudget
enforce_budget_guardrails = _cost_mod.enforce_budget_guardrails
enforce_vram_budget = _cost_mod.enforce_vram_budget
estimate_job_cost = _cost_mod.estimate_job_cost
estimate_vram_budget = _cost_mod.estimate_vram_budget
format_preflight_banner = _cost_mod.format_preflight_banner

app = modal_sdk.App("ds41-eval-runner")

_CONTAINER_APP_DIR = "/app"
_EVAL_CLIENT_PACKAGES: Tuple[str, ...] = (
    "httpx>=0.27.0",
    "openai>=1.55.0",
    "inspect-ai>=0.3.70",
    "inspect-evals>=0.3.70",
)
_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

eval_vllm_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("vllm>=0.6.6", *_EVAL_CLIENT_PACKAGES)
    .env({"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "PYTHONPATH": _CONTAINER_APP_DIR})
    .add_local_dir(str(_THIS_DIR), f"{_CONTAINER_APP_DIR}/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
    .add_local_dir(str(Path(_REPO_ROOT) / "eval"), f"{_CONTAINER_APP_DIR}/eval", ignore=_LOCAL_DIR_IGNORE)
    .add_local_dir(str(Path(_REPO_ROOT) / "flare"), f"{_CONTAINER_APP_DIR}/flare", ignore=_LOCAL_DIR_IGNORE)
)

eval_flare_image = (
    modal_sdk.Image.from_registry(FLARE_IMAGE, add_python="3.11")
    .pip_install(*_EVAL_CLIENT_PACKAGES)
    .env({"PYTHONPATH": _CONTAINER_APP_DIR})
    .add_local_dir(str(_THIS_DIR), f"{_CONTAINER_APP_DIR}/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
    .add_local_dir(str(Path(_REPO_ROOT) / "eval"), f"{_CONTAINER_APP_DIR}/eval", ignore=_LOCAL_DIR_IGNORE)
    .add_local_dir(str(Path(_REPO_ROOT) / "flare"), f"{_CONTAINER_APP_DIR}/flare", ignore=_LOCAL_DIR_IGNORE)
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
results_volume = modal_sdk.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])

VALID_PROFILES: Tuple[str, ...] = ("stock", "vllm_loop", "flare_loop")
VALID_SUITES: Tuple[str, ...] = (
    "all",
    "full",
    "livecodebench",
    "livecodebench_104",
    "speed",
    "regression",
    "standard",
)
DEFAULT_INSPECT_TASKS: Tuple[str, ...] = (
    "inspect_evals/gpqa_diamond",
    "inspect_evals/aime2025",
    "inspect_evals/ifeval",
    "inspect_evals/bfcl",
    "inspect_evals/mmlu_pro",
)


class ServerStartupError(RuntimeError):
    """Raised when the eval target engine exits prematurely or times out before readiness."""


@dataclass(frozen=True)
class EvalRunnerConfig:
    """Configuration for an isolated 4-GPU Modal A/B evaluation run."""

    profile: str = "flare_loop"
    profile_name: Optional[str] = None
    loop_depth: int = 2
    loopcd_omega: float = 0.0
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT
    use_distilled_mtp: bool = False
    suite: str = "all"
    inspect_tasks: Optional[str] = None
    inspect_limit: Optional[int] = None
    inspect_epochs: Optional[int] = None
    inspect_log_dir: Optional[str] = None
    output_dir: str = "results/modal_ab"
    gpu_type: str = "H200"
    num_gpus: int = 4
    port: int = 8000
    max_hours: float = 1.5
    max_steps: int = 104  # Max eval tasks/problems cap
    startup_timeout_s: float = 900.0
    tier: int = 1
    served_model_name: str = CANONICAL_SERVED_MODEL

    def resolved_profile_name(self) -> str:
        if self.profile_name:
            return self.profile_name
        suffix = f"_t{self.loop_depth}"
        if self.profile == "flare_loop":
            suffix += "_mtpdistill" if self.use_distilled_mtp else "_stockmtp"
        return f"{self.profile}{suffix}"

    def container_results_dir(self) -> str:
        return f"{RESULTS_MOUNT_PATH}/{self.resolved_profile_name()}"

    def validate(self) -> None:
        if self.profile not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile '{self.profile}'. Valid: {VALID_PROFILES}")
        if self.suite not in VALID_SUITES:
            raise ValueError(f"Unsupported suite '{self.suite}'. Valid: {VALID_SUITES}")
        if self.num_gpus != 4:
            raise ValueError(f"Isolated A/B eval runner requires 4 GPUs (TP4), got {self.num_gpus}")
        if self.loop_depth not in (1, 2, 3):
            raise ValueError(f"loop_depth must be in {{1, 2, 3}}, got {self.loop_depth}")
        if self.profile == "stock" and self.loop_depth != 1:
            raise ValueError("profile='stock' only supports --loop-depth 1.")
        if self.max_hours <= 0.0:
            raise ValueError(f"max_hours must be > 0, got {self.max_hours}")
        if self.startup_timeout_s <= 0.0:
            raise ValueError(f"startup_timeout_s must be > 0, got {self.startup_timeout_s}")
        if self.inspect_limit is not None and self.inspect_limit < 1:
            raise ValueError(f"inspect_limit must be >= 1, got {self.inspect_limit}")
        if self.inspect_epochs is not None and self.inspect_epochs < 1:
            raise ValueError(f"inspect_epochs must be >= 1, got {self.inspect_epochs}")
        if self.served_model_name != CANONICAL_SERVED_MODEL:
            raise ValueError(
                f"Served model name must remain canonical '{CANONICAL_SERVED_MODEL}' for API parity."
            )


def build_server_launch_spec(cfg: EvalRunnerConfig) -> Dict[str, Any]:
    """Build exact server command and env vars for Stock, vllm_loop, or Looped Flare."""
    cfg.validate()
    base_dir = f"{WEIGHTS_MOUNT_PATH}/base/{BASE_MODEL_REVISION}"
    adapter_dir = f"{WEIGHTS_MOUNT_PATH}/adapters/{cfg.adapter_variant}"
    flare_dir = f"{WEIGHTS_MOUNT_PATH}/flare/{FLARE_REVISION}"

    if cfg.profile == "stock":
        return {
            "engine": "flare",
            "image": FLARE_IMAGE,
            "env": {
                "FLARE_MODEL": cfg.served_model_name,
                "FLARE_CONTEXT": "1048576",
                "FLARE_MAX_CONCURRENCY": "32",
                "FLARE_MTP_DRAFT_TOKENS": "7",
                "FLARE_MTP_BUDGET": "128",
                "FLARE_MTP_ALPHA": "0.6",
                "FLARE_SCHEDULER_POLICY": "throughput",
                "FLARE_MEMORY_LIMIT": "-1G",
                "FLARE_PREFIX_CACHE_MEMORY": "112G",
                "FLARE_HOME": flare_dir,
            },
            "command": [
                "flare",
                "run",
                "--model",
                flare_dir,
                "--served-model-name",
                cfg.served_model_name,
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg.port),
                "--mtp-draft-tokens",
                "7",
                "--mtp-alpha",
                "0.6",
                "--scheduler-policy",
                "throughput",
                "--offline",
            ],
            "notes": "Stock Flare baseline (no --prefix-cache-disk, no --lossless-kv-compression).",
        }

    if cfg.profile == "vllm_loop":
        return {
            "engine": "vllm_loop",
            "image": "vllm-loop-cuda12.4",
            "env": {
                "DS41_REPO": BASE_MODEL_REPO,
                "DS41_REVISION": BASE_MODEL_REVISION,
                "DS41_ADAPTER_REPO": ADAPTER_REPO,
                "DS41_LOOP_DEPTH": str(cfg.loop_depth),
                "DS41_LOOPCD_OMEGA": str(cfg.loopcd_omega),
            },
            "command": [
                "vllm",
                "serve",
                base_dir,
                "--served-model-name",
                cfg.served_model_name,
                "--tensor-parallel-size",
                "4",
                "--max-model-len",
                "131072",
                "--enforce-eager",
                "--no-swa-bounded-replay",
                "--loop",
                adapter_dir,
                "--loop-depth",
                str(cfg.loop_depth),
                "--loopcd-omega",
                str(cfg.loopcd_omega),
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg.port),
            ],
            "notes": "Upstream vllm_loop reference (--enforce-eager, --no-swa-bounded-replay).",
        }

    # flare_loop
    mtp_weights = f"{WEIGHTS_MOUNT_PATH}/distilled_mtp/{cfg.adapter_variant}"
    cmd = [
        "flare",
        "run",
        "--model",
        f"{flare_dir}-loop-{cfg.adapter_variant}",
        "--served-model-name",
        cfg.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg.port),
        "--loop-default-depth",
        str(cfg.loop_depth),
        "--loop-cd-omega",
        str(cfg.loopcd_omega),
        "--mtp-draft-tokens",
        "7",
        "--mtp-alpha",
        "0.6",
        "--scheduler-policy",
        "throughput",
        "--publisher-keys",
        f"{WEIGHTS_MOUNT_PATH}/flare-publisher-local.json",
        "--trust-store",
        f"{WEIGHTS_MOUNT_PATH}/trust.toml",
        "--offline",
    ]
    if cfg.use_distilled_mtp:
        cmd.extend(["--mtp-weights", mtp_weights])

    return {
        "engine": "flare_loop",
        "image": "ds41-flare-loop:local",
        "env": {
            "FLARE_MODEL": cfg.served_model_name,
            "FLARE_LOOP_DEFAULT_DEPTH": str(cfg.loop_depth),
            "FLARE_LOOP_CD_OMEGA": str(cfg.loopcd_omega),
            "FLARE_MTP_DRAFT_TOKENS": "7",
            "FLARE_MTP_BUDGET": "128",
            "FLARE_MTP_ALPHA": "0.6",
            "FLARE_SCHEDULER_POLICY": "throughput",
            "FLARE_MEMORY_LIMIT": "-1G",
            "FLARE_PREFIX_CACHE_MEMORY": "112G",
            "FLARE_DISTILLED_MTP": "1" if cfg.use_distilled_mtp else "0",
        },
        "command": cmd,
        "notes": "Native Looped NVIDIA Flare with static CUDA graphs and isolated L24-L35 SWA KV slots.",
    }


def build_eval_harness_command(
    cfg: EvalRunnerConfig,
    *,
    base_url: str,
    output_dir_override: Optional[str] = None,
    inspect_log_dir_override: Optional[str] = None,
) -> List[str]:
    """Build the exact ``python3 -m eval.run_eval`` CLI command aligned with ``eval/``."""
    cfg.validate()
    out_dir = output_dir_override or cfg.output_dir
    cmd = [
        "python3",
        "-m",
        "eval.run_eval",
        "--base-url",
        base_url.rstrip("/"),
        "--model",
        cfg.served_model_name,
        "--profile-name",
        cfg.resolved_profile_name(),
        "--loop-depth",
        str(cfg.loop_depth),
        "--suite",
        cfg.suite,
        "--output-dir",
        out_dir,
    ]
    if cfg.inspect_tasks:
        cmd.extend(["--inspect-tasks", cfg.inspect_tasks])
    if cfg.inspect_limit is not None:
        cmd.extend(["--inspect-limit", str(cfg.inspect_limit)])
    if cfg.inspect_epochs is not None:
        cmd.extend(["--inspect-epochs", str(cfg.inspect_epochs)])
    resolved_inspect_log_dir = inspect_log_dir_override or cfg.inspect_log_dir
    if resolved_inspect_log_dir:
        cmd.extend(["--inspect-log-dir", resolved_inspect_log_dir])
    elif cfg.suite in ("standard", "full"):
        cmd.extend(["--inspect-log-dir", f"{out_dir.rstrip('/')}/inspect"])
    return cmd


def build_openai_compatibility_probe(cfg: EvalRunnerConfig) -> Dict[str, Any]:
    """Return canonical OpenAI-compatible request payload checking ``enable_thinking``."""
    return {
        "model": cfg.served_model_name,
        "messages": [{"role": "user", "content": "Return the integer 42."}],
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": 64,
        "chat_template_kwargs": {CHAT_TEMPLATE_THINKING_KEY: cfg.loop_depth > 1},
        "extra_body": {"loop_depth": cfg.loop_depth},
    }


def estimate_eval_cost_and_vram(
    cfg: EvalRunnerConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget]:
    """Estimate 4-GPU Modal A/B evaluation cost and per-GPU VRAM footprint."""
    cfg.validate()
    estimate = estimate_job_cost(
        job_name=f"eval_runner_{cfg.resolved_profile_name()}",
        tier=cfg.tier,
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        wall_hours=cfg.max_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
    )
    vram = estimate_vram_budget(
        workload="eval_4gpu",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        max_loop_depth=cfg.loop_depth,
        weights_dtype="fp8",
    )
    return estimate, vram


def _probe_models_endpoint(url: str, timeout_s: float = 2.0) -> bool:
    """Return True iff ``GET <url>`` responds with HTTP 200 (and parseable JSON when body is non-empty)."""
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return False
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return True
            data = json.loads(raw)
            return isinstance(data, dict)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _terminate_subprocess(proc: subprocess.Popen[Any], grace_s: float = 15.0) -> Dict[str, Any]:
    """Guarantee graceful SIGTERM -> SIGKILL teardown for a spawned server subprocess."""
    if proc.poll() is not None:
        return {"already_exited": True, "returncode": proc.returncode, "signal_used": None}

    signal_used = "SIGTERM"
    try:
        proc.terminate()
    except ProcessLookupError:
        return {"already_exited": True, "returncode": proc.returncode, "signal_used": None}

    try:
        rc = proc.wait(timeout=max(0.05, grace_s))
        return {"already_exited": False, "returncode": rc, "signal_used": signal_used}
    except subprocess.TimeoutExpired:
        signal_used = "SIGKILL"
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        rc = proc.wait(timeout=5.0)
        return {"already_exited": False, "returncode": rc, "signal_used": signal_used}


def _extract_flag_value(cmd: Sequence[str], flag: str) -> Optional[str]:
    for idx, tok in enumerate(cmd):
        if tok == flag and idx + 1 < len(cmd):
            return cmd[idx + 1]
    return None


def _rewrite_eval_cmd_for_results_dir(
    eval_cmd: Sequence[str],
    profile_results_dir: Path,
) -> List[str]:
    """Ensure ``--output-dir`` (and ``--inspect-log-dir`` for standard/full) persist in ``profile_results_dir``."""
    cmd = list(eval_cmd)
    out_str = str(profile_results_dir)
    if "--output-dir" in cmd:
        idx = cmd.index("--output-dir")
        if idx + 1 < len(cmd):
            cmd[idx + 1] = out_str
        else:
            cmd.append(out_str)
    else:
        cmd.extend(["--output-dir", out_str])

    suite = (_extract_flag_value(cmd, "--suite") or "").strip().lower()
    inspect_dir = str(profile_results_dir / "inspect")
    if "--inspect-log-dir" in cmd:
        idx = cmd.index("--inspect-log-dir")
        if idx + 1 < len(cmd):
            current = cmd[idx + 1]
            if not str(current).startswith(out_str):
                cmd[idx + 1] = inspect_dir
        else:
            cmd.append(inspect_dir)
    elif suite in ("standard", "full"):
        cmd.extend(["--inspect-log-dir", inspect_dir])
    return cmd


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def collect_eval_results_summary(
    profile_results_dir: Path,
    profile_name: str,
    *,
    volume_name: str = RESULTS_VOLUME_NAME,
    results_mount: str = RESULTS_MOUNT_PATH,
) -> Dict[str, Any]:
    """Parse persisted eval JSON & Inspect `.eval` outputs into a caller-ready summary payload."""
    combined = _safe_read_json(profile_results_dir / f"{profile_name}_eval.json")
    suites_blob: Dict[str, Any] = {}
    if combined and isinstance(combined.get("suites"), dict):
        suites_blob = dict(combined["suites"])
    else:
        for suite_key in ("livecodebench", "speed", "regression", "standard"):
            part = _safe_read_json(profile_results_dir / f"{profile_name}_{suite_key}.json")
            if part is not None:
                suites_blob[suite_key] = part

    metrics: Dict[str, Any] = {}
    lcb = suites_blob.get("livecodebench")
    if isinstance(lcb, dict):
        metrics["livecodebench"] = {
            "passed": lcb.get("passed"),
            "total": lcb.get("total"),
            "pass_at_1": lcb.get("pass_at_1"),
            "mean_think_tokens": lcb.get("mean_think_tokens"),
            "wall_clock_s_per_solved_problem": lcb.get("wall_clock_s_per_solved_problem"),
        }

    sp = suites_blob.get("speed")
    if isinstance(sp, dict):
        sp_summary = sp.get("summary") if isinstance(sp.get("summary"), dict) else sp
        metrics["speed"] = {
            "c1_tetris_decode_tok_s": sp_summary.get("c1_tetris_decode_tok_s"),
            "c1_tetris_ttft_ms": sp_summary.get("c1_tetris_ttft_ms"),
            "c4_aggregate_decode_tok_s": sp_summary.get("c4_aggregate_decode_tok_s"),
            "c8_aggregate_decode_tok_s": sp_summary.get("c8_aggregate_decode_tok_s"),
            "dspark_k7_overall_acceptance": sp_summary.get("dspark_k7_overall_acceptance"),
        }

    reg = suites_blob.get("regression")
    if isinstance(reg, dict):
        tool_calling = reg.get("tool_calling") or {}
        non_thinking = reg.get("non_thinking_fidelity") or {}
        tool_safety = reg.get("tool_safety") or {}
        metrics["regression"] = {
            "tool_calling_valid": tool_calling.get("valid"),
            "tool_calling_total": tool_calling.get("total"),
            "non_thinking_passed": non_thinking.get("passed_count"),
            "non_thinking_total": non_thinking.get("total"),
            "non_thinking_think_leaks": non_thinking.get("think_leaks"),
            "tool_safety_unsafe_allow_ratio": tool_safety.get("unsafe_allow_ratio"),
        }

    std = suites_blob.get("standard") or suites_blob.get("inspect")
    if isinstance(std, dict):
        tasks_summary: Dict[str, Any] = {}
        raw_tasks = std.get("tasks") if isinstance(std.get("tasks"), dict) else std.get("benchmarks")
        if isinstance(raw_tasks, dict):
            for tname, tval in raw_tasks.items():
                if isinstance(tval, dict):
                    tasks_summary[tname] = {
                        "accuracy": tval.get("accuracy"),
                        "samples": tval.get("samples"),
                        "mean_reasoning_tokens": tval.get("mean_reasoning_tokens"),
                        "seconds_per_solved": tval.get("seconds_per_solved"),
                    }
        elif isinstance(raw_tasks, list):
            for tval in raw_tasks:
                if isinstance(tval, dict) and tval.get("task"):
                    tasks_summary[str(tval["task"])] = {
                        "accuracy": tval.get("accuracy"),
                        "samples": tval.get("samples"),
                        "mean_reasoning_tokens": tval.get("mean_reasoning_tokens"),
                        "seconds_per_solved": tval.get("seconds_per_solved"),
                    }
        std_summary = std.get("summary") if isinstance(std.get("summary"), dict) else {}
        overall_acc = std.get("overall_accuracy")
        if overall_acc is None:
            overall_acc = std_summary.get("mean_accuracy")
        mean_reasoning = (
            std.get("mean_reasoning_tokens")
            if std.get("mean_reasoning_tokens") is not None
            else std_summary.get("mean_reasoning_tokens")
        )
        mean_sec_per_solved = (
            std.get("mean_seconds_per_solved")
            if std.get("mean_seconds_per_solved") is not None
            else std_summary.get("mean_seconds_per_solved")
        )
        metrics["inspect_evals"] = {
            "tasks": tasks_summary,
            "overall_accuracy": overall_acc,
            "mean_reasoning_tokens": mean_reasoning,
            "mean_seconds_per_solved": mean_sec_per_solved,
            "log_dir": std.get("log_dir"),
        }

    artifacts: List[Dict[str, Any]] = []
    inspect_archives: List[str] = []
    if profile_results_dir.exists():
        for fpath in sorted(p for p in profile_results_dir.rglob("*") if p.is_file()):
            rel = fpath.relative_to(profile_results_dir).as_posix()
            artifacts.append({"relpath": rel, "size_bytes": fpath.stat().st_size})
            if fpath.suffix == ".eval":
                inspect_archives.append(rel)

    remote_rel_dir = profile_name
    download_results_payload = {
        "volume_name": volume_name,
        "mount_path": results_mount,
        "remote_dir": f"{results_mount.rstrip('/')}/{remote_rel_dir}",
        "pull_command": f"modal volume get {volume_name} {remote_rel_dir} ./results/modal_ab/{remote_rel_dir}",
        "artifact_count": len(artifacts),
        "inspect_eval_archives": inspect_archives,
        "artifacts": artifacts,
    }
    return {
        "metrics": metrics,
        "summary_json_found": combined is not None,
        "download_results": download_results_payload,
    }


def download_results(summary_payload: Dict[str, Any], local_output_dir: Path) -> Path:
    """Persist the caller-facing remote eval summary JSON locally (secret-checked)."""
    assert_no_secrets(summary_payload, context="eval_runner_download_results")
    local_output_dir.mkdir(parents=True, exist_ok=True)
    profile = str(summary_payload.get("profile_name") or "modal_eval")
    dest = local_output_dir / f"{profile}_modal_summary.json"
    dest.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def execute_endpoint_eval_lifecycle(
    server_spec: Dict[str, Any],
    eval_cmd: Sequence[str],
    *,
    profile_name: Optional[str] = None,
    results_root: Path = Path(RESULTS_MOUNT_PATH),
    host: str = "127.0.0.1",
    port: int = 8000,
    startup_timeout_s: float = 900.0,
    eval_timeout_s: float = 3.5 * 3600.0,
    initial_poll_interval_s: float = 0.5,
    max_poll_interval_s: float = 5.0,
    shutdown_grace_s: float = 15.0,
    workdir: Optional[Path] = None,
    volume_commit_fn: Optional[Callable[[], None]] = None,
    health_check_fn: Optional[Callable[[str, float], bool]] = None,
) -> Dict[str, Any]:
    """Run full serving -> readiness poll -> eval harness -> guaranteed teardown + commit lifecycle.

    Steps:
      1. Launch ``server_spec["command"]`` with merged env, teeing stdout+stderr
         to ``<results_root>/<profile>/server.log`` and ``sys.stdout``.
      2. Poll ``http://<host>:<port>/v1/models`` with bounded exponential backoff,
         failing fast via ``ServerStartupError`` if the server subprocess exits early.
      3. Execute ``eval_cmd`` (saving outputs & Inspect ``.eval`` logs into
         ``<results_root>/<profile>/``).
      4. Guarantee graceful ``SIGTERM`` -> ``SIGKILL`` server teardown in ``finally:``
         and invoke ``volume_commit_fn()`` so logs and eval artifacts persist durably.
    """
    resolved_profile = (
        profile_name
        or _extract_flag_value(eval_cmd, "--profile-name")
        or str(server_spec.get("engine") or "modal_eval")
    )
    profile_results_dir = Path(results_root) / resolved_profile
    profile_results_dir.mkdir(parents=True, exist_ok=True)
    server_log_path = profile_results_dir / "server.log"
    eval_log_path = profile_results_dir / "eval.log"

    server_cmd = list(server_spec["command"])
    server_env = dict(os.environ)
    for k, v in server_spec.get("env", {}).items():
        server_env[str(k)] = str(v)

    resolved_eval_cmd = _rewrite_eval_cmd_for_results_dir(eval_cmd, profile_results_dir)
    eval_env = dict(os.environ)
    if workdir is not None:
        existing_pp = eval_env.get("PYTHONPATH", "")
        eval_env["PYTHONPATH"] = f"{workdir}:{existing_pp}" if existing_pp else str(workdir)

    probe_fn = health_check_fn or _probe_models_endpoint
    models_url = f"http://{host}:{port}/v1/models"

    t_start = time.monotonic()
    log_tail: Deque[str] = deque(maxlen=40)
    log_fh = server_log_path.open("w", encoding="utf-8")

    server_proc = subprocess.Popen(
        server_cmd,
        cwd=str(workdir) if workdir is not None else None,
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _tee_server_output() -> None:
        assert server_proc.stdout is not None
        try:
            for line in server_proc.stdout:
                log_tail.append(line.rstrip("\n"))
                try:
                    log_fh.write(line)
                    log_fh.flush()
                except ValueError:
                    break
                try:
                    sys.stdout.write(f"[server:{resolved_profile}] {line}")
                    sys.stdout.flush()
                except Exception:
                    pass
        finally:
            try:
                server_proc.stdout.close()
            except Exception:
                pass

    tee_thread = threading.Thread(target=_tee_server_output, daemon=True)
    tee_thread.start()

    teardown_info: Dict[str, Any] = {}
    result: Optional[Dict[str, Any]] = None
    try:
        # Phase 1: Bounded exponential backoff readiness poll with fail-fast on early exit
        deadline = time.monotonic() + startup_timeout_s
        interval = max(0.02, initial_poll_interval_s)
        ready = False
        poll_attempts = 0

        while time.monotonic() < deadline:
            poll_attempts += 1
            exit_code = server_proc.poll()
            if exit_code is not None:
                tee_thread.join(timeout=2.0)
                tail_text = "\n".join(log_tail)
                raise ServerStartupError(
                    f"Server subprocess ({server_spec.get('engine')}) exited prematurely with code "
                    f"{exit_code} before {models_url} became ready.\n"
                    f"Server log ({server_log_path}):\n{tail_text}"
                )

            if probe_fn(models_url, min(2.0, max(0.2, deadline - time.monotonic()))):
                ready = True
                break

            sleep_for = min(interval, max(0.0, deadline - time.monotonic()))
            if sleep_for > 0:
                time.sleep(sleep_for)
            interval = min(max_poll_interval_s, interval * 1.5)

        if not ready:
            tail_text = "\n".join(log_tail)
            raise ServerStartupError(
                f"Timed out after {startup_timeout_s:.1f}s waiting for {models_url} "
                f"({poll_attempts} attempts).\nServer log ({server_log_path}):\n{tail_text}"
            )

        startup_elapsed_s = round(time.monotonic() - t_start, 3)

        # Phase 2: Drive eval/run_eval.py against http://127.0.0.1:<port>/v1
        t_eval_start = time.monotonic()
        eval_proc = subprocess.run(
            resolved_eval_cmd,
            cwd=str(workdir) if workdir is not None else None,
            env=eval_env,
            capture_output=True,
            text=True,
            timeout=eval_timeout_s,
            check=False,
        )
        eval_elapsed_s = round(time.monotonic() - t_eval_start, 3)

        eval_log_text = (
            f"$ {' '.join(resolved_eval_cmd)}\n"
            f"returncode={eval_proc.returncode}\n"
            f"--- STDOUT ---\n{eval_proc.stdout}\n"
            f"--- STDERR ---\n{eval_proc.stderr}\n"
        )
        eval_log_path.write_text(eval_log_text, encoding="utf-8")

        collected = collect_eval_results_summary(
            profile_results_dir,
            resolved_profile,
            volume_name=RESULTS_VOLUME_NAME,
            results_mount=str(results_root),
        )

        result = {
            "status": "passed" if eval_proc.returncode == 0 else "failed",
            "passed": eval_proc.returncode == 0,
            "profile_name": resolved_profile,
            "engine": server_spec.get("engine"),
            "endpoint_url": f"http://{host}:{port}/v1",
            "startup_elapsed_s": startup_elapsed_s,
            "startup_poll_attempts": poll_attempts,
            "eval_elapsed_s": eval_elapsed_s,
            "eval_returncode": eval_proc.returncode,
            "eval_command": resolved_eval_cmd,
            "server_log_path": str(server_log_path),
            "eval_log_path": str(eval_log_path),
            "metrics": collected["metrics"],
            "summary_json_found": collected["summary_json_found"],
            "download_results": collected["download_results"],
            "eval_stderr_tail": eval_proc.stderr.splitlines()[-20:] if eval_proc.stderr else [],
        }
        return result
    finally:
        teardown_info = _terminate_subprocess(server_proc, grace_s=shutdown_grace_s)
        tee_thread.join(timeout=5.0)
        try:
            log_fh.flush()
            log_fh.close()
        except Exception:
            pass
        if volume_commit_fn is not None:
            volume_commit_fn()
        if result is not None:
            result["server_teardown"] = teardown_info


@app.function(
    image=eval_vllm_image,
    gpu="H200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM (188.8 GiB Engram tables + 112 GiB prefix cache + headroom)
    timeout=4 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
        RESULTS_MOUNT_PATH: results_volume,
    },
    secrets=[hf_secret],
)
def run_vllm_eval_endpoint_remote(
    server_spec: Dict[str, Any],
    eval_cmd: List[str],
    max_steps: int = 104,
    profile_name: Optional[str] = None,
    port: int = 8000,
    startup_timeout_s: float = 900.0,
) -> Dict[str, Any]:
    """Spin up an isolated 4-GPU Modal vLLM/vllm_loop server, run ``eval/run_eval.py``, commit results, and tear down."""
    res = execute_endpoint_eval_lifecycle(
        server_spec,
        eval_cmd,
        profile_name=profile_name,
        results_root=Path(RESULTS_MOUNT_PATH),
        host="127.0.0.1",
        port=port,
        startup_timeout_s=startup_timeout_s,
        workdir=Path(_CONTAINER_APP_DIR),
        volume_commit_fn=results_volume.commit,
    )
    res["max_steps"] = max_steps
    return res


@app.function(
    image=eval_flare_image,
    gpu="H200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM (188.8 GiB Engram tables + 112 GiB prefix cache + headroom)
    timeout=4 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
        RESULTS_MOUNT_PATH: results_volume,
    },
    secrets=[hf_secret],
)
def run_flare_eval_endpoint_remote(
    server_spec: Dict[str, Any],
    eval_cmd: List[str],
    max_steps: int = 104,
    profile_name: Optional[str] = None,
    port: int = 8000,
    startup_timeout_s: float = 900.0,
) -> Dict[str, Any]:
    """Spin up an isolated 4-GPU Modal NVIDIA Flare server (stock or looped), run ``eval/run_eval.py``, commit results, and tear down."""
    res = execute_endpoint_eval_lifecycle(
        server_spec,
        eval_cmd,
        profile_name=profile_name,
        results_root=Path(RESULTS_MOUNT_PATH),
        host="127.0.0.1",
        port=port,
        startup_timeout_s=startup_timeout_s,
        workdir=Path(_CONTAINER_APP_DIR),
        volume_commit_fn=results_volume.commit,
    )
    res["max_steps"] = max_steps
    return res


def select_remote_eval_entrypoint(server_spec: Dict[str, Any]) -> Tuple[str, Any, Any]:
    """Dispatch to the engine-appropriate Modal container image & remote function."""
    engine = server_spec.get("engine")
    if engine in ("flare", "flare_loop"):
        return ("run_flare_eval_endpoint_remote", run_flare_eval_endpoint_remote, eval_flare_image)
    if engine == "vllm_loop":
        return ("run_vllm_eval_endpoint_remote", run_vllm_eval_endpoint_remote, eval_vllm_image)
    raise ValueError(f"Unsupported eval server engine '{engine}'")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated 4-GPU Modal A/B runner for Stock, vllm_loop, and Looped Flare endpoints."
    )
    parser.add_argument("--profile", default="flare_loop", choices=VALID_PROFILES)
    parser.add_argument("--profile-name", default=None, help="Override label passed to eval/run_eval.py.")
    parser.add_argument("--loop-depth", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--loopcd-omega", type=float, default=0.0)
    parser.add_argument("--adapter-variant", default=DEFAULT_ADAPTER_VARIANT)
    parser.add_argument("--use-distilled-mtp", action="store_true")
    parser.add_argument("--suite", default="all", choices=VALID_SUITES)
    parser.add_argument(
        "--inspect-tasks",
        default=None,
        help="Comma-separated inspect_evals tasks forwarded to eval/run_eval.py (for --suite standard/full).",
    )
    parser.add_argument(
        "--inspect-limit",
        type=int,
        default=None,
        help="Per-task sample limit forwarded to eval/run_eval.py --inspect-limit.",
    )
    parser.add_argument(
        "--inspect-epochs",
        type=int,
        default=None,
        help="Epochs count forwarded to eval/run_eval.py --inspect-epochs.",
    )
    parser.add_argument(
        "--inspect-log-dir",
        default=None,
        help="Override directory for Inspect .eval archives (defaults to /vol/results/<profile>/inspect in container).",
    )
    parser.add_argument("--output-dir", default="results/modal_ab")
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=104, help="Max eval problems / tasks cap.")
    parser.add_argument("--startup-timeout", type=float, default=900.0, help="Server readiness timeout in seconds.")
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")
    # Auto-set loop_depth=1 for stock if user did not explicitly override
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    loop_depth = 1 if (args.profile == "stock" and "--loop-depth" not in raw_argv) else args.loop_depth

    cfg = EvalRunnerConfig(
        profile=args.profile,
        profile_name=args.profile_name,
        loop_depth=loop_depth,
        loopcd_omega=args.loopcd_omega,
        adapter_variant=args.adapter_variant,
        use_distilled_mtp=args.use_distilled_mtp,
        suite=args.suite,
        inspect_tasks=args.inspect_tasks,
        inspect_limit=args.inspect_limit,
        inspect_epochs=args.inspect_epochs,
        inspect_log_dir=args.inspect_log_dir,
        output_dir=args.output_dir,
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        startup_timeout_s=args.startup_timeout,
    )
    estimate, vram = estimate_eval_cost_and_vram(
        cfg,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(estimate, dry_run=args.dry_run)
    enforce_vram_budget(vram)

    server_spec = build_server_launch_spec(cfg)
    remote_name, remote_fn, _ = select_remote_eval_entrypoint(server_spec)
    endpoint_url = f"http://127.0.0.1:{cfg.port}/v1"
    container_out_dir = cfg.container_results_dir()
    eval_cmd = build_eval_harness_command(
        cfg,
        base_url=endpoint_url,
        output_dir_override=container_out_dir,
    )
    probe = build_openai_compatibility_probe(cfg)

    payload = {
        "app": app.name,
        "profile": cfg.profile,
        "profile_name": cfg.resolved_profile_name(),
        "remote_entrypoint": remote_name,
        "results_volume": RESULTS_VOLUME_NAME,
        "results_mount_path": RESULTS_MOUNT_PATH,
        "container_results_dir": container_out_dir,
        "dry_run": args.dry_run,
        "config": asdict(cfg),
        "server_spec": server_spec,
        "eval_command": eval_cmd,
        "openai_probe": probe,
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
    }
    assert_no_secrets(payload, context="eval_runner_plan")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=cfg.max_steps))
        print(f"  Profile           : {cfg.resolved_profile_name()} (engine={server_spec['engine']}, fn={remote_name})")
        print(f"  Served Model      : {cfg.served_model_name} (chat_template_kwargs.{CHAT_TEMPLATE_THINKING_KEY})")
        print(f"  Results Volume    : {RESULTS_VOLUME_NAME} -> {container_out_dir}")
        print(f"  Server Command    : {' '.join(server_spec['command'])}")
        print(f"  Eval Command      : {' '.join(eval_cmd)}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        res = remote_fn.remote(
            server_spec,
            eval_cmd,
            max_steps=cfg.max_steps,
            profile_name=cfg.resolved_profile_name(),
            port=cfg.port,
            startup_timeout_s=cfg.startup_timeout_s,
        )
    local_summary_path = download_results(res, Path(cfg.output_dir) / cfg.resolved_profile_name())
    res["local_summary_path"] = str(local_summary_path)
    print(json.dumps(res, indent=2))
    return 0 if res.get("passed", False) else 1


@app.local_entrypoint()
def modal_entrypoint(
    eval_profile: str = "flare_loop",
    profile_name: str = "",
    loop_depth: int = 0,
    loopcd_omega: float = 0.0,
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    use_distilled_mtp: bool = False,
    suite: str = "all",
    inspect_tasks: str = "",
    inspect_limit: int = 0,
    inspect_epochs: int = 0,
    inspect_log_dir: str = "",
    output_dir: str = "results/modal_ab",
    gpu: str = "H200",
    num_gpus: int = 4,
    max_hours: float = 1.5,
    max_steps: int = 104,
    startup_timeout: float = 900.0,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    dry_run: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/eval_runner.py --eval-profile stock ...`)."""
    argv: List[str] = [
        "--profile",
        eval_profile,
        "--loopcd-omega",
        str(loopcd_omega),
        "--adapter-variant",
        adapter_variant,
        "--suite",
        suite,
        "--output-dir",
        output_dir,
        "--gpu",
        gpu,
        "--num-gpus",
        str(num_gpus),
        "--max-hours",
        str(max_hours),
        "--max-steps",
        str(max_steps),
        "--startup-timeout",
        str(startup_timeout),
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if profile_name:
        argv.extend(["--profile-name", profile_name])
    if loop_depth > 0:
        argv.extend(["--loop-depth", str(loop_depth)])
    if use_distilled_mtp:
        argv.append("--use-distilled-mtp")
    if inspect_tasks:
        argv.extend(["--inspect-tasks", inspect_tasks])
    if inspect_limit > 0:
        argv.extend(["--inspect-limit", str(inspect_limit)])
    if inspect_epochs > 0:
        argv.extend(["--inspect-epochs", str(inspect_epochs)])
    if inspect_log_dir:
        argv.extend(["--inspect-log-dir", inspect_log_dir])
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
    if dry_run:
        argv.append("--dry-run")
    if json_output:
        argv.append("--json")
    rc = main(argv, in_modal_run=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
