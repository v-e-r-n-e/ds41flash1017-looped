"""Tier 2 GRPO/DAPO RLVR trainer (gated behind ``--tier2-approved``).

Trains the Tier 2 looped adapter with verifiable coding unit-test and JSON/tool-schema
rewards plus the length-efficiency reward shaping from ``PLAN.md``:

    R = R_correctness - lambda_len * max(0, tokens - target_budget) - lambda_format * format_penalty

Implements:
  - Exact length-efficiency & format-penalty reward math
  - Isolated subprocess Python unit-test verifier with hard timeout
  - Strict JSON / tool-call schema verifier (supporting production agentic tool contracts)
  - GRPO group-relative advantage normalization + DAPO asymmetric clip-higher
    (``eps_low=0.20``, ``eps_high=0.28``) + dynamic sampling (filtering zero-variance groups)
  - Full PyTorch multi-GPU (4x–8x H200) GRPO/DAPO RLVR training loop with frozen SFT
    reference KL penalty, quantized base weights (FP8+MXFP4) + Engram CPU offload,
    resumable checkpointing, and canonical ``vllm_loop`` + ``flare/packager`` adapter export.

Usage (local dry-run & synthetic smoke test):
  python3 modal/train_rlvr.py --dry-run
  python3 modal/train_rlvr.py --local-smoke --max-steps 20
  modal run modal/train_rlvr.py --help
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # optional at parse time for standalone `modal run`
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_MODAL_SRC_DIR = _THIS_DIR if (_THIS_DIR / "_sdk.py").exists() else Path("/app/ds41_modal")
_REPO_ROOT = str(_MODAL_SRC_DIR.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_local_modal_submodules() -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Import local ``_sdk``, ``config``, ``cost``, ``models``, ``weights_io``, ``dsv41_model``."""
    if __package__ in ("modal", "ds41_modal"):
        pkg = __package__
    else:
        existing = sys.modules.get("modal")
        mfile = getattr(existing, "__file__", None) if existing is not None else None
        is_local = (
            existing is not None
            and mfile is not None
            and os.path.realpath(str(Path(mfile).resolve().parent)) == os.path.realpath(str(_MODAL_SRC_DIR))
        )
        if is_local:
            pkg = "modal"
        else:
            if "ds41_modal" not in sys.modules:
                mod = types.ModuleType("ds41_modal")
                mod.__path__ = [str(_MODAL_SRC_DIR)]
                mod.__file__ = str(_MODAL_SRC_DIR / "__init__.py")
                mod.__package__ = "ds41_modal"
                sys.modules["ds41_modal"] = mod
            pkg = "ds41_modal"
    return (
        importlib.import_module(f"{pkg}._sdk"),
        importlib.import_module(f"{pkg}.config"),
        importlib.import_module(f"{pkg}.cost"),
        importlib.import_module(f"{pkg}.models"),
        importlib.import_module(f"{pkg}.weights_io"),
        importlib.import_module(f"{pkg}.dsv41_model"),
    )


_sdk_mod, _cfg_mod, _cost_mod, _models_mod, _weights_io_mod, _dsv41_mod = _import_local_modal_submodules()
HAS_REAL_MODAL_SDK = _sdk_mod.HAS_REAL_MODAL_SDK
is_remote_launch_allowed = _sdk_mod.is_remote_launch_allowed
modal_sdk = _sdk_mod.modal_sdk

BASE_MODEL_REPO = _cfg_mod.BASE_MODEL_REPO
BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
CHECKPOINTS_MOUNT_PATH = _cfg_mod.CHECKPOINTS_MOUNT_PATH
CHECKPOINTS_VOLUME_NAME = _cfg_mod.CHECKPOINTS_VOLUME_NAME
DS41_ARCH = _cfg_mod.DS41_ARCH
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
L20_CACHE_MOUNT_PATH = _cfg_mod.L20_CACHE_MOUNT_PATH
L20_CACHE_VOLUME_NAME = _cfg_mod.L20_CACHE_VOLUME_NAME
TRAINING_CUDA_BASE_IMAGE = _cfg_mod.TRAINING_CUDA_BASE_IMAGE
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

SyntheticRecurrentConsumer = _models_mod.SyntheticRecurrentConsumer
Tier2AdapterConfig = _models_mod.Tier2AdapterConfig
build_torch_loop_adapter_suite = _models_mod.build_torch_loop_adapter_suite
estimate_tier2_adapter_params = _models_mod.estimate_tier2_adapter_params

RawSafetensorsIndex = _weights_io_mod.RawSafetensorsIndex
load_safetensors_weight_map = _weights_io_mod.load_safetensors_weight_map
materialize_module_from_safetensors = _weights_io_mod.materialize_module_from_safetensors

SafetensorsEngramBank = _dsv41_mod.SafetensorsEngramBank
build_dsv41_embed_torch = _dsv41_mod.build_dsv41_embed_torch
build_dsv41_head_norm_torch = _dsv41_mod.build_dsv41_head_norm_torch
dsv41_empty_kv_state_torch = _dsv41_mod.dsv41_empty_kv_state_torch
dsv41_final_collapse_torch = _dsv41_mod.dsv41_final_collapse_torch
dsv41_init_streams_torch = _dsv41_mod.dsv41_init_streams_torch
load_dsv41_config = _dsv41_mod.load_dsv41_config
load_dsv41_layer_torch = _dsv41_mod.load_dsv41_layer_torch
load_dsv41_tokenizer = _dsv41_mod.load_dsv41_tokenizer

app = modal_sdk.App("ds41-train-rlvr-tier2")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

rlvr_image = (
    modal_sdk.Image.from_registry(TRAINING_CUDA_BASE_IMAGE, add_python="3.11")
    .entrypoint([])
    .uv_pip_install(
        "torch>=2.6.0",
        "tokenizers>=0.20.0",
        "safetensors>=0.4.5",
        "datasets>=3.0.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "huggingface_hub[hf_xet]>=1.0.0",
        "einops>=0.8.0",
        "numpy>=1.26.0",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NCCL_DEBUG": "WARN",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])

# Built-in verifiable Python + JSON/tool-schema tasks (augmented by HF MBPP/CodeContests or staged JSONL)
_BUILTIN_VERIFIABLE_TASKS: Tuple[Dict[str, Any], ...] = (
    {
        "task_id": "py_lis_length",
        "verifier": "python",
        "prompt": (
            "Write a Python function `lis_length(nums: list[int]) -> int` returning the length "
            "of the strictly increasing subsequence in O(n log n) time. Output your final code in a ```python``` block."
        ),
        "test_code": (
            "assert lis_length([]) == 0\n"
            "assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
            "assert lis_length([0, 1, 0, 3, 2, 3]) == 4\n"
            "assert lis_length([7, 7, 7, 7]) == 1\n"
        ),
    },
    {
        "task_id": "py_merge_intervals",
        "verifier": "python",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals and returns them sorted. Output your final code in a ```python``` block."
        ),
        "test_code": (
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "task_id": "tool_search_docs",
        "verifier": "json_schema",
        "prompt": (
            "Emit ONLY a strict JSON object with keys `tool` (must be `search_docs`) and "
            "`args` (`query`: string, `limit`: integer). Search for 'sliding window attention' with limit 5."
        ),
        "schema": {
            "type": "object",
            "required": ["tool", "args"],
            "additionalProperties": False,
            "properties": {
                "tool": {"type": "string", "enum": ["search_docs"]},
                "args": {
                    "type": "object",
                    "required": ["query", "limit"],
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                },
            },
        },
    },
)

_PYTHON_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class RewardConfig:
    """Hyperparameters for length-efficiency RLVR reward shaping."""

    target_budget: int = 8192
    lambda_len: float = 1e-4          # Penalty per token above target_budget
    lambda_format: float = 0.25       # Penalty multiplier on format_penalty in [0, 1]


@dataclass(frozen=True)
class RLVRTrainConfig:
    """Configuration for Tier 2 GRPO / DAPO RLVR on 4x–8x H200."""

    run_name: str = "rlvr_tier2"
    gpu_type: str = "H200"
    num_gpus: int = 8
    max_steps: int = 1200
    checkpoint_every: int = 100
    group_size: int = 8               # G rollouts per prompt
    prompts_per_step: int = 16
    seq_len: int = 16384
    max_new_tokens: int = 1024
    lora_rank: int = 96
    router_lora_rank: int = 48
    loop_depth: int = 2               # Primary RLVR depth (can mix T=2,3)
    learning_rate: float = 5e-6
    clip_eps_low: float = 0.20        # DAPO asymmetric clip-higher
    clip_eps_high: float = 0.28
    kl_beta: float = 0.01
    dynamic_sampling: bool = True     # DAPO: skip zero-variance reward groups
    target_budget: int = 8192
    lambda_len: float = 1e-4
    lambda_format: float = 0.25
    temperature: float = 1.0
    init_adapter_path: Optional[str] = None
    tasks_file: Optional[str] = None
    gradient_checkpointing: bool = True
    seed: int = 42

    def validate(self) -> Tier2AdapterConfig:
        if self.num_gpus not in (4, 8):
            raise ValueError(f"Tier 2 RLVR requires 4 or 8 GPUs, got {self.num_gpus}")
        if self.group_size < 2:
            raise ValueError(f"GRPO/DAPO group_size must be >= 2, got {self.group_size}")
        if self.clip_eps_high < self.clip_eps_low or self.clip_eps_low <= 0.0:
            raise ValueError(
                f"Expected 0 < clip_eps_low <= clip_eps_high, got ({self.clip_eps_low}, {self.clip_eps_high})"
            )
        adapter_cfg = Tier2AdapterConfig(
            lora_rank=self.lora_rank,
            lora_alpha=float(self.lora_rank * 2),
            router_lora_rank=self.router_lora_rank,
            router_lora_alpha=float(self.router_lora_rank),
            max_depth=3,
        )
        adapter_cfg.validate()
        return adapter_cfg


# ---------------------------------------------------------------------------
# Verifiable Reward Functions (Exact Formula from PLAN.md)
# ---------------------------------------------------------------------------
def compute_length_efficiency_reward(
    r_correctness: float,
    tokens: int,
    *,
    target_budget: int = 8192,
    lambda_len: float = 1e-4,
    lambda_format: float = 0.25,
    format_penalty: float = 0.0,
) -> float:
    """Exact RLVR reward from PLAN.md:

        R = R_correctness - lambda_len * max(0, tokens - target_budget) - lambda_format * format_penalty
    """
    if tokens < 0:
        raise ValueError(f"tokens must be >= 0, got {tokens}")
    if not (0.0 <= format_penalty <= 1.0):
        raise ValueError(f"format_penalty must be in [0.0, 1.0], got {format_penalty}")
    overflow = max(0, tokens - target_budget)
    return float(r_correctness - lambda_len * overflow - lambda_format * format_penalty)


_THINK_OPEN_RE = re.compile(r"<think>")
_THINK_CLOSE_RE = re.compile(r"</think>")


def evaluate_format_penalty(response_text: str, *, require_think_tags: bool = False) -> Tuple[float, Dict[str, Any]]:
    """Inspect `<think>...</think>` well-formedness and non-empty final answer.

    Returns ``(format_penalty in [0.0, 1.0], diagnostics)``.
    """
    opens = len(_THINK_OPEN_RE.findall(response_text))
    closes = len(_THINK_CLOSE_RE.findall(response_text))
    penalty = 0.0
    issues: List[str] = []

    if opens != closes:
        penalty += 0.6
        issues.append(f"mismatched_think_tags(open={opens},close={closes})")
    elif opens > 1:
        penalty += 0.3
        issues.append(f"multiple_think_blocks({opens})")
    elif require_think_tags and opens == 0:
        penalty += 0.4
        issues.append("missing_think_block")

    final_answer = response_text
    if opens == 1 and closes == 1:
        close_idx = response_text.find("</think>")
        open_idx = response_text.find("<think>")
        if close_idx < open_idx:
            penalty += 0.6
            issues.append("inverted_think_tags")
        else:
            final_answer = response_text[close_idx + len("</think>") :].strip()
    else:
        final_answer = response_text.strip()

    if not final_answer:
        penalty += 0.4
        issues.append("empty_final_answer")

    return min(1.0, round(penalty, 4)), {"issues": issues, "final_answer": final_answer}


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block, or return stripped text if unfenced."""
    matches = _PYTHON_CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def verify_python_unit_tests(
    candidate_code: str,
    test_code: str,
    *,
    timeout_sec: float = 3.0,
) -> Dict[str, Any]:
    """Run candidate Python code + unit-test assertions in an isolated subprocess."""
    script = f"{candidate_code}\n\n# --- VERIFIER TESTS ---\n{test_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        passed = proc.returncode == 0
        return {
            "passed": passed,
            "r_correctness": 1.0 if passed else 0.0,
            "returncode": proc.returncode,
            "timed_out": False,
            "stderr": proc.stderr[-400:],
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "r_correctness": 0.0,
            "returncode": -1,
            "timed_out": True,
            "stderr": f"Execution exceeded {timeout_sec}s timeout",
        }
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


_JSON_TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}


def verify_json_tool_schema(
    raw_output: str,
    schema: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify strict JSON & tool-call schema conformance (no external jsonschema dependency).

    Supports ``type``, ``required``, ``properties`` (nested recursively), ``enum``,
    and ``additionalProperties: False``.
    """
    text = raw_output.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"passed": False, "r_correctness": 0.0, "errors": [f"json_decode_error: {exc.msg}"]}

    errors: List[str] = []

    def _check(val: Any, sch: Mapping[str, Any], path: str) -> None:
        expected_type = sch.get("type")
        if expected_type is not None:
            py_type = _JSON_TYPE_MAP.get(expected_type)
            if py_type is not None:
                if expected_type in ("integer", "number") and isinstance(val, bool):
                    errors.append(f"{path}: expected {expected_type}, got boolean")
                    return
                if not isinstance(val, py_type):
                    errors.append(f"{path}: expected {expected_type}, got {type(val).__name__}")
                    return
        if "enum" in sch and val not in sch["enum"]:
            errors.append(f"{path}: value {val!r} not in enum {sch['enum']!r}")
        if isinstance(val, dict):
            for req_key in sch.get("required", ()):
                if req_key not in val:
                    errors.append(f"{path}: missing required key '{req_key}'")
            props = sch.get("properties", {})
            if sch.get("additionalProperties") is False:
                extra = set(val.keys()) - set(props.keys())
                if extra:
                    errors.append(f"{path}: unexpected additional properties {sorted(extra)}")
            for k, sub_schema in props.items():
                if k in val:
                    _check(val[k], sub_schema, f"{path}.{k}")
        elif isinstance(val, list) and "items" in sch:
            for idx, item in enumerate(val):
                _check(item, sch["items"], f"{path}[{idx}]")

    _check(parsed, schema, "$")
    passed = len(errors) == 0
    return {"passed": passed, "r_correctness": 1.0 if passed else 0.0, "errors": errors, "parsed": parsed}


def grade_rlvr_rollout(
    task: Mapping[str, Any],
    response_text: str,
    num_tokens: int,
    *,
    target_budget: int = 8192,
    lambda_len: float = 1e-4,
    lambda_format: float = 0.25,
) -> Dict[str, Any]:
    """Grade one rollout against a verifiable Python or JSON/tool-schema task."""
    fmt_pen, diag = evaluate_format_penalty(response_text, require_think_tags=False)
    final_ans = str(diag.get("final_answer", response_text))
    verifier_type = str(task.get("verifier", "python"))

    if verifier_type == "python":
        code = extract_python_code(final_ans)
        v_res = verify_python_unit_tests(code, str(task.get("test_code", "assert True")))
    elif verifier_type == "json_schema":
        v_res = verify_json_tool_schema(final_ans, task.get("schema", {}))
    else:
        v_res = {"passed": False, "r_correctness": 0.0}

    r_corr = float(v_res.get("r_correctness", 0.0))
    reward = compute_length_efficiency_reward(
        r_corr,
        tokens=num_tokens,
        target_budget=target_budget,
        lambda_len=lambda_len,
        lambda_format=lambda_format,
        format_penalty=fmt_pen,
    )
    return {
        "reward": reward,
        "r_correctness": r_corr,
        "format_penalty": fmt_pen,
        "tokens": num_tokens,
        "passed": bool(v_res.get("passed", False)),
    }


def load_verifiable_rlvr_tasks(
    *,
    tasks_file: Optional[Path] = None,
    hf_token: Optional[str] = None,
    max_hf_tasks: int = 512,
) -> List[Dict[str, Any]]:
    """Load verifiable RLVR tasks from staged JSONL, HuggingFace MBPP/CodeContests, or built-ins."""
    tasks: List[Dict[str, Any]] = []
    if tasks_file is not None:
        if not tasks_file.exists():
            raise FileNotFoundError(f"RLVR --tasks-file not found: {tasks_file}")
        for raw in tasks_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec, Mapping) and rec.get("prompt"):
                tasks.append(dict(rec))
        if tasks:
            return tasks

    # Attempt to stream verified public Python unit-test problems (google-research-datasets/mbpp)
    try:
        from datasets import load_dataset

        kwargs: Dict[str, Any] = {"split": "train", "streaming": True}
        if hf_token:
            kwargs["token"] = hf_token
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", **kwargs)
        for idx, row in enumerate(ds):
            if idx >= max_hf_tasks:
                break
            prompt = str(row.get("prompt") or row.get("text") or "").strip()
            tests = row.get("test_list") or []
            if prompt and isinstance(tests, list) and tests:
                tasks.append(
                    {
                        "task_id": f"mbpp_{row.get('task_id', idx)}",
                        "verifier": "python",
                        "prompt": f"{prompt}\n\nProvide your solution inside a ```python``` block.",
                        "test_code": "\n".join(str(t) for t in tests),
                    }
                )
    except Exception:
        pass

    # Always mix in built-in Python + strict JSON/tool-schema verifiers
    tasks.extend(dict(t) for t in _BUILTIN_VERIFIABLE_TASKS)
    return tasks


# ---------------------------------------------------------------------------
# GRPO / DAPO Advantage & Clipped Surrogate Math
# ---------------------------------------------------------------------------
def compute_grpo_dapo_advantages(
    group_rewards: Any,
    *,
    dynamic_sampling: bool = True,
    eps: float = 1e-8,
) -> Tuple[Any, bool]:
    """Compute group-relative advantages; optionally flag zero-variance groups (DAPO)."""
    if np is None:
        vals = [float(x) for x in group_rewards]
        mean = sum(vals) / max(1, len(vals))
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        std = math.sqrt(var)
        if dynamic_sampling and std < 1e-7:
            return [0.0 for _ in vals], True
        return [(v - mean) / (std + eps) for v in vals], False
    rewards = np.asarray(group_rewards, dtype=np.float64)
    std = float(np.std(rewards))
    if dynamic_sampling and std < 1e-7:
        return np.zeros_like(rewards), True
    mean = float(np.mean(rewards))
    advantages = (rewards - mean) / (std + eps)
    return advantages, False


def compute_dapo_surrogate_loss_and_dlogp(
    new_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    advantages: Any,
    *,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.01,
) -> Tuple[float, Any, float]:
    """Compute DAPO asymmetric clipped policy loss + KL penalty and exact d(loss)/d(new_logp)."""
    if np is None:
        raise RuntimeError("numpy is required for compute_dapo_surrogate_loss_and_dlogp")
    n = float(new_logp.shape[0])
    log_ratio = np.clip(new_logp - old_logp, -10.0, 10.0)
    ratio = np.exp(log_ratio)
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    use_unclipped = surr1 <= surr2
    policy_obj = np.where(use_unclipped, surr1, surr2)

    delta_ref = np.clip(ref_logp - new_logp, -10.0, 10.0)
    kl_term = np.exp(delta_ref) - delta_ref - 1.0

    loss = float(-np.mean(policy_obj) + kl_beta * np.mean(kl_term))

    d_policy = np.where(use_unclipped, -ratio * advantages, 0.0) / n
    d_kl = kl_beta * (1.0 - np.exp(delta_ref)) / n
    grad_new_logp = d_policy + d_kl
    clip_fraction = float(np.mean(~use_unclipped))
    return loss, grad_new_logp, clip_fraction


def run_synthetic_rlvr_smoke_test(
    *,
    steps: int = 20,
    group_size: int = 8,
    hidden_dim: int = 16,
    vocab_size: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a synthetic forward/backward GRPO/DAPO RLVR smoke test locally."""
    if np is None:
        raise RuntimeError("numpy is required for --local-smoke")
    rng = np.random.default_rng(seed)
    actor = SyntheticRecurrentConsumer(
        hidden_dim=hidden_dim,
        hc_streams=DS41_ARCH.hc_streams,
        num_experts=8,
        vocab_size=vocab_size,
        lora_rank=4,
        router_rank=2,
        max_depth=3,
        seed=seed,
    )
    prompt_state = rng.standard_normal((1, DS41_ARCH.hc_streams, hidden_dim))
    group_states = np.repeat(prompt_state, group_size, axis=0)

    ref_logits_full, _ = actor.forward_with_cache(group_states, depth=2)
    ref_log_probs_full = ref_logits_full - np.max(ref_logits_full, axis=-1, keepdims=True)
    ref_log_probs_full -= np.log(np.sum(np.exp(ref_log_probs_full), axis=-1, keepdims=True))

    preferred_tokens = {0, 1}
    reward_history: List[float] = []
    grad_norms: List[float] = []
    skipped_zero_var = 0

    for _ in range(steps):
        logits, cache = actor.forward_with_cache(group_states, depth=2)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        probs = np.exp(log_probs)

        actions = np.array([rng.choice(vocab_size, p=probs[g]) for g in range(group_size)], dtype=np.int64)
        actions[0] = 0
        actions[-1] = vocab_size - 1

        rewards = np.empty(group_size, dtype=np.float64)
        for g in range(group_size):
            a = int(actions[g])
            if a in preferred_tokens:
                rewards[g] = compute_length_efficiency_reward(
                    1.0, tokens=6000, target_budget=8192, lambda_len=1e-4, format_penalty=0.0
                )
            else:
                rewards[g] = compute_length_efficiency_reward(
                    0.0, tokens=11000, target_budget=8192, lambda_len=1e-4, format_penalty=0.2
                )

        expected_preferred_prob = float(np.sum(probs[0, list(preferred_tokens)]))
        reward_history.append(expected_preferred_prob)

        advantages, skipped = compute_grpo_dapo_advantages(rewards, dynamic_sampling=True)
        if skipped:
            skipped_zero_var += 1
            continue

        rows = np.arange(group_size)
        new_logp = log_probs[rows, actions]
        old_logp = new_logp.copy()
        ref_logp = ref_log_probs_full[rows, actions]

        _, d_new_logp, _ = compute_dapo_surrogate_loss_and_dlogp(
            new_logp,
            old_logp,
            ref_logp,
            advantages,
            clip_eps_low=0.20,
            clip_eps_high=0.28,
            kl_beta=0.01,
        )

        d_logits = -d_new_logp[:, None] * probs
        d_logits[rows, actions] += d_new_logp

        grads = actor.backward_from_dlogits(d_logits, cache, router_aux_weight=0.01)
        gnorm = actor.apply_adamw(grads, lr=0.05, weight_decay=1e-4)
        grad_norms.append(gnorm)

    return {
        "steps": steps,
        "initial_preferred_prob": round(reward_history[0], 6),
        "final_preferred_prob": round(reward_history[-1], 6),
        "preferred_prob_increased": reward_history[-1] > reward_history[0],
        "skipped_zero_var_groups": skipped_zero_var,
        "all_grad_norms_finite": all(math.isfinite(g) and g > 0.0 for g in grad_norms),
    }


def estimate_rlvr_cost_and_vram(
    cfg: RLVRTrainConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget, Dict[str, Any]]:
    """Estimate Tier 2 RLVR GPU-hours, USD spend, and per-GPU VRAM."""
    adapter_cfg = cfg.validate()
    param_info = estimate_tier2_adapter_params(adapter_cfg, DS41_ARCH)

    # ~40 RLVR rollout+update steps/hr on 8x H200 (~22 steps/hr on 4x H200)
    steps_per_hour = 40.0 if cfg.num_gpus == 8 else 22.0
    if cfg.gpu_type == "B200":
        steps_per_hour *= 1.35
    wall_hours = max(0.5, round(cfg.max_steps / steps_per_hour, 3))

    estimate = estimate_job_cost(
        job_name="train_rlvr_tier2",
        tier=2,
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        wall_hours=wall_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
        storage_gb=100.0,
        storage_days=14.0,
    )
    vram = estimate_vram_budget(
        workload="rlvr_tier2",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        adapter_params_m=float(param_info["total_params_m"]),
        seq_len=cfg.seq_len,
        micro_batch_size=1,
        max_loop_depth=cfg.loop_depth,
        gradient_checkpointing=cfg.gradient_checkpointing,
        weights_dtype="fp8",
    )
    return estimate, vram, param_info


@app.function(
    image=rlvr_image,
    gpu="H200:8",
    cpu=64.0,
    memory=524288,  # 512 GiB host RAM for 196B Engram CPU offload + verifier subprocesses
    timeout=24 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def train_rlvr_remote(config_dict: Dict[str, Any], tier2_approved: bool = False) -> Dict[str, Any]:
    """Modal 4x–8x H200 GRPO/DAPO RLVR training loop (strictly gated on tier2_approved).

    Loads frozen DeepSeek-V4.1-Flash-1017 with quantized FP8+MXFP4 weights and Engram
    CPU offload, initializes actor + frozen SFT reference adapter, executes verifiable
    Python unit-test & JSON/tool-schema rollouts with length-efficiency reward shaping,
    applies DAPO asymmetric clipped policy updates + Schulman KL penalty, and exports
    resumable checkpoints + canonical ``vllm_loop`` / ``flare/packager`` adapters to
    ``/vol/checkpoints/<run_name>/adapter/``.
    """
    if not tier2_approved:
        raise PermissionError("Refusing Tier 2 RLVR execution without tier2_approved=True.")

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as grad_ckpt

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    run_name = str(config_dict.get("run_name") or "rlvr_tier2")
    max_steps = int(config_dict.get("max_steps", 1200))
    checkpoint_every = int(config_dict.get("checkpoint_every", 100))
    group_size = int(config_dict.get("group_size", 8))
    max_new_tokens = int(config_dict.get("max_new_tokens", 1024))
    lora_rank = int(config_dict.get("lora_rank", 96))
    lora_alpha = float(lora_rank * 2)
    router_lora_rank = int(config_dict.get("router_lora_rank", 48))
    loop_depth = int(config_dict.get("loop_depth", 2))
    lr = float(config_dict.get("learning_rate", 5e-6))
    clip_eps_low = float(config_dict.get("clip_eps_low", 0.20))
    clip_eps_high = float(config_dict.get("clip_eps_high", 0.28))
    kl_beta = float(config_dict.get("kl_beta", 0.01))
    dynamic_sampling = bool(config_dict.get("dynamic_sampling", True))
    target_budget = int(config_dict.get("target_budget", 8192))
    lambda_len = float(config_dict.get("lambda_len", 1e-4))
    lambda_format = float(config_dict.get("lambda_format", 0.25))
    temperature = float(config_dict.get("temperature", 1.0))
    use_grad_ckpt = bool(config_dict.get("gradient_checkpointing", True))
    seed = int(config_dict.get("seed", 42))
    init_adapter_path = config_dict.get("init_adapter_path")
    tasks_file = config_dict.get("tasks_file")

    torch.manual_seed(seed)
    py_rng = random.Random(seed)

    base_dir = Path(WEIGHTS_MOUNT_PATH) / "base" / BASE_MODEL_REVISION
    run_dir = Path(CHECKPOINTS_MOUNT_PATH) / run_name
    final_adapter_dir = run_dir / "adapter"
    run_dir.mkdir(parents=True, exist_ok=True)
    if not base_dir.exists():
        raise FileNotFoundError(f"Staged base weights missing at {base_dir}. Run modal/volume_stage.py first.")

    tasks = load_verifiable_rlvr_tasks(
        tasks_file=Path(tasks_file) if tasks_file else None,
        hf_token=os.environ.get(HF_TOKEN_ENV_VAR),
    )

    num_devices = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    devices = [f"cuda:{i}" for i in range(num_devices)] if torch.cuda.is_available() else ["cpu"]
    compute_dtype = torch.bfloat16

    # Direct JSON config + Rust tokenizers + native DeepSeek-V4.1 model (NEVER calls AutoConfig!)
    model_cfg = load_dsv41_config(base_dir)
    tokenizer = load_dsv41_tokenizer(base_dir, config=model_cfg)
    hidden_size = int(model_cfg.hidden_size)
    raw_index = RawSafetensorsIndex(base_dir, max_cached_shards=2)
    engram_bank = SafetensorsEngramBank(
        base_dir,
        model_cfg,
        index=raw_index,
        token_map_cache_path=run_dir / "engram_token_map.u32",
    )

    num_layers = int(model_cfg.num_hidden_layers)
    layers: Dict[int, Any] = {}
    layer_device: Dict[int, str] = {}
    for l_idx in range(num_layers):
        dev = devices[(l_idx * len(devices)) // max(1, num_layers)]
        layer_device[l_idx] = dev
        layer_mod, _ = load_dsv41_layer_torch(
            raw_index,
            l_idx,
            model_cfg,
            device=dev,
            dtype=compute_dtype,
        )
        layers[l_idx] = layer_mod
        for p in layer_mod.parameters():
            p.requires_grad_(False)

    embed_tokens = build_dsv41_embed_torch(raw_index, device=devices[0], dtype=compute_dtype)
    head_device = devices[-1]
    final_norm_w, lm_head = build_dsv41_head_norm_torch(raw_index, device=head_device, dtype=compute_dtype)
    # Release full shard LRU byte buffers while keeping lightweight header metadata for Engram os.pread
    raw_index.close()

    consumer_start = min(DS41_ARCH.consumer_start, num_layers - 1)
    consumer_end = min(DS41_ARCH.consumer_end, num_layers - 1)

    controller = build_torch_loop_adapter_suite(
        layers=layers,
        layer_device_map=layer_device,
        hidden_size=hidden_size,
        n_streams=model_cfg.hc_mult,
        num_routed_experts=model_cfg.n_routed_experts,
        core_start=DS41_ARCH.loop_core_start,
        core_end=min(DS41_ARCH.loop_core_end, consumer_end),
        coda_start=DS41_ARCH.coda_start,
        coda_end=consumer_end,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        max_depth=max(3, loop_depth),
        pass_conditioned_core=True,
        pass_conditioned_router=router_lora_rank > 0,
        router_lora_rank=router_lora_rank,
        router_lora_alpha=float(router_lora_rank),
        pass_step_embeddings=True,
        dtype=compute_dtype,
    )

    if init_adapter_path:
        init_dir = Path(str(init_adapter_path))
        if not init_dir.exists():
            raise FileNotFoundError(f"RLVR --init-adapter-path not found: {init_dir}")
        controller.load_from_adapter_dir(init_dir)

    # Frozen SFT reference snapshot for Schulman KL penalty
    ref_state_cpu = {k: v.detach().cpu().clone() for k, v in controller.state_dict().items()}

    trainable_params = [p for p in controller.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    existing_ckpts = sorted(p for p in run_dir.glob("step_*") if p.is_dir())
    if existing_ckpts:
        latest = existing_ckpts[-1]
        state_pt = latest / "trainer_state.pt"
        if state_pt.exists():
            st = torch.load(str(state_pt), map_location="cpu", weights_only=False)
            if "controller" in st:
                controller.load_state_dict(st["controller"], strict=False)
            if "optimizer" in st:
                optimizer.load_state_dict(st["optimizer"])
            start_step = int(st.get("step", 0))

    def _run_layers(
        h_in: torch.Tensor,
        pre_in: torch.Tensor,
        skv_in: torch.Tensor,
        ik_in: torch.Tensor,
        sel_in: torch.Tensor,
        cand_in: torch.Tensor,
        start_l: int,
        end_l: int,
        *,
        hashes_np: Optional[Any] = None,
        ckpt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, pre, skv, ik, sel, cand = h_in, pre_in, skv_in, ik_in, sel_in, cand_in
        for l_idx in range(start_l, end_l + 1):
            dev = layer_device[l_idx]
            h = h.to(device=dev, dtype=compute_dtype)
            pre = pre.to(device=dev, dtype=torch.float32)
            skv = skv.to(device=dev, dtype=compute_dtype)
            ik = ik.to(device=dev, dtype=compute_dtype)
            sel = sel.to(device=dev, dtype=torch.int32)
            cand = cand.to(device=dev, dtype=torch.uint8)
            eng_rows = None
            if (
                hashes_np is not None
                and l_idx in model_cfg.engram_layer_ids
                and engram_bank.has_layer_table(l_idx)
            ):
                eng_rows = engram_bank.gather_torch(l_idx, hashes_np, device=dev, dtype=compute_dtype)

            layer_mod = layers[l_idx]
            captured_core = bool(controller.active_core)
            captured_coda = bool(controller.active_coda)
            captured_pass = int(controller.active_pass_idx)

            def _call(
                x_h: torch.Tensor,
                x_pre: torch.Tensor,
                x_skv: torch.Tensor,
                x_ik: torch.Tensor,
                x_sel: torch.Tensor,
                x_cand: torch.Tensor,
                _mod: Any = layer_mod,
                _eng: Any = eng_rows,
                _core: bool = captured_core,
                _coda: bool = captured_coda,
                _pass: int = captured_pass,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                controller.set_mode(core=_core, coda=_coda, pass_idx=_pass)
                return _mod(x_h, x_pre, x_skv, x_ik, x_sel, x_cand, engram_rows=_eng, select_index=True)

            if ckpt and h.requires_grad:
                h, pre, skv, ik, sel, cand = grad_ckpt(
                    _call, h, pre, skv, ik, sel, cand, use_reentrant=False
                )
            else:
                h, pre, skv, ik, sel, cand = _call(h, pre, skv, ik, sel, cand)
        return h, pre, skv, ik, sel, cand

    def _forward_looped_logits(input_ids: torch.Tensor, *, depth: int, with_grad: bool) -> torch.Tensor:
        hashes_np = engram_bank.hashes(input_ids)
        with torch.no_grad():
            emb = embed_tokens(input_ids.to(device=devices[0])).to(dtype=compute_dtype)
            h0, pre0 = dsv41_init_streams_torch(emb, hc_mult=model_cfg.hc_mult)
            skv0, ik0, sel0, cand0 = dsv41_empty_kv_state_torch(
                int(input_ids.shape[0]),
                int(input_ids.shape[1]),
                model_cfg,
                device=devices[0],
                dtype=compute_dtype,
            )
            controller.set_mode(core=False, coda=False, pass_idx=0)
            anchor_h, anchor_pre, skv_a, ik_a, sel_a, cand_a = _run_layers(
                h0,
                pre0,
                skv0,
                ik0,
                sel0,
                cand0,
                0,
                min(DS41_ARCH.loop_core_start - 1, consumer_end),
                hashes_np=hashes_np,
                ckpt=False,
            )
        anchor_h = anchor_h.detach()
        anchor_pre = anchor_pre.detach()
        h = anchor_h.clone().requires_grad_(with_grad)

        controller.set_mode(core=True, coda=False, pass_idx=0)
        h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layers(
            h,
            anchor_pre,
            skv_a,
            ik_a,
            sel_a,
            cand_a,
            DS41_ARCH.loop_core_start,
            min(DS41_ARCH.loop_core_end, consumer_end),
            ckpt=with_grad and use_grad_ckpt,
        )
        for p in range(1, depth):
            h = controller.entry_gate(anchor_h.to(h.device), h, pass_idx=p)
            controller.set_mode(core=True, coda=False, pass_idx=p)
            h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layers(
                h,
                anchor_pre,
                skv_a,
                ik_a,
                sel_a,
                cand_a,
                DS41_ARCH.loop_core_start,
                min(DS41_ARCH.loop_core_end, consumer_end),
                ckpt=with_grad and use_grad_ckpt,
            )
        controller.set_mode(core=False, coda=True, pass_idx=0)
        h, pre_curr, _, _, _, _ = _run_layers(
            h,
            pre_curr,
            skv_p,
            ik_p,
            sel_p,
            cand_p,
            DS41_ARCH.coda_start,
            consumer_end,
            ckpt=with_grad and use_grad_ckpt,
        )
        h_head = h.to(device=head_device, dtype=compute_dtype)
        pre_head = pre_curr.to(device=head_device, dtype=torch.float32)
        h_collapsed = dsv41_final_collapse_torch(h_head, pre_head, final_norm_w, eps=model_cfg.rms_norm_eps)
        return lm_head(h_collapsed)

    def _sequence_completion_logp(full_ids: torch.Tensor, prompt_len: int, *, with_grad: bool) -> torch.Tensor:
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            logits = _forward_looped_logits(full_ids, depth=loop_depth, with_grad=with_grad)
            comp_logits = logits[0, prompt_len - 1 : -1].float()
            comp_targets = full_ids[0, prompt_len:].to(device=comp_logits.device, dtype=torch.long)
            log_probs = F.log_softmax(comp_logits, dim=-1)
            tok_lp = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
            return tok_lp.mean()

    def _sample_rollout(prompt_ids: torch.Tensor) -> Tuple[torch.Tensor, float]:
        cur = prompt_ids.clone()
        eos_id = tokenizer.eos_token_id
        sum_lp = 0.0
        gen_count = 0
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = _forward_looped_logits(cur, depth=loop_depth, with_grad=False)
                next_logits = logits[0, -1].float() / max(1e-5, temperature)
                log_p = F.log_softmax(next_logits, dim=-1)
                probs = log_p.exp()
                next_tok = torch.multinomial(probs, num_samples=1)
                sum_lp += float(log_p[next_tok].item())
                gen_count += 1
                cur = torch.cat([cur, next_tok.view(1, 1).to(cur.device)], dim=1)
                if eos_id is not None and int(next_tok.item()) == int(eos_id):
                    break
        return cur, sum_lp / max(1, gen_count)

    reward_history: List[float] = []
    pass_rate_history: List[float] = []
    skipped_groups = 0
    checkpoints_written: List[str] = []
    adapter_id = f"ds41-{run_name}"

    try:
        for step in range(start_step, max_steps):
            step_t0 = time.perf_counter()
            task = tasks[(step + py_rng.randint(0, len(tasks) - 1)) % len(tasks)]
            prompt_ids = tokenizer(task["prompt"], return_tensors="pt", truncation=True, max_length=2048)["input_ids"]
            prompt_len = int(prompt_ids.shape[1])

            controller.eval()
            rollouts: List[Tuple[torch.Tensor, float, Dict[str, Any]]] = []
            for _g in range(group_size):
                full_ids, old_lp = _sample_rollout(prompt_ids)
                comp_ids = full_ids[0, prompt_len:]
                resp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                grade = grade_rlvr_rollout(
                    task,
                    resp_text,
                    num_tokens=int(comp_ids.numel()),
                    target_budget=target_budget,
                    lambda_len=lambda_len,
                    lambda_format=lambda_format,
                )
                rollouts.append((full_ids, old_lp, grade))

            rewards_list = [r[2]["reward"] for r in rollouts]
            reward_history.append(sum(rewards_list) / len(rewards_list))
            pass_rate_history.append(sum(1.0 for r in rollouts if r[2]["passed"]) / len(rollouts))

            advs, skipped = compute_grpo_dapo_advantages(rewards_list, dynamic_sampling=dynamic_sampling)
            if skipped:
                skipped_groups += 1
                step_s = max(1e-6, time.perf_counter() - step_t0)
                print(
                    f"[rlvr] step={step + 1}/{max_steps} reward={reward_history[-1]:.4f} "
                    f"pass_rate={pass_rate_history[-1]:.2%} step_s={step_s:.2f}s status=skipped_zero_var",
                    flush=True,
                )
                continue

            # Compute frozen SFT reference logprobs by temporarily swapping ref weights
            actor_snapshot = {k: v.detach().cpu().clone() for k, v in controller.state_dict().items()}
            controller.load_state_dict(ref_state_cpu, strict=False)
            ref_lps: List[float] = []
            with torch.no_grad():
                for full_ids, _, _ in rollouts:
                    ref_lps.append(float(_sequence_completion_logp(full_ids, prompt_len, with_grad=False).item()))
            controller.load_state_dict(actor_snapshot, strict=False)

            # Active actor DAPO asymmetric clipped surrogate update + Schulman KL
            controller.train()
            optimizer.zero_grad(set_to_none=True)
            for g_idx, (full_ids, old_lp_val, _) in enumerate(rollouts):
                adv_val = float(advs[g_idx])
                if abs(adv_val) < 1e-8 and kl_beta == 0.0:
                    continue
                new_lp = _sequence_completion_logp(full_ids, prompt_len, with_grad=True)
                old_lp_t = torch.tensor(old_lp_val, device=new_lp.device, dtype=torch.float32)
                ref_lp_t = torch.tensor(ref_lps[g_idx], device=new_lp.device, dtype=torch.float32)
                adv_t = torch.tensor(adv_val, device=new_lp.device, dtype=torch.float32)

                log_ratio = torch.clamp(new_lp - old_lp_t, -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)
                policy_obj = torch.minimum(ratio * adv_t, clipped * adv_t)

                delta_ref = torch.clamp(ref_lp_t - new_lp, -10.0, 10.0)
                kl_term = torch.exp(delta_ref) - delta_ref - 1.0
                aux_loss = controller.pop_router_aux_loss(str(new_lp.device))

                loss_g = (-policy_obj + kl_beta * kl_term + 0.01 * aux_loss) / float(group_size)
                loss_g.backward()

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_s = max(1e-6, time.perf_counter() - step_t0)
            print(
                f"[rlvr] step={step + 1}/{max_steps} reward={reward_history[-1]:.4f} "
                f"pass_rate={pass_rate_history[-1]:.2%} step_s={step_s:.2f}s skipped={skipped_groups}",
                flush=True,
            )

            if checkpoint_every > 0 and ((step + 1) % checkpoint_every == 0):
                step_dir = run_dir / f"step_{step + 1:06d}"
                step_dir.mkdir(parents=True, exist_ok=True)
                controller.export_checkpoint(
                    step_dir / "adapter",
                    adapter_id=f"{adapter_id}-step{step + 1}",
                    default_loop_depth=loop_depth,
                    extra_metadata={
                        "step": step + 1,
                        "mean_reward": reward_history[-1],
                        "pass_rate": pass_rate_history[-1],
                    },
                )
                torch.save(
                    {
                        "step": step + 1,
                        "controller": {k: v.detach().cpu() for k, v in controller.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                    },
                    str(step_dir / "trainer_state.pt"),
                )
                checkpoints_volume.commit()
                checkpoints_written.append(str(step_dir))

        export_report = controller.export_checkpoint(
            final_adapter_dir,
            adapter_id=adapter_id,
            default_loop_depth=loop_depth,
            extra_metadata={
                "steps_completed": max_steps,
                "mean_reward_final": round(reward_history[-1], 6) if reward_history else None,
                "mean_pass_rate": round(sum(pass_rate_history) / max(1, len(pass_rate_history)), 4),
            },
        )
        metrics: Dict[str, Any] = {
            "status": "ok",
            "tier": 2,
            "run_name": run_name,
            "adapter_id": adapter_id,
            "adapter_dir": str(final_adapter_dir),
            "steps_completed": max_steps,
            "resumed_from_step": start_step,
            "skipped_zero_var_groups": skipped_groups,
            "mean_reward_initial": round(reward_history[0], 6) if reward_history else None,
            "mean_reward_final": round(reward_history[-1], 6) if reward_history else None,
            "checkpoints_written": checkpoints_written,
            "export_report": export_report,
            "eval_command": (
                f"DS41_ALLOW_PAID_MODAL=1 modal run modal/eval_runner.py "
                f"--profile vllm_loop --loop-depth {loop_depth} --adapter-path {final_adapter_dir} --gpu B200"
            ),
        }
        assert_no_secrets(metrics, context="rlvr_metrics")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        checkpoints_volume.commit()
        return metrics
    finally:
        controller.remove_hooks()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 2 GRPO/DAPO RLVR trainer with unit-test, JSON/tool, and length-efficiency rewards."
    )
    parser.add_argument("--run-name", default="rlvr_tier2")
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=8, choices=(4, 8))
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=96)
    parser.add_argument("--target-budget", type=int, default=8192)
    parser.add_argument("--lambda-len", type=float, default=1e-4)
    parser.add_argument("--lambda-format", type=float, default=0.25)
    parser.add_argument("--init-adapter-path", default=None, help="Initial SFT adapter dir (e.g. /vol/checkpoints/sft_tier2/adapter).")
    parser.add_argument("--tasks-file", default=None, help="Optional JSONL file of verifiable Python/JSON RLVR tasks.")
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument(
        "--tier2-approved",
        action="store_true",
        help="Required explicit Gate 1 approval flag before launching Tier 2 RLVR training.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    cfg = RLVRTrainConfig(
        run_name=args.run_name,
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        max_steps=args.max_steps,
        checkpoint_every=args.checkpoint_every,
        group_size=args.group_size,
        lora_rank=args.lora_rank,
        target_budget=args.target_budget,
        lambda_len=args.lambda_len,
        lambda_format=args.lambda_format,
        init_adapter_path=args.init_adapter_path,
        tasks_file=args.tasks_file,
    )
    estimate, vram, param_info = estimate_rlvr_cost_and_vram(
        cfg,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(
        estimate,
        tier2_approved=args.tier2_approved,
        dry_run=args.dry_run or args.local_smoke,
    )
    enforce_vram_budget(vram)

    export_adapter_path = f"{CHECKPOINTS_MOUNT_PATH}/{cfg.run_name}/adapter"
    payload: Dict[str, Any] = {
        "app": app.name,
        "run_name": cfg.run_name,
        "export_adapter_path": export_adapter_path,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "tier2_approved": args.tier2_approved,
        "dry_run": args.dry_run,
        "config": asdict(cfg),
        "adapter_params": param_info,
        "reward_formula": "R = R_correctness - lambda_len * max(0, tokens - target_budget) - lambda_format * format_penalty",
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
    }
    assert_no_secrets(payload, context="train_rlvr_plan")

    if args.local_smoke:
        smoke_steps = min(args.max_steps, 25)
        smoke = run_synthetic_rlvr_smoke_test(steps=smoke_steps, group_size=cfg.group_size)
        payload["local_smoke"] = smoke
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_preflight_banner(estimate, vram, dry_run=True, max_steps=args.max_steps))
            print(
                f"Local Tier 2 RLVR GRPO/DAPO smoke ({smoke_steps} steps): "
                f"P(concise_correct) {smoke['initial_preferred_prob']:.4f} -> "
                f"{smoke['final_preferred_prob']:.4f}"
            )
        return 0 if smoke["preferred_prob_increased"] and smoke["all_grad_norms_finite"] else 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=args.max_steps))
        print(
            f"  RLVR Algorithm    : GRPO/DAPO (G={cfg.group_size}, clip=[{cfg.clip_eps_low}, {cfg.clip_eps_high}], "
            f"dynamic_sampling={cfg.dynamic_sampling})"
        )
        print(
            f"  Reward Formula    : R = R_correctness - {cfg.lambda_len}*max(0, tok-{cfg.target_budget}) "
            f"- {cfg.lambda_format}*format_penalty"
        )
        print(f"  Export Adapter Dir: {export_adapter_path} (vllm_loop + flare/packager compatible)")
        print(f"  Tier 2 Gate Flag  : --tier2-approved={args.tier2_approved}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"approval and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    gpu_spec = f"{cfg.gpu_type}:{cfg.num_gpus}"
    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        remote_fn = train_rlvr_remote.with_options(gpu=gpu_spec)
        res = remote_fn.remote(asdict(cfg), tier2_approved=args.tier2_approved)
    print(json.dumps(res, indent=2))
    return 0


@app.local_entrypoint()
def modal_entrypoint(
    run_name: str = "rlvr_tier2",
    gpu: str = "H200",
    num_gpus: int = 8,
    max_steps: int = 1200,
    checkpoint_every: int = 100,
    group_size: int = 8,
    lora_rank: int = 96,
    target_budget: int = 8192,
    lambda_len: float = 1e-4,
    lambda_format: float = 0.25,
    init_adapter_path: str = "",
    tasks_file: str = "",
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    tier2_approved: bool = False,
    dry_run: bool = False,
    local_smoke: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/train_rlvr.py ...`)."""
    argv: List[str] = [
        "--run-name",
        run_name,
        "--gpu",
        gpu,
        "--num-gpus",
        str(num_gpus),
        "--max-steps",
        str(max_steps),
        "--checkpoint-every",
        str(checkpoint_every),
        "--group-size",
        str(group_size),
        "--lora-rank",
        str(lora_rank),
        "--target-budget",
        str(target_budget),
        "--lambda-len",
        str(lambda_len),
        "--lambda-format",
        str(lambda_format),
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if init_adapter_path:
        argv.extend(["--init-adapter-path", init_adapter_path])
    if tasks_file:
        argv.extend(["--tasks-file", tasks_file])
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
    if tier2_approved:
        argv.append("--tier2-approved")
    if dry_run:
        argv.append("--dry-run")
    if local_smoke:
        argv.append("--local-smoke")
    if json_output:
        argv.append("--json")
    rc = main(argv, in_modal_run=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
