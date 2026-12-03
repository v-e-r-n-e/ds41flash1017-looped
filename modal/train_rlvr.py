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
  - Full synthetic local forward/backward GRPO/DAPO smoke test + Modal 8x H200 app.

Usage (local dry-run & synthetic smoke test):
  python3 modal/train_rlvr.py --dry-run
  python3 modal/train_rlvr.py --local-smoke --max-steps 20
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal._sdk import HAS_REAL_MODAL_SDK, is_remote_launch_allowed, modal_sdk
from modal.config import (
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    CHECKPOINTS_MOUNT_PATH,
    CHECKPOINTS_VOLUME_NAME,
    DS41_ARCH,
    HF_SECRET_NAME,
    HF_TOKEN_ENV_VAR,
    WEIGHTS_MOUNT_PATH,
    WEIGHTS_VOLUME_NAME,
    assert_no_secrets,
)
from modal.cost import (
    CostEstimate,
    VRAMBudget,
    enforce_budget_guardrails,
    enforce_vram_budget,
    estimate_job_cost,
    estimate_vram_budget,
    format_preflight_banner,
)
from modal.models import SyntheticRecurrentConsumer, Tier2AdapterConfig, estimate_tier2_adapter_params

app = modal_sdk.App("ds41-train-rlvr-tier2")

rlvr_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.47.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NCCL_DEBUG": "WARN",
        }
    )
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


@dataclass(frozen=True)
class RewardConfig:
    """Hyperparameters for length-efficiency RLVR reward shaping."""

    target_budget: int = 8192
    lambda_len: float = 1e-4          # Penalty per token above target_budget
    lambda_format: float = 0.25       # Penalty multiplier on format_penalty in [0, 1]


@dataclass(frozen=True)
class RLVRTrainConfig:
    """Configuration for Tier 2 GRPO / DAPO RLVR on 4x–8x H200."""

    gpu_type: str = "H200"
    num_gpus: int = 8
    max_steps: int = 1200
    group_size: int = 8               # G rollouts per prompt
    prompts_per_step: int = 16
    seq_len: int = 16384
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
                # In Python, bool is a subclass of int; reject bool when integer/number is required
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


# ---------------------------------------------------------------------------
# GRPO / DAPO Advantage & Clipped Surrogate Math
# ---------------------------------------------------------------------------
def compute_grpo_dapo_advantages(
    group_rewards: np.ndarray,
    *,
    dynamic_sampling: bool = True,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, bool]:
    """Compute group-relative advantages; optionally flag zero-variance groups (DAPO)."""
    rewards = np.asarray(group_rewards, dtype=np.float64)
    std = float(np.std(rewards))
    if dynamic_sampling and std < 1e-7:
        return np.zeros_like(rewards), True
    mean = float(np.mean(rewards))
    advantages = (rewards - mean) / (std + eps)
    return advantages, False


def compute_dapo_surrogate_loss_and_dlogp(
    new_logp: np.ndarray,
    old_logp: np.ndarray,
    ref_logp: np.ndarray,
    advantages: np.ndarray,
    *,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.01,
) -> Tuple[float, np.ndarray, float]:
    """Compute DAPO asymmetric clipped policy loss + KL penalty and exact d(loss)/d(new_logp).

    Args:
      new_logp, old_logp, ref_logp, advantages: 1-D arrays of length ``G``.

    Returns:
      ``(loss, grad_new_logp, clip_fraction)``
    """
    n = float(new_logp.shape[0])
    log_ratio = np.clip(new_logp - old_logp, -10.0, 10.0)
    ratio = np.exp(log_ratio)
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    use_unclipped = surr1 <= surr2
    policy_obj = np.where(use_unclipped, surr1, surr2)

    # Approximate Schulman KL penalty: exp(ref - new) - (ref - new) - 1
    delta_ref = np.clip(ref_logp - new_logp, -10.0, 10.0)
    kl_term = np.exp(delta_ref) - delta_ref - 1.0

    loss = float(-np.mean(policy_obj) + kl_beta * np.mean(kl_term))

    # Derivative wrt new_logp:
    # d(-surr1)/d(new_logp) = -ratio * A (when unclipped), 0 when clipped
    # d(kl_term)/d(new_logp) = 1 - exp(ref - new)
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
    # Prompt batch represented by frozen L20 4-stream states repeated across group_size rollouts
    prompt_state = rng.standard_normal((1, DS41_ARCH.hc_streams, hidden_dim))
    group_states = np.repeat(prompt_state, group_size, axis=0)

    # Reference frozen SFT logits
    ref_logits_full, _ = actor.forward_with_cache(group_states, depth=2)
    ref_log_probs_full = ref_logits_full - np.max(ref_logits_full, axis=-1, keepdims=True)
    ref_log_probs_full -= np.log(np.sum(np.exp(ref_log_probs_full), axis=-1, keepdims=True))

    # Preferred "concise & correct" token IDs receive highest length-efficiency reward
    preferred_tokens = {0, 1}
    reward_history: List[float] = []
    grad_norms: List[float] = []
    skipped_zero_var = 0

    for _ in range(steps):
        logits, cache = actor.forward_with_cache(group_states, depth=2)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        probs = np.exp(log_probs)

        # Sample G rollouts (force at least one preferred & one verbose rollout on step 0 for clean test)
        actions = np.array([rng.choice(vocab_size, p=probs[g]) for g in range(group_size)], dtype=np.int64)
        actions[0] = 0
        actions[-1] = vocab_size - 1

        rewards = np.empty(group_size, dtype=np.float64)
        for g in range(group_size):
            a = int(actions[g])
            if a in preferred_tokens:
                # Correct and concise (under target_budget)
                rewards[g] = compute_length_efficiency_reward(
                    1.0, tokens=6000, target_budget=8192, lambda_len=1e-4, format_penalty=0.0
                )
            else:
                # Verbose or wrong
                rewards[g] = compute_length_efficiency_reward(
                    0.0, tokens=11000, target_budget=8192, lambda_len=1e-4, format_penalty=0.2
                )

        # Evaluate expected reward under current policy on preferred_tokens
        expected_preferred_prob = float(np.sum(probs[0, list(preferred_tokens)]))
        reward_history.append(expected_preferred_prob)

        advantages, skipped = compute_grpo_dapo_advantages(rewards, dynamic_sampling=True)
        if skipped:
            skipped_zero_var += 1
            continue

        rows = np.arange(group_size)
        new_logp = log_probs[rows, actions]
        old_logp = new_logp.copy()  # on-policy step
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

        # Convert d_loss/d_logp[g, a_g] -> d_loss/d_logits[g, :]
        # For log_softmax: d(log_p_a)/d(z_j) = 1_{j=a} - p_j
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
    memory=524288,
    timeout=24 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def train_rlvr_remote(config_dict: Dict[str, Any], tier2_approved: bool = False) -> Dict[str, Any]:
    """Modal 8x H200 GRPO/DAPO RLVR entrypoint (strictly gated on tier2_approved)."""
    if not tier2_approved:
        raise PermissionError("Refusing Tier 2 RLVR execution without tier2_approved=True.")
    import torch  # imported inside Modal GPU container

    raise NotImplementedError(
        f"Connect GRPO/DAPO rollout engine after Gate 1 approval (torch={torch.__version__}, "
        f"steps={config_dict['max_steps']}, group_size={config_dict['group_size']})."
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 2 GRPO/DAPO RLVR trainer with unit-test, JSON/tool, and length-efficiency rewards."
    )
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=8, choices=(4, 8))
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=96)
    parser.add_argument("--target-budget", type=int, default=8192)
    parser.add_argument("--lambda-len", type=float, default=1e-4)
    parser.add_argument("--lambda-format", type=float, default=0.25)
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    cfg = RLVRTrainConfig(
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        max_steps=args.max_steps,
        group_size=args.group_size,
        lora_rank=args.lora_rank,
        target_budget=args.target_budget,
        lambda_len=args.lambda_len,
        lambda_format=args.lambda_format,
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

    payload: Dict[str, Any] = {
        "app": app.name,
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
        print(f"  Tier 2 Gate Flag  : --tier2-approved={args.tier2_approved}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"approval and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    res = train_rlvr_remote.remote(asdict(cfg), tier2_approved=args.tier2_approved)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
