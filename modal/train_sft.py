"""Tier 2 scaled 4x–8x H200 PyTorch/FSDP SFT trainer (gated behind ``--tier2-approved``).

Trains a 300M–600M pass-conditioned recurrent-depth adapter over frozen
DeepSeek-V4.1-Flash-1017 consumer layers (``L21–L39``) reading precomputed
``L0–L20`` 4-stream states from Modal Volume ``dsv41-l20-cache``:
  - Pass-conditioned Core/Coda LoRA (``r=64–128``)
  - Pass-conditioned MoE router adaptation (pass-indexed router bias + LoRA in ``L24–L35``)
  - Randomized depth training ``T in {1, 2, 3}`` with pass-specific step embeddings
    and per-pass workspace entry gates
  - Enforced >=15% mixed replay schedule (general_instruct + tool-calling + JSON)

Usage (local dry-run & synthetic forward/backward smoke test):
  python3 modal/train_sft.py --dry-run
  python3 modal/train_sft.py --local-smoke --max-steps 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    L20_CACHE_MOUNT_PATH,
    L20_CACHE_VOLUME_NAME,
    MIN_MIXED_REPLAY_RATIO,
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
from modal.models import (
    SyntheticRecurrentConsumer,
    Tier2AdapterConfig,
    estimate_tier2_adapter_params,
    export_adapter_loop_json,
)

app = modal_sdk.App("ds41-train-sft-tier2")

sft_image = (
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
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


@dataclass(frozen=True)
class SFTTrainConfig:
    """Configuration for Tier 2 FSDP SFT over cached L20 states."""

    gpu_type: str = "H200"
    num_gpus: int = 4                 # 4x or 8x H200
    max_steps: int = 3500
    seq_len: int = 8192
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    lora_rank: int = 96               # 64..128 -> 307M..593M params
    router_lora_rank: int = 48
    replay_ratio: float = 0.15        # Enforced >= 0.15 mixed general_instruct replay
    depth_probs: Tuple[float, float, float] = (0.15, 0.50, 0.35)  # P(T=1), P(T=2), P(T=3)
    depth_loss_weights: Tuple[float, float, float] = (0.5, 1.0, 1.2)
    fsdp_sharding_strategy: str = "FULL_SHARD"
    gradient_checkpointing: bool = True
    seed: int = 42

    def validate(self) -> Tier2AdapterConfig:
        if self.num_gpus not in (4, 8):
            raise ValueError(f"Tier 2 SFT requires 4 or 8 GPUs (4x-8x H200/B200), got {self.num_gpus}")
        if self.replay_ratio < MIN_MIXED_REPLAY_RATIO - 1e-9:
            raise ValueError(
                f"replay_ratio ({self.replay_ratio:.2%}) must be >= {MIN_MIXED_REPLAY_RATIO:.0%} "
                "to protect non-coding instruction and tool-calling capabilities."
            )
        if self.replay_ratio > 0.50:
            raise ValueError(f"replay_ratio ({self.replay_ratio:.2%}) unexpectedly high (>50%).")
        if abs(sum(self.depth_probs) - 1.0) > 1e-4 or any(p <= 0.0 for p in self.depth_probs):
            raise ValueError(
                f"depth_probs for T in {{1,2,3}} must be positive and sum to 1.0, got {self.depth_probs}"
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


def sample_randomized_depth(
    rng: np.random.Generator,
    depth_probs: Tuple[float, float, float] = (0.15, 0.50, 0.35),
) -> int:
    """Sample recurrent depth T in {1, 2, 3}."""
    return int(rng.choice([1, 2, 3], p=list(depth_probs)))


def build_replay_mixed_batch_tags(
    batch_size: int,
    replay_ratio: float = 0.15,
    rng: Optional[np.random.Generator] = None,
) -> List[str]:
    """Construct a batch domain tag list guaranteeing >=15% mixed replay."""
    if replay_ratio < MIN_MIXED_REPLAY_RATIO - 1e-9:
        raise ValueError(f"replay_ratio must be >= {MIN_MIXED_REPLAY_RATIO}")
    n_replay = max(1, int(math.ceil(batch_size * replay_ratio))) if batch_size > 1 else 0
    n_primary = max(0, batch_size - n_replay)
    tags = ["primary_coding_math_swe"] * n_primary + ["mixed_replay_general_tool_json"] * n_replay
    if rng is not None:
        order = rng.permutation(len(tags))
        tags = [tags[int(i)] for i in order]
    return tags


def estimate_sft_cost_and_vram(
    cfg: SFTTrainConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget, Dict[str, Any]]:
    """Estimate Tier 2 SFT GPU-hours, USD spend, VRAM per GPU, and adapter parameter count."""
    adapter_cfg = cfg.validate()
    param_info = estimate_tier2_adapter_params(adapter_cfg, DS41_ARCH)

    # Throughput estimate: ~190 steps/hr on 4x H200 (~340 steps/hr on 8x H200) reading cached L20 states
    steps_per_hour = 190.0 if cfg.num_gpus == 4 else 340.0
    if cfg.gpu_type == "B200":
        steps_per_hour *= 1.35
    wall_hours = max(0.25, round(cfg.max_steps / steps_per_hour, 3))

    estimate = estimate_job_cost(
        job_name="train_sft_tier2",
        tier=2,
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        wall_hours=wall_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
        storage_gb=80.0,
        storage_days=14.0,
    )
    vram = estimate_vram_budget(
        workload="sft_tier2",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        adapter_params_m=float(param_info["total_params_m"]),
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        max_loop_depth=3,
        gradient_checkpointing=cfg.gradient_checkpointing,
        weights_dtype="fp8",
    )
    return estimate, vram, param_info


def run_synthetic_sft_smoke_test(
    *,
    steps: int = 24,
    batch_size: int = 20,
    hidden_dim: int = 16,
    vocab_size: int = 32,
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a synthetic forward/backward Tier 2 SFT smoke test locally.

    Verifies:
      - Bit-exact T=1 stock parity (`max_abs_diff == 0.0`)
      - Randomized depth T in {1, 2, 3} with distinct pass-conditioned Core LoRA,
        MoE router bias/LoRA, per-pass EntryGates, and step embeddings
      - Enforced >=15% mixed replay batch composition
      - Strictly finite gradients and decreasing loss on T=2 and T=3 passes.
    """
    rng = np.random.default_rng(seed)
    model = SyntheticRecurrentConsumer(
        hidden_dim=hidden_dim,
        hc_streams=DS41_ARCH.hc_streams,
        num_experts=8,
        vocab_size=vocab_size,
        lora_rank=4,
        router_rank=2,
        max_depth=3,
        seed=seed,
    )

    l20_states = rng.standard_normal((batch_size, DS41_ARCH.hc_streams, hidden_dim))
    # Verify bit-exact T=1 stock parity before training
    stock_logits = model.forward_stock(l20_states)
    t1_logits, _ = model.forward_with_cache(l20_states, depth=1)
    t1_parity_diff = float(np.max(np.abs(stock_logits - t1_logits)))

    # Construct synthetic teacher targets shifted from stock so adapters must learn
    target_w = rng.normal(0.0, 0.8 / math.sqrt(hidden_dim), size=(hidden_dim, vocab_size))
    collapsed = np.mean(l20_states, axis=1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        targets = np.argmax(collapsed @ target_w, axis=-1)

    depth_counts = {1: 0, 2: 0, 3: 0}
    depth_weights = {1: 0.5, 2: 1.0, 3: 1.2}
    replay_shares: List[float] = []
    grad_norms: List[float] = []

    def eval_loss(depth: int) -> Tuple[float, float]:
        logits, cache = model.forward_with_cache(l20_states, depth=depth)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        ce = float(-np.mean(log_probs[np.arange(batch_size), targets]))
        div = model.cross_pass_router_diversity(cache["router_probs_per_pass"])
        return ce, div

    init_t2_loss, _ = eval_loss(2)
    init_t3_loss, _ = eval_loss(3)

    # Guarantee all depths {1, 2, 3} appear at least once, then sample randomized depths
    forced_depths = [1, 2, 3]
    for step in range(steps):
        depth = forced_depths[step] if step < len(forced_depths) else sample_randomized_depth(rng)
        depth_counts[depth] += 1
        batch_tags = build_replay_mixed_batch_tags(batch_size, replay_ratio=replay_ratio, rng=rng)
        replay_shares.append(
            sum(1 for t in batch_tags if t.startswith("mixed_replay")) / float(batch_size)
        )

        logits, cache = model.forward_with_cache(l20_states, depth=depth)
        if depth == 1:
            continue

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        d_logits = probs.copy()
        d_logits[np.arange(batch_size), targets] -= 1.0
        d_logits *= depth_weights[depth] / float(batch_size)

        grads = model.backward_from_dlogits(d_logits, cache, router_aux_weight=0.02)
        gnorm = model.apply_adamw(grads, lr=0.04, weight_decay=1e-4)
        grad_norms.append(gnorm)

    final_t2_loss, final_t2_router_div = eval_loss(2)
    final_t3_loss, final_t3_router_div = eval_loss(3)

    # Re-verify T=1 remains bit-exact AFTER training updates to looped adapters!
    t1_logits_after, _ = model.forward_with_cache(l20_states, depth=1)
    t1_parity_after = float(np.max(np.abs(stock_logits - t1_logits_after)))

    # Confirm pass-2 router adaptation diverged from pass-1 router adaptation
    router_pass_diff = float(np.linalg.norm(model.router_bias[1] - model.router_bias[0]))
    core_pass_diff = float(np.linalg.norm(model.core_lora_b[1] - model.core_lora_b[0]))

    return {
        "steps": steps,
        "depth_counts": depth_counts,
        "min_replay_share": round(min(replay_shares), 4),
        "t1_parity_before": t1_parity_diff,
        "t1_parity_after": t1_parity_after,
        "initial_t2_loss": round(init_t2_loss, 6),
        "final_t2_loss": round(final_t2_loss, 6),
        "initial_t3_loss": round(init_t3_loss, 6),
        "final_t3_loss": round(final_t3_loss, 6),
        "t2_loss_decreased": final_t2_loss < init_t2_loss,
        "t3_loss_decreased": final_t3_loss < init_t3_loss,
        "router_pass_delta_norm": round(router_pass_diff, 6),
        "core_lora_pass_delta_norm": round(core_pass_diff, 6),
        "t2_router_diversity": final_t2_router_div,
        "t3_router_diversity": final_t3_router_div,
        "all_grad_norms_finite": all(math.isfinite(g) and g > 0.0 for g in grad_norms),
    }


@app.function(
    image=sft_image,
    gpu="H200:4",
    cpu=32.0,
    memory=262144,
    timeout=24 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def train_sft_remote(config_dict: Dict[str, Any], tier2_approved: bool = False) -> Dict[str, Any]:
    """Modal 4x–8x H200 FSDP SFT remote entrypoint (strictly gated on tier2_approved)."""
    if not tier2_approved:
        raise PermissionError("Refusing Tier 2 SFT execution without tier2_approved=True.")
    import torch  # imported inside Modal GPU container

    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Precomputed L20 cache missing at {cache_dir}. Run modal/precompute_l20.py first."
        )
    raise NotImplementedError(
        f"Connect FSDP L21–L39 trainer after Gate 1 approval (torch={torch.__version__}, "
        f"config={config_dict['lora_rank']}, steps={config_dict['max_steps']})."
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 2 4x–8x H200 FSDP SFT trainer for pass-conditioned LoRA & MoE router adaptation."
    )
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=4, choices=(4, 8))
    parser.add_argument("--max-steps", type=int, default=3500)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--lora-rank", type=int, default=96)
    parser.add_argument("--router-lora-rank", type=int, default=48)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument(
        "--tier2-approved",
        action="store_true",
        help="Required explicit Gate 1 approval flag before launching Tier 2 cloud training.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    cfg = SFTTrainConfig(
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        max_steps=args.max_steps,
        seq_len=args.seq_len,
        lora_rank=args.lora_rank,
        router_lora_rank=args.router_lora_rank,
        replay_ratio=args.replay_ratio,
    )
    adapter_cfg = cfg.validate()
    estimate, vram, param_info = estimate_sft_cost_and_vram(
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
        "loop_json_preview": export_adapter_loop_json(adapter_cfg, DS41_ARCH),
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
    }
    assert_no_secrets(payload, context="train_sft_plan")

    if args.local_smoke:
        smoke_steps = min(args.max_steps, 30)
        smoke = run_synthetic_sft_smoke_test(steps=smoke_steps, replay_ratio=cfg.replay_ratio)
        payload["local_smoke"] = smoke
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_preflight_banner(estimate, vram, dry_run=True, max_steps=args.max_steps))
            print(
                f"Local Tier 2 SFT smoke ({smoke_steps} steps): "
                f"T=1 parity={smoke['t1_parity_after']:.1e}, "
                f"T=2 loss {smoke['initial_t2_loss']:.4f}->{smoke['final_t2_loss']:.4f}, "
                f"T=3 loss {smoke['initial_t3_loss']:.4f}->{smoke['final_t3_loss']:.4f}, "
                f"router_delta={smoke['router_pass_delta_norm']:.4f}"
            )
        ok = (
            smoke["t1_parity_after"] == 0.0
            and smoke["t2_loss_decreased"]
            and smoke["t3_loss_decreased"]
            and smoke["all_grad_norms_finite"]
        )
        return 0 if ok else 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=args.max_steps))
        print(
            f"  Adapter Capacity  : {param_info['total_params_m']:.1f}M params "
            f"(r={cfg.lora_rank}, router_r={cfg.router_lora_rank}, {param_info['percent_of_base_552b']}% of 552B)"
        )
        print(f"  Randomized Depth  : T in {{1,2,3}}, probs={cfg.depth_probs}, weights={cfg.depth_loss_weights}")
        print(f"  Mixed Replay Floor: {cfg.replay_ratio:.0%} (>=15% enforced)")
        print(f"  Tier 2 Gate Flag  : --tier2-approved={args.tier2_approved}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"approval and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    res = train_sft_remote.remote(asdict(cfg), tier2_approved=args.tier2_approved)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
