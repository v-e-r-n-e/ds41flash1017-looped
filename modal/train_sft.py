"""Recurrent-depth SFT trainer for Looped DeepSeek-V4.1-Flash-1017 on Modal H200/B200 GPUs.

Supports BOTH investment tiers from ``PLAN.md``:
  1. **Tier 1 Custom Looped SFT Pilot (``--tier 1``, ``<= $300`` Tier 1 cap):**
     - ``1×`` or ``2× H200`` (or ``4× H200``), 300–600 steps (default 400), ``r=16`` (~35M–70M params)
     - Trains R5-A-compatible shared Core LoRA (``L24–L35``), Coda LoRA (``L36–L39``), and
       zero-initialized 4-stream RMSNorm EntryGate on cached ``L0–L20`` states (~$38–$55).
     - Immediately exports ``/vol/checkpoints/<run>/adapter/`` in exact ``vllm_loop`` +
       ``flare/packager/package_loop.py`` layout for A/B eval & Flare packaging!
  2. **Tier 2 Scaled MoE-Router-Adapted SFT (``--tier 2``, gated behind ``--tier2-approved``, ``<= $2,500``):**
     - ``4×–8× H200``, 2,500–5,000 steps (default 3,500), ``r=64–128`` (300M–600M params)
     - Pass-conditioned Core/Coda LoRA + pass-conditioned MoE router bias/LoRA (``L24–L35``)
     - Randomized depth ``T in {1, 2, 3}`` with per-pass step embeddings and enforced ``>=15%`` mixed replay.

Usage (local dry-run & synthetic forward/backward smoke test):
  python3 modal/train_sft.py --tier 1 --dry-run
  python3 modal/train_sft.py --dry-run
  python3 modal/train_sft.py --local-smoke --max-steps 20
  modal run modal/train_sft.py --help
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
import sys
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
MIN_MIXED_REPLAY_RATIO = _cfg_mod.MIN_MIXED_REPLAY_RATIO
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
Tier1PilotAdapterConfig = _models_mod.Tier1PilotAdapterConfig
Tier2AdapterConfig = _models_mod.Tier2AdapterConfig
build_torch_loop_adapter_suite = _models_mod.build_torch_loop_adapter_suite
estimate_tier1_pilot_adapter_params = _models_mod.estimate_tier1_pilot_adapter_params
estimate_tier2_adapter_params = _models_mod.estimate_tier2_adapter_params
export_adapter_loop_json = _models_mod.export_adapter_loop_json

RawSafetensorsIndex = _weights_io_mod.RawSafetensorsIndex
load_safetensors_weight_map = _weights_io_mod.load_safetensors_weight_map
materialize_module_from_safetensors = _weights_io_mod.materialize_module_from_safetensors

build_dsv41_head_norm_torch = _dsv41_mod.build_dsv41_head_norm_torch
dsv41_empty_kv_state_torch = _dsv41_mod.dsv41_empty_kv_state_torch
dsv41_final_collapse_torch = _dsv41_mod.dsv41_final_collapse_torch
is_triton_mxfp4_available = _dsv41_mod.is_triton_mxfp4_available
load_dsv41_config = _dsv41_mod.load_dsv41_config
load_dsv41_layer_torch = _dsv41_mod.load_dsv41_layer_torch

app = modal_sdk.App("ds41-train-sft")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

sft_image = (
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


@dataclass(frozen=True)
class SFTTrainConfig:
    """Configuration for Tier 1 pilot or Tier 2 scaled looped SFT over cached L20 states."""

    tier: int = 2                     # 1 (pilot <= $300) or 2 (scaled <= $2,500, gated)
    run_name: str = "sft_tier2"
    gpu_type: str = "H200"
    num_gpus: int = 4                 # Tier 1: 1/2/4; Tier 2: 4/8
    max_steps: int = 3500
    checkpoint_every: int = 250
    seq_len: int = 8192
    micro_batch_size: int = 1
    grad_accum_steps: int = 8         # Tier 1 default: 4; Tier 2 default: 8 (~4k-8k tok/step)
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    lora_rank: int = 96               # Tier 1: 8..32 (default 16); Tier 2: 64..128 (default 96)
    router_lora_rank: int = 48        # Tier 1: 0 (R5-A layout); Tier 2: >=4 (default 48)
    replay_ratio: float = 0.15        # Enforced >= 0.15 mixed general_instruct replay
    depth_probs: Tuple[float, float, float] = (0.15, 0.50, 0.35)  # P(T=1), P(T=2), P(T=3)
    depth_loss_weights: Tuple[float, float, float] = (0.5, 1.0, 1.2)
    loopcd_omega: float = 0.0
    router_aux_loss_weight: float = 0.02
    init_adapter_path: Optional[str] = None
    fsdp_sharding_strategy: str = "FULL_SHARD"
    gradient_checkpointing: bool = True
    seed: int = 42
    t1_control: bool = False          # Native T=1 non-looped LoRA control (L24-35 core + L36-37 coda, L38-39 frozen)
    coda_end_layer: int = 39          # 39 default; set 37 to match v41-000060 frozen L38-39 readout

    def validate(self) -> Any:
        if self.tier not in (1, 2):
            raise ValueError(f"tier must be 1 (pilot) or 2 (scaled), got {self.tier}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.replay_ratio < MIN_MIXED_REPLAY_RATIO - 1e-9:
            raise ValueError(
                f"replay_ratio ({self.replay_ratio:.2%}) must be >= {MIN_MIXED_REPLAY_RATIO:.0%} "
                "to protect non-coding instruction and tool-calling capabilities."
            )
        if self.replay_ratio > 0.50:
            raise ValueError(f"replay_ratio ({self.replay_ratio:.2%}) unexpectedly high (>50%).")

        if self.tier == 1:
            if self.num_gpus not in (1, 2, 4):
                raise ValueError(f"Tier 1 SFT pilot supports 1, 2, or 4 GPUs, got {self.num_gpus}")
            if abs(sum(self.depth_probs) - 1.0) > 1e-4 or any(p < 0.0 for p in self.depth_probs):
                raise ValueError(
                    f"depth_probs must be non-negative and sum to 1.0, got {self.depth_probs}"
                )
            if self.depth_probs[1] <= 0.0:
                raise ValueError("Tier 1 pilot must assign positive probability to T=2.")
            max_d = 3 if self.depth_probs[2] > 0.0 else 2
            adapter_cfg = Tier1PilotAdapterConfig(
                lora_rank=self.lora_rank,
                lora_alpha=float(self.lora_rank * 2),
                max_depth=max_d,
                loopcd_omega=self.loopcd_omega,
            )
            adapter_cfg.validate()
            return adapter_cfg

        if self.num_gpus not in (4, 8):
            raise ValueError(f"Tier 2 SFT requires 4 or 8 GPUs (4x-8x H200/B200), got {self.num_gpus}")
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
            loopcd_omega=self.loopcd_omega,
            router_aux_loss_weight=self.router_aux_loss_weight,
        )
        adapter_cfg.validate()
        return adapter_cfg


def sample_randomized_depth(
    rng: Any,
    depth_probs: Tuple[float, float, float] = (0.15, 0.50, 0.35),
) -> int:
    """Sample recurrent depth T in {1, 2, 3}."""
    if hasattr(rng, "choices"):
        return int(rng.choices([1, 2, 3], weights=list(depth_probs), k=1)[0])
    if hasattr(rng, "choice"):
        return int(rng.choice([1, 2, 3], p=list(depth_probs)))
    r = rng.random()
    acc = 0.0
    for d, p in zip((1, 2, 3), depth_probs):
        acc += p
        if r <= acc:
            return d
    return 2


def build_replay_mixed_batch_tags(
    batch_size: int,
    replay_ratio: float = 0.15,
    rng: Optional[Any] = None,
) -> List[str]:
    """Construct a batch domain tag list guaranteeing >=15% mixed replay."""
    if replay_ratio < MIN_MIXED_REPLAY_RATIO - 1e-9:
        raise ValueError(f"replay_ratio must be >= {MIN_MIXED_REPLAY_RATIO}")
    n_replay = max(1, int(math.ceil(batch_size * replay_ratio))) if batch_size > 1 else 0
    n_primary = max(0, batch_size - n_replay)
    tags = ["primary_coding_math_swe"] * n_primary + ["mixed_replay_general_tool_json"] * n_replay
    if rng is not None:
        if hasattr(rng, "permutation"):
            order = rng.permutation(len(tags))
            tags = [tags[int(i)] for i in order]
        else:
            rng.shuffle(tags)
    return tags


def cosine_lr_schedule(
    step: int,
    max_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 30,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup + cosine LR decay for SFT steps."""
    eff_warmup = min(max(0, warmup_steps), max(0, max_steps - 1))
    s = max(0, min(step, max_steps))
    if eff_warmup > 0 and s < eff_warmup:
        return base_lr * float(s + 1) / float(eff_warmup)
    denom = max(1, max_steps - eff_warmup)
    progress = min(1.0, float(s - eff_warmup) / float(denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def estimate_sft_cost_and_vram(
    cfg: SFTTrainConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget, Dict[str, Any]]:
    """Estimate Tier 1 pilot or Tier 2 scaled SFT GPU-hours, USD spend, VRAM, and adapter params."""
    adapter_cfg = cfg.validate()
    if cfg.tier == 1:
        param_info = estimate_tier1_pilot_adapter_params(adapter_cfg, DS41_ARCH)
        # Conservative throughput on cached L20 states: ~50 steps/hr (1x H200), ~95 (2x H200), ~185 (4x H200)
        steps_per_hour = {1: 50.0, 2: 95.0, 4: 185.0}[cfg.num_gpus]
        if cfg.gpu_type == "B200":
            steps_per_hour *= 1.35
        wall_hours = max(0.25, round(cfg.max_steps / steps_per_hour, 3))
        estimate = estimate_job_cost(
            job_name="train_sft_tier1_pilot",
            tier=1,
            gpu_type=cfg.gpu_type,
            num_gpus=cfg.num_gpus,
            wall_hours=wall_hours,
            prior_tier_spend_usd=prior_tier_spend_usd,
            max_budget_usd=max_budget_usd,
            storage_gb=10.0,
            storage_days=14.0,
        )
        vram = estimate_vram_budget(
            workload="sft_tier1",
            gpu_type=cfg.gpu_type,
            num_gpus=cfg.num_gpus,
            adapter_params_m=float(param_info["total_params_m"]),
            seq_len=cfg.seq_len,
            micro_batch_size=cfg.micro_batch_size,
            max_loop_depth=adapter_cfg.max_depth,
            gradient_checkpointing=cfg.gradient_checkpointing,
            weights_dtype="fp8",
        )
        return estimate, vram, param_info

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
    """Run a synthetic forward/backward looped SFT smoke test locally.

    Verifies:
      - Bit-exact T=1 stock parity (`max_abs_diff == 0.0`)
      - Randomized depth T in {1, 2, 3} with distinct pass-conditioned Core LoRA,
        MoE router bias/LoRA, per-pass EntryGates, and step embeddings
      - Enforced >=15% mixed replay batch composition
      - Strictly finite gradients and decreasing loss on T=2 and T=3 passes.
    """
    if np is None:
        raise RuntimeError("numpy is required for --local-smoke")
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
    stock_logits = model.forward_stock(l20_states)
    t1_logits, _ = model.forward_with_cache(l20_states, depth=1)
    t1_parity_diff = float(np.max(np.abs(stock_logits - t1_logits)))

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

    t1_logits_after, _ = model.forward_with_cache(l20_states, depth=1)
    t1_parity_after = float(np.max(np.abs(stock_logits - t1_logits_after)))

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


def _discover_l20_shards(cache_dir: Path) -> List[Path]:
    """Return sorted list of L20 shard files (``.safetensors`` or ``.npz``) in ``cache_dir``."""
    manifest_path = cache_dir / "l20_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = sorted(manifest.get("shards", {}).keys())
        paths = [cache_dir / n for n in names if (cache_dir / n).exists()]
        if paths:
            return paths
    paths = sorted(p for p in cache_dir.iterdir() if p.suffix in (".safetensors", ".npz"))
    if not paths:
        raise FileNotFoundError(
            f"No precomputed L20 shards found in {cache_dir}. Run modal/precompute_l20.py first."
        )
    return paths


def _run_torch_sft_training(config_dict: Dict[str, Any], *, tier2_approved: bool = False) -> Dict[str, Any]:
    """Real PyTorch multi-GPU pipeline-sharded L21–L39 looped SFT training loop.

    Reads precomputed L0–L20 4-stream BF16 states from ``/vol/l20-cache/<base_rev>/``,
    keeps frozen consumer layers ``L21–L39`` compressed in native FP8/MXFP4 via
    ``weights_io.materialize_module_from_safetensors(keep_quantized_frozen=True)``,
    trains our recurrent EntryGate + Core LoRA + Coda LoRA (+ optional Tier 2 MoE Router
    adapter) with activation checkpointing, AdamW, cosine LR, and randomized depth, and
    exports resumable checkpoints + canonical ``vllm_loop`` / ``flare/packager`` adapters
    to ``/vol/checkpoints/<run_name>/adapter/``.
    """
    tier = int(config_dict.get("tier", 2))
    if tier >= 2 and not tier2_approved:
        raise PermissionError("Refusing Tier 2 SFT execution without tier2_approved=True.")

    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file as st_load
    from torch.utils.checkpoint import checkpoint as grad_ckpt

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    run_name = str(config_dict.get("run_name") or (f"sft_tier{tier}"))
    max_steps = int(config_dict.get("max_steps", 400 if tier == 1 else 3500))
    checkpoint_every = int(config_dict.get("checkpoint_every", 100 if tier == 1 else 250))
    seq_len_cap = int(config_dict.get("seq_len", 4096 if tier == 1 else 8192))
    grad_accum = max(1, int(config_dict.get("grad_accum_steps", 4 if tier == 1 else 8)))
    lr = float(config_dict.get("learning_rate", 1.5e-4))
    weight_decay = float(config_dict.get("weight_decay", 0.01))
    lora_rank = int(config_dict.get("lora_rank", 16 if tier == 1 else 96))
    lora_alpha = float(lora_rank * 2)
    router_lora_rank = int(config_dict.get("router_lora_rank", 0 if tier == 1 else 48))
    router_aux_w = float(config_dict.get("router_aux_loss_weight", 0.02))
    depth_probs = tuple(float(x) for x in config_dict.get("depth_probs", (0.15, 0.85, 0.0) if tier == 1 else (0.15, 0.50, 0.35)))
    depth_weights = tuple(float(x) for x in config_dict.get("depth_loss_weights", (0.5, 1.0, 1.2)))
    loopcd_omega = float(config_dict.get("loopcd_omega", 0.0))
    use_grad_ckpt = bool(config_dict.get("gradient_checkpointing", True))
    seed = int(config_dict.get("seed", 42))
    init_adapter_path = config_dict.get("init_adapter_path")

    torch.manual_seed(seed)
    py_rng = random.Random(seed)

    base_dir = Path(WEIGHTS_MOUNT_PATH) / "base" / BASE_MODEL_REVISION
    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    run_dir = Path(CHECKPOINTS_MOUNT_PATH) / run_name
    final_adapter_dir = run_dir / "adapter"
    run_dir.mkdir(parents=True, exist_ok=True)

    if not base_dir.exists():
        raise FileNotFoundError(f"Staged base weights missing at {base_dir}. Run modal/volume_stage.py first.")
    if not cache_dir.exists():
        raise FileNotFoundError(f"Precomputed L20 cache missing at {cache_dir}. Run modal/precompute_l20.py first.")

    l20_shard_files = _discover_l20_shards(cache_dir)

    num_devices = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    devices = [f"cuda:{i}" for i in range(num_devices)] if torch.cuda.is_available() else ["cpu"]
    compute_dtype = torch.bfloat16

    # Direct JSON config + native DeepSeek-V4.1 consumer layer loader (NEVER calls AutoConfig!)
    model_cfg = load_dsv41_config(base_dir)
    hidden_size = int(model_cfg.hidden_size)
    raw_index = RawSafetensorsIndex(base_dir, max_cached_shards=2)

    consumer_start = min(DS41_ARCH.consumer_start, model_cfg.num_hidden_layers - 1)
    consumer_end = min(DS41_ARCH.consumer_end, model_cfg.num_hidden_layers - 1)
    consumer_indices = list(range(consumer_start, consumer_end + 1))

    # Distribute frozen compressed (MXFP4 experts + BF16 trunk) consumer layers L21..L39 across GPUs
    load_t0 = time.perf_counter()
    layers: Dict[int, Any] = {}
    layer_device: Dict[int, str] = {}
    quant_stats = {"fp8_modules": 0, "mxfp4_experts": 0}
    try:
        for pos, l_idx in enumerate(consumer_indices):
            dev = devices[(pos * len(devices)) // max(1, len(consumer_indices))]
            layer_device[l_idx] = dev
            layer_mod, st = load_dsv41_layer_torch(
                raw_index,
                l_idx,
                model_cfg,
                device=dev,
                dtype=compute_dtype,
            )
            layers[l_idx] = layer_mod
            quant_stats["fp8_modules"] += st["fp8_modules"]
            quant_stats["mxfp4_experts"] += st["mxfp4_experts"]
            for p in layer_mod.parameters():
                p.requires_grad_(False)

        head_device = devices[-1]
        final_norm_w, lm_head = build_dsv41_head_norm_torch(
            raw_index, device=head_device, dtype=compute_dtype
        )
    finally:
        raw_index.close()

    is_tier2 = tier >= 2
    max_depth = 3 if (is_tier2 or depth_probs[2] > 0.0) else 2
    t1_control = bool(config_dict.get("t1_control", False))
    coda_end_cfg = int(config_dict.get("coda_end_layer", 37 if t1_control else DS41_ARCH.coda_end))
    controller = build_torch_loop_adapter_suite(
        layers=layers,
        layer_device_map=layer_device,
        hidden_size=hidden_size,
        n_streams=model_cfg.hc_mult,
        num_routed_experts=model_cfg.n_routed_experts,
        core_start=DS41_ARCH.loop_core_start,
        core_end=min(DS41_ARCH.loop_core_end, consumer_end),
        coda_start=DS41_ARCH.coda_start,
        coda_end=min(coda_end_cfg, consumer_end),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        max_depth=max_depth,
        pass_conditioned_core=is_tier2,
        pass_conditioned_router=is_tier2 and router_lora_rank > 0,
        router_lora_rank=router_lora_rank if is_tier2 else 0,
        router_lora_alpha=float(router_lora_rank) if is_tier2 else 0.0,
        pass_step_embeddings=is_tier2,
        dtype=compute_dtype,
    )
    if t1_control:
        for p in controller.entry_gate.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in controller.parameters() if p.requires_grad]
    trainable_count = sum(int(p.numel()) for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    load_s = time.perf_counter() - load_t0
    triton_active = bool(is_triton_mxfp4_available())
    print(
        f"[sft] loaded {len(layers)} consumer layers on {len(devices)} device(s) in {load_s:.1f}s "
        f"(fp8={quant_stats['fp8_modules']}, mxfp4_experts={quant_stats['mxfp4_experts']}, "
        f"trainable={trainable_count / 1e6:.2f}M, grad_accum={grad_accum}, triton_mxfp4={triton_active})",
        flush=True,
    )

    # Resume from latest step checkpoint, or warm-start from --init-adapter-path
    start_step = 0
    existing_ckpts = sorted(p for p in run_dir.glob("step_*") if p.is_dir())
    if existing_ckpts:
        latest = existing_ckpts[-1]
        state_pt = latest / "trainer_state.pt"
        if (latest / "adapter").exists():
            controller.load_from_adapter_dir(latest / "adapter")
        if state_pt.exists():
            st = torch.load(str(state_pt), map_location="cpu", weights_only=False)
            if "controller" in st:
                controller.load_state_dict(st["controller"], strict=False)
            if "optimizer" in st:
                optimizer.load_state_dict(st["optimizer"])
            start_step = int(st.get("step", 0))
    elif init_adapter_path:
        init_dir = Path(str(init_adapter_path))
        if not init_dir.exists():
            raise FileNotFoundError(f"--init-adapter-path not found: {init_dir}")
        controller.load_from_adapter_dir(init_dir)

    def _run_layer_block(
        h_in: torch.Tensor,
        pre_in: torch.Tensor,
        skv_in: torch.Tensor,
        ik_in: torch.Tensor,
        sel_in: torch.Tensor,
        cand_in: torch.Tensor,
        start_l: int,
        end_l: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, pre, skv, ik, sel, cand = h_in, pre_in, skv_in, ik_in, sel_in, cand_in
        captured_core = bool(controller.active_core)
        captured_coda = bool(controller.active_coda)
        captured_pass = int(controller.active_pass_idx)
        for l_idx in range(start_l, end_l + 1):
            if l_idx not in layers:
                continue
            dev = layer_device[l_idx]
            h = h.to(device=dev, dtype=compute_dtype)
            pre = pre.to(device=dev, dtype=torch.float32)
            skv = skv.to(device=dev, dtype=compute_dtype)
            ik = ik.to(device=dev, dtype=compute_dtype)
            sel = sel.to(device=dev, dtype=torch.int32)
            cand = cand.to(device=dev, dtype=torch.uint8)
            layer_mod = layers[l_idx]

            def _call_layer(
                x_h: torch.Tensor,
                x_pre: torch.Tensor,
                x_skv: torch.Tensor,
                x_ik: torch.Tensor,
                x_sel: torch.Tensor,
                x_cand: torch.Tensor,
                _mod: Any = layer_mod,
                _core: bool = captured_core,
                _coda: bool = captured_coda,
                _pass: int = captured_pass,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                # Restore exact forward pass mode during both forward and grad_ckpt backward recomputation.
                controller.set_mode(core=_core, coda=_coda, pass_idx=_pass)
                return _mod(x_h, x_pre, x_skv, x_ik, x_sel, x_cand, select_index=True)

            if use_grad_ckpt and h.requires_grad:
                h, pre, skv, ik, sel, cand = grad_ckpt(
                    _call_layer, h, pre, skv, ik, sel, cand, use_reentrant=False
                )
            else:
                h, pre, skv, ik, sel, cand = _call_layer(h, pre, skv, ik, sel, cand)
        return h, pre, skv, ik, sel, cand

    # Streaming L20 shard sequence iterator
    shard_idx_cur = 0
    cached_shard: Optional[Dict[str, torch.Tensor]] = None
    seq_cursor = 0

    def _next_sequence() -> Dict[str, Any]:
        nonlocal shard_idx_cur, cached_shard, seq_cursor
        while True:
            if cached_shard is None:
                spath = l20_shard_files[shard_idx_cur % len(l20_shard_files)]
                shard_idx_cur += 1
                if spath.suffix == ".safetensors":
                    cached_shard = st_load(str(spath), device="cpu")
                else:
                    npz = np.load(spath)
                    cached_shard = {k: torch.from_numpy(npz[k]) for k in npz.files}
                seq_cursor = 0

            offsets = cached_shard["sample_offsets"]
            num_seqs = int(offsets.numel() - 1)
            if seq_cursor >= num_seqs:
                cached_shard = None
                continue
            s0 = int(offsets[seq_cursor].item())
            s1 = int(offsets[seq_cursor + 1].item())
            seq_cursor += 1
            if s1 - s0 < 4:
                continue
            s1 = min(s1, s0 + seq_len_cap)
            seq_len = s1 - s0
            l20 = cached_shard["l20_states"][s0:s1]
            ids = cached_shard["input_ids"][s0:s1].to(dtype=torch.long)
            lmask = cached_shard["loss_mask"][s0:s1] if "loss_mask" in cached_shard else None
            if "l20_pre" in cached_shard:
                pre_t = cached_shard["l20_pre"][s0:s1].to(dtype=torch.float32)
            else:
                pre_t = torch.zeros((seq_len, model_cfg.hc_mult), dtype=torch.float32)
                pre_t[:, 0] = 1.0
            skv_t = cached_shard["l20_shared_kv"][s0:s1] if "l20_shared_kv" in cached_shard else None
            ik_t = cached_shard["l20_index_keys"][s0:s1] if "l20_index_keys" in cached_shard else None
            sel_t = cached_shard["l20_selected"][s0:s1] if "l20_selected" in cached_shard else None
            if sel_t is not None:
                sel_t = torch.where(sel_t < seq_len, sel_t, torch.full_like(sel_t, -1))
            cand_t = cached_shard["l20_candidates"][s0:s1] if "l20_candidates" in cached_shard else None
            return {
                "l20": l20,
                "pre": pre_t,
                "ids": ids,
                "lmask": lmask,
                "shared_kv": skv_t,
                "index_keys": ik_t,
                "selected": sel_t,
                "candidates": cand_t,
            }

    warmup_steps = min(50, max(1, max_steps // 10))
    loss_history: List[float] = []
    step_times_s: List[float] = []
    total_train_tokens = 0
    depth_counts = {1: 0, 2: 0, 3: 0}
    checkpoints_written: List[str] = []
    adapter_id = f"ds41-{run_name}"

    try:
        controller.train()
        for step in range(start_step, max_steps):
            step_t0 = time.perf_counter()
            lr_now = cosine_lr_schedule(step, max_steps, lr, warmup_steps=warmup_steps, min_lr_ratio=0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            valid_micros = 0
            step_tokens = 0
            step_depths: List[int] = []

            for _micro in range(grad_accum):
                depth = 1 if t1_control else sample_randomized_depth(py_rng, depth_probs=depth_probs)
                depth_counts[depth] = depth_counts.get(depth, 0) + 1
                sample = _next_sequence()

                # T=1 is bit-exact stock fallback in looped training -> skip gradient accumulation
                # EXCEPT in explicit native T=1 LoRA control mode (t1_control=True)
                if depth == 1 and not t1_control:
                    continue
                step_depths.append(depth)

                seq_l20 = sample["l20"]
                seq_ids = sample["ids"]
                seq_lmask = sample["lmask"]
                seq_len = int(seq_ids.shape[0])
                dev0 = layer_device[consumer_start]

                if seq_l20.ndim == 3:
                    h_in = seq_l20.unsqueeze(0).to(device=dev0, dtype=compute_dtype)  # [1, S, 4, D]
                else:
                    h_in = (
                        seq_l20.unsqueeze(0)
                        .unsqueeze(2)
                        .expand(1, seq_len, model_cfg.hc_mult, -1)
                        .contiguous()
                        .to(device=dev0, dtype=compute_dtype)
                    )
                pre_in = sample["pre"].unsqueeze(0).to(device=dev0, dtype=torch.float32)  # [1, S, 4]
                empty_skv, empty_ik, empty_sel, empty_cand = dsv41_empty_kv_state_torch(
                    1, seq_len, model_cfg, device=dev0, dtype=compute_dtype
                )
                skv_in = (
                    sample["shared_kv"].unsqueeze(0).to(device=dev0, dtype=compute_dtype)
                    if sample["shared_kv"] is not None
                    else empty_skv
                )
                ik_in = (
                    sample["index_keys"].unsqueeze(0).to(device=dev0, dtype=compute_dtype)
                    if sample["index_keys"] is not None
                    else empty_ik
                )
                sel_in = (
                    sample["selected"].unsqueeze(0).to(device=dev0, dtype=torch.int32)
                    if sample["selected"] is not None
                    else empty_sel
                )
                cand_in = (
                    sample["candidates"].unsqueeze(0).to(device=dev0, dtype=torch.uint8)
                    if sample["candidates"] is not None
                    else empty_cand
                )

                # Frozen L21..L23 prelude (no trainable params)
                controller.set_mode(core=False, coda=False, pass_idx=0)
                with torch.no_grad():
                    anchor_h, anchor_pre, skv_a, ik_a, sel_a, cand_a = _run_layer_block(
                        h_in,
                        pre_in,
                        skv_in,
                        ik_in,
                        sel_in,
                        cand_in,
                        consumer_start,
                        min(DS41_ARCH.loop_core_start - 1, consumer_end),
                    )
                anchor_h = anchor_h.detach()
                anchor_pre = anchor_pre.detach()

                # Pass 0 through L24..L35 (enters with anchor_pre).
                # For Tier 1 looped (is_tier2=False, t1_control=False), Pass 0 runs frozen stock.
                # For native T=1 LoRA control (t1_control=True), Pass 0 runs WITH Core LoRA & gradients!
                controller.set_mode(core=bool(is_tier2 or t1_control), coda=False, pass_idx=0)
                if is_tier2:
                    h = anchor_h.clone().requires_grad_(True)
                    h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layer_block(
                        h,
                        anchor_pre,
                        skv_a,
                        ik_a,
                        sel_a,
                        cand_a,
                        DS41_ARCH.loop_core_start,
                        min(DS41_ARCH.loop_core_end, consumer_end),
                    )
                elif t1_control:
                    h = anchor_h.clone().requires_grad_(True)
                    h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layer_block(
                        h,
                        anchor_pre,
                        skv_a,
                        ik_a,
                        sel_a,
                        cand_a,
                        DS41_ARCH.loop_core_start,
                        min(DS41_ARCH.loop_core_end, consumer_end),
                    )
                else:
                    with torch.no_grad():
                        h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layer_block(
                            anchor_h,
                            anchor_pre,
                            skv_a,
                            ik_a,
                            sel_a,
                            cand_a,
                            DS41_ARCH.loop_core_start,
                            min(DS41_ARCH.loop_core_end, consumer_end),
                        )
                    h = h.detach().requires_grad_(True)
                h_prev = h

                # Passes 1..T-1 through EntryGate + Core LoRA (+ MoE router in Tier 2)
                for p in range(1, depth):
                    h_prev = h
                    h = controller.entry_gate(anchor_h.to(h.device), h, pass_idx=p)
                    controller.set_mode(core=True, coda=False, pass_idx=p)
                    h, pre_curr, skv_p, ik_p, sel_p, cand_p = _run_layer_block(
                        h,
                        anchor_pre,
                        skv_a,
                        ik_a,
                        sel_a,
                        cand_a,
                        DS41_ARCH.loop_core_start,
                        min(DS41_ARCH.loop_core_end, consumer_end),
                    )

                if loopcd_omega != 0.0:
                    h = h + loopcd_omega * (h - h_prev.to(h.device))

                # L36..L39 Coda readout + 4-stream final collapse + RMSNorm + lm_head
                controller.set_mode(core=False, coda=True, pass_idx=0)
                h, pre_curr, _, _, _, _ = _run_layer_block(
                    h,
                    pre_curr,
                    skv_p,
                    ik_p,
                    sel_p,
                    cand_p,
                    DS41_ARCH.coda_start,
                    consumer_end,
                )
                h_head = h.to(device=head_device, dtype=compute_dtype)
                pre_head = pre_curr.to(device=head_device, dtype=torch.float32)
                h_collapsed = dsv41_final_collapse_torch(
                    h_head, pre_head, final_norm_w, eps=model_cfg.rms_norm_eps
                )
                logits = lm_head(h_collapsed)  # [1, S, V]

                shift_logits = logits[0, :-1].float()
                shift_labels = seq_ids[1:].to(device=head_device, dtype=torch.long)
                if seq_lmask is not None:
                    m = seq_lmask[1:].to(device=head_device) > 0
                    if int(m.sum().item()) > 0:
                        shift_logits = shift_logits[m]
                        shift_labels = shift_labels[m]

                ce_loss = F.cross_entropy(shift_logits, shift_labels)
                aux_loss = controller.pop_router_aux_loss(head_device)
                d_w = 1.0 if t1_control else depth_weights[min(depth - 1, len(depth_weights) - 1)]
                micro_loss = (d_w * ce_loss + router_aux_w * aux_loss) / float(grad_accum)
                micro_loss.backward()
                step_loss_val += float(ce_loss.detach().item())
                step_tokens += seq_len
                valid_micros += 1

            if valid_micros > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                loss_history.append(step_loss_val / float(valid_micros))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_s = max(1e-6, time.perf_counter() - step_t0)
            step_times_s.append(step_s)
            total_train_tokens += step_tokens
            tok_s = step_tokens / step_s if step_tokens > 0 else 0.0
            dom_depth = max(set(step_depths), key=step_depths.count) if step_depths else 1
            step_loss_str = f"{step_loss_val / float(valid_micros):.4f}" if valid_micros > 0 else "skip(T=1)"
            print(
                f"[sft] step={step + 1}/{max_steps} depth={dom_depth} loss={step_loss_str} "
                f"lr={lr_now:.2e} step_s={step_s:.2f}s tok_s={tok_s:.1f} tokens={step_tokens} "
                f"micros={valid_micros}/{grad_accum}",
                flush=True,
            )

            if checkpoint_every > 0 and ((step + 1) % checkpoint_every == 0):
                step_dir = run_dir / f"step_{step + 1:06d}"
                step_dir.mkdir(parents=True, exist_ok=True)
                controller.export_checkpoint(
                    step_dir / "adapter",
                    adapter_id=f"{adapter_id}-step{step + 1}",
                    default_loop_depth=2,
                    loopcd_omega=loopcd_omega,
                    extra_metadata={"step": step + 1, "tier": tier, "loss": loss_history[-1] if loss_history else None},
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
                print(f"[sft] checkpoint saved step={step + 1} path={step_dir}", flush=True)

        # Final canonical vllm_loop + flare/packager adapter export
        export_report = controller.export_checkpoint(
            final_adapter_dir,
            adapter_id=adapter_id,
            default_loop_depth=2,
            loopcd_omega=loopcd_omega,
            extra_metadata={
                "tier": tier,
                "steps_completed": max_steps,
                "initial_loss": round(loss_history[0], 6) if loss_history else None,
                "final_loss": round(loss_history[-1], 6) if loss_history else None,
            },
        )
        total_step_time = sum(step_times_s)
        avg_step_s = (total_step_time / len(step_times_s)) if step_times_s else 0.0
        avg_tok_s = (total_train_tokens / total_step_time) if total_step_time > 0 else 0.0
        metrics: Dict[str, Any] = {
            "status": "ok",
            "tier": tier,
            "run_name": run_name,
            "adapter_id": adapter_id,
            "adapter_dir": str(final_adapter_dir),
            "steps_completed": max_steps,
            "resumed_from_step": start_step,
            "grad_accum_steps": grad_accum,
            "triton_mxfp4": triton_active,
            "avg_step_s": round(avg_step_s, 3),
            "avg_tok_s": round(avg_tok_s, 1),
            "total_train_tokens": total_train_tokens,
            "trainable_params": trainable_count,
            "trainable_params_m": round(trainable_count / 1e6, 2),
            "initial_loss": round(loss_history[0], 6) if loss_history else None,
            "final_loss": round(loss_history[-1], 6) if loss_history else None,
            "depth_counts": depth_counts,
            "quant_stats": quant_stats,
            "checkpoints_written": checkpoints_written,
            "export_report": export_report,
            "eval_command": (
                f"DS41_ALLOW_PAID_MODAL=1 modal run modal/eval_runner.py "
                f"--profile vllm_loop --loop-depth 2 --adapter-path {final_adapter_dir} --gpu B200"
            ),
        }
        assert_no_secrets(metrics, context="sft_metrics")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        checkpoints_volume.commit()
        return metrics
    finally:
        controller.remove_hooks()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.function(
    image=sft_image,
    gpu="H200:2",
    cpu=16.0,
    memory=262144,
    timeout=12 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def train_sft_pilot_remote(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Modal Tier 1 (1x–2x H200) custom looped SFT pilot remote entrypoint (<= $300 cap)."""
    pilot_cfg = dict(config_dict)
    pilot_cfg["tier"] = 1
    return _run_torch_sft_training(pilot_cfg, tier2_approved=False)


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
    """Modal Tier 2 (4x–8x H200) scaled MoE-router-adapted SFT entrypoint (gated on tier2_approved)."""
    return _run_torch_sft_training(config_dict, tier2_approved=tier2_approved)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 1 pilot (1x-2x H200) & Tier 2 scaled (4x-8x H200) looped SFT trainer."
    )
    parser.add_argument("--tier", type=int, default=2, choices=(1, 2), help="1=Tier 1 pilot (<= $300), 2=Tier 2 scaled (gated).")
    parser.add_argument("--run-name", default=None, help="Checkpoint run name under /vol/checkpoints/<run-name>/.")
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=None, choices=(1, 2, 4, 8))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Gradient accumulation micro-steps per optimizer step (default: 4 for Tier 1, 8 for Tier 2).",
    )
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--router-lora-rank", type=int, default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--init-adapter-path", default=None, help="Optional warm-start adapter dir (e.g. /vol/weights/adapters/R5-A@300).")
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument(
        "--tier2-approved",
        action="store_true",
        help="Required explicit Gate 1 approval flag before launching Tier 2 cloud training.",
    )
    parser.add_argument("--t1-control", action="store_true", help="Train a native T=1 non-looped LoRA control (L24-35 + L36-37, frozen L38-39).")
    parser.add_argument("--coda-end-layer", type=int, default=None, help="Last coda LoRA layer (default 39, or 37 for --t1-control).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def _build_sft_config_from_args(args: argparse.Namespace) -> SFTTrainConfig:
    is_t1 = args.tier == 1
    run_name = args.run_name or ("sft_tier1_pilot" if is_t1 else "sft_tier2")
    num_gpus = args.num_gpus if args.num_gpus is not None else (2 if is_t1 else 4)
    max_steps = args.max_steps if args.max_steps is not None else (400 if is_t1 else 3500)
    checkpoint_every = args.checkpoint_every if args.checkpoint_every is not None else (100 if is_t1 else 250)
    seq_len = args.seq_len if args.seq_len is not None else (4096 if is_t1 else 8192)
    grad_accum_steps = args.grad_accum if args.grad_accum is not None else (4 if is_t1 else 8)
    lora_rank = args.lora_rank if args.lora_rank is not None else (16 if is_t1 else 96)
    router_lora_rank = args.router_lora_rank if args.router_lora_rank is not None else (0 if is_t1 else 48)
    depth_probs = (0.15, 0.85, 0.0) if is_t1 else (0.15, 0.50, 0.35)
    coda_end_layer = args.coda_end_layer if args.coda_end_layer is not None else (37 if args.t1_control else 39)
    return SFTTrainConfig(
        tier=args.tier,
        run_name=run_name,
        gpu_type=args.gpu,
        num_gpus=num_gpus,
        max_steps=max_steps,
        checkpoint_every=checkpoint_every,
        seq_len=seq_len,
        grad_accum_steps=grad_accum_steps,
        lora_rank=lora_rank,
        router_lora_rank=router_lora_rank,
        replay_ratio=args.replay_ratio,
        depth_probs=depth_probs,
        init_adapter_path=args.init_adapter_path,
        t1_control=bool(args.t1_control),
        coda_end_layer=coda_end_layer,
    )


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    cfg = _build_sft_config_from_args(args)
    if cfg.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {cfg.max_steps}")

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

    export_adapter_path = f"{CHECKPOINTS_MOUNT_PATH}/{cfg.run_name}/adapter"
    payload: Dict[str, Any] = {
        "app": app.name,
        "tier": cfg.tier,
        "run_name": cfg.run_name,
        "export_adapter_path": export_adapter_path,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "tier2_approved": args.tier2_approved,
        "dry_run": args.dry_run,
        "config": asdict(cfg),
        "adapter_params": param_info,
        "loop_json_preview": export_adapter_loop_json(adapter_cfg, DS41_ARCH, adapter_id=f"ds41-{cfg.run_name}"),
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
        "eval_command": (
            f"DS41_ALLOW_PAID_MODAL=1 modal run modal/eval_runner.py "
            f"--profile vllm_loop --loop-depth 2 --adapter-path {export_adapter_path} --gpu B200"
        ),
    }
    assert_no_secrets(payload, context="train_sft_plan")

    if args.local_smoke:
        smoke_steps = min(cfg.max_steps, 30)
        smoke = run_synthetic_sft_smoke_test(steps=smoke_steps, replay_ratio=cfg.replay_ratio)
        payload["local_smoke"] = smoke
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_preflight_banner(estimate, vram, dry_run=True, max_steps=cfg.max_steps))
            print(
                f"Local Tier {cfg.tier} SFT smoke ({smoke_steps} steps): "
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
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=cfg.max_steps))
        print(
            f"  Adapter Capacity  : {param_info['total_params_m']:.1f}M params "
            f"(r={cfg.lora_rank}, router_r={cfg.router_lora_rank}, {param_info['percent_of_base_552b']}% of 552B)"
        )
        print(f"  Export Adapter Dir: {export_adapter_path} (vllm_loop + flare/packager compatible)")
        print(f"  Batch / GradAccum : micro_batch={cfg.micro_batch_size}, grad_accum={cfg.grad_accum_steps}, seq_len={cfg.seq_len}")
        print(f"  Randomized Depth  : probs={cfg.depth_probs}, weights={cfg.depth_loss_weights}")
        print(f"  Mixed Replay Floor: {cfg.replay_ratio:.0%} (>=15% enforced)")
        print(f"  Tier 2 Gate Flag  : --tier2-approved={args.tier2_approved}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    gpu_spec = f"{cfg.gpu_type}:{cfg.num_gpus}"
    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        if cfg.tier == 1:
            remote_fn = train_sft_pilot_remote.with_options(gpu=gpu_spec)
            res = remote_fn.remote(asdict(cfg))
        else:
            remote_fn = train_sft_remote.with_options(gpu=gpu_spec)
            res = remote_fn.remote(asdict(cfg), tier2_approved=args.tier2_approved)
    print(json.dumps(res, indent=2))
    return 0


@app.local_entrypoint()
def modal_entrypoint(
    tier: int = 2,
    run_name: str = "",
    gpu: str = "H200",
    num_gpus: int = 0,
    max_steps: int = 0,
    checkpoint_every: int = 0,
    seq_len: int = 0,
    grad_accum: int = 0,
    lora_rank: int = 0,
    router_lora_rank: int = -1,
    replay_ratio: float = 0.15,
    init_adapter_path: str = "",
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    tier2_approved: bool = False,
    t1_control: bool = False,
    coda_end_layer: int = 0,
    dry_run: bool = False,
    local_smoke: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/train_sft.py ...`)."""
    argv: List[str] = [
        "--tier",
        str(tier),
        "--gpu",
        gpu,
        "--replay-ratio",
        str(replay_ratio),
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if run_name:
        argv.extend(["--run-name", run_name])
    if num_gpus > 0:
        argv.extend(["--num-gpus", str(num_gpus)])
    if max_steps > 0:
        argv.extend(["--max-steps", str(max_steps)])
    if checkpoint_every > 0:
        argv.extend(["--checkpoint-every", str(checkpoint_every)])
    if seq_len > 0:
        argv.extend(["--seq-len", str(seq_len)])
    if grad_accum > 0:
        argv.extend(["--grad-accum", str(grad_accum)])
    if lora_rank > 0:
        argv.extend(["--lora-rank", str(lora_rank)])
    if router_lora_rank >= 0:
        argv.extend(["--router-lora-rank", str(router_lora_rank)])
    if init_adapter_path:
        argv.extend(["--init-adapter-path", init_adapter_path])
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
    if tier2_approved:
        argv.append("--tier2-approved")
    if t1_control:
        argv.append("--t1-control")
    if coda_end_layer > 0:
        argv.extend(["--coda-end-layer", str(coda_end_layer)])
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
