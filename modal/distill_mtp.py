"""Tier 1 DSpark K=7 MTP head distillation app against looped R5-A@300 L39 logits.

Stock NVIDIA Flare achieves 678 tok/s C1 on DeepSeek-V4.1-Flash because DSpark
speculatively drafts K=7 tokens/step (acceptance: 66–75% new code, 94.5% rewrite,
42–44% JSON, 16–19% prose). Because pass-2 recurrent looping shifts L39 output
distributions, this app distills the DSpark K=7 MTP head against looped R5-A@300
L39 logits using Top-K KL + Cross-Entropy distillation across coding, tool-use,
JSON, and prose prompts.

Two-phase cost-optimized Modal workflow (Tier 1 <= $300):
  - Phase A (extract, 4× H200): Run looped R5-A@300 consumer layers L21–L39
    (~262 GB FP8, ~65.5 GB/GPU) over cached L0–L20 states to save L39 hidden
    states + top-128 teacher logits (~1.0 wall-hr = 4.0 GPU-hrs).
  - Phase B (distill, 1× H200): Train the compact DSpark K=7 MTP draft head
    directly against cached L39 hidden states & top-K logits (~12.0 GPU-hrs;
    combined Phase A + Phase B = 16.0 GPU-hrs, ~$79 total).

Usage (local dry-run & synthetic forward/backward smoke test):
  python3 modal/distill_mtp.py --dry-run
  python3 modal/distill_mtp.py --local-smoke --max-steps 25
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal._sdk import HAS_REAL_MODAL_SDK, is_remote_launch_allowed, modal_sdk
from modal.config import (
    ADAPTER_REPO,
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    CHECKPOINTS_MOUNT_PATH,
    CHECKPOINTS_VOLUME_NAME,
    DEFAULT_ADAPTER_VARIANT,
    DEFAULT_MTP_DOMAIN_MIX,
    DS41_ARCH,
    HF_SECRET_NAME,
    HF_TOKEN_ENV_VAR,
    L20_CACHE_MOUNT_PATH,
    L20_CACHE_VOLUME_NAME,
    STOCK_DSPARK_ACCEPTANCE_REFERENCE,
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

app = modal_sdk.App("ds41-distill-mtp")

distill_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.47.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
    )
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


@dataclass(frozen=True)
class MTPDistillConfig:
    """Hyperparameters and resource settings for DSpark K=7 MTP distillation."""

    adapter_variant: str = DEFAULT_ADAPTER_VARIANT
    loop_depth: int = 2
    loopcd_omega: float = 0.0
    mtp_k: int = DS41_ARCH.mtp_draft_tokens  # K=7
    top_k_logits: int = 128
    temperature: float = 1.5
    kl_weight: float = 0.85
    ce_weight: float = 0.15
    horizon_decay: float = 0.85
    learning_rate: float = 3e-4
    max_steps: int = 1500
    batch_size: int = 16
    seq_len: int = 2048
    gpu_type: str = "H200"
    num_gpus: int = 1                 # Phase B (MTP head train) GPU count
    phase_a_num_gpus: int = 4         # Phase A (L21-L39 teacher extract) GPU count
    tier: int = 1
    domain_mix: Tuple[Tuple[str, float], ...] = tuple(DEFAULT_MTP_DOMAIN_MIX.items())


def validate_mtp_domains(domain_mix: Mapping[str, float]) -> None:
    """Verify coding, tool_use, json, and prose coverage in MTP distillation mix."""
    required = ("coding", "tool_use", "json", "prose")
    missing = [d for d in required if d not in domain_mix]
    if missing:
        raise ValueError(f"MTP distillation mix missing required domains: {missing}")
    total = sum(domain_mix.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"MTP domain_mix must sum to 1.0, got {total:.4f}")
    for d, v in domain_mix.items():
        if v <= 0.0:
            raise ValueError(f"MTP domain '{d}' must have positive weight, got {v}")


def horizon_weights(k: int = 7, decay: float = 0.85) -> np.ndarray:
    """Normalized exponential decay weights w_1..w_K over speculative draft horizons."""
    raw = np.array([decay**i for i in range(k)], dtype=np.float64)
    return raw / raw.sum()


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite value produced in matrix multiplication.")
    return out


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_log_softmax(x, axis=axis))


def compute_topk_kl_ce_loss_and_grad(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    target_ids: np.ndarray,
    *,
    top_k: int = 16,
    temperature: float = 1.5,
    kl_weight: float = 0.85,
    ce_weight: float = 0.15,
) -> Tuple[float, float, float, np.ndarray]:
    """Compute exact Top-K KL + Cross-Entropy loss and gradient w.r.t. ``student_logits``.

    Args:
      student_logits: shape ``[N, V]``
      teacher_logits: shape ``[N, V]`` (from looped R5-A@300 L39)
      target_ids: integer ground-truth next tokens of shape ``[N]``

    Returns:
      ``(total_loss, kl_loss, ce_loss, grad_student_logits)``
    """
    n_samples, vocab_size = student_logits.shape
    k_eff = min(top_k, vocab_size)
    tau = float(temperature)

    # Top-K teacher indices per position
    topk_idx = np.argpartition(teacher_logits, -k_eff, axis=-1)[:, -k_eff:]
    rows = np.arange(n_samples)[:, None]
    t_topk = teacher_logits[rows, topk_idx] / tau
    s_topk = student_logits[rows, topk_idx] / tau

    log_p_t = _log_softmax(t_topk, axis=-1)
    p_t = np.exp(log_p_t)
    log_q_s = _log_softmax(s_topk, axis=-1)
    q_s = np.exp(log_q_s)

    # KL(p_teacher || q_student) * tau^2
    kl_per_pos = np.sum(p_t * (log_p_t - log_q_s), axis=-1)
    kl_loss = float(np.mean(kl_per_pos) * (tau**2))

    # Gradient of tau^2 * KL w.r.t. s_topk_unscaled = tau * (q_s - p_t) / N
    grad_kl_full = np.zeros_like(student_logits, dtype=np.float64)
    grad_kl_topk = (tau * (q_s - p_t)) / float(n_samples)
    np.add.at(grad_kl_full, (rows, topk_idx), grad_kl_topk)

    # Standard cross-entropy against target_ids
    log_q_full = _log_softmax(student_logits, axis=-1)
    q_full = np.exp(log_q_full)
    ce_loss = float(-np.mean(log_q_full[np.arange(n_samples), target_ids]))

    grad_ce = q_full.copy()
    grad_ce[np.arange(n_samples), target_ids] -= 1.0
    grad_ce /= float(n_samples)

    total_loss = kl_weight * kl_loss + ce_weight * ce_loss
    grad_total = kl_weight * grad_kl_full + ce_weight * grad_ce
    return float(total_loss), kl_loss, ce_loss, grad_total


class SyntheticDSparkMTPHead:
    """Compact pure-NumPy DSpark K=7 MTP draft head with exact analytical backprop.

    Used for local unit tests and synthetic forward/backward verification without
    requiring PyTorch/GPU. Mirrors the multi-horizon architecture:
      - Shared residual projection from looped L39 hidden state ``h`` (with norm)
      - K=7 horizon-specific gated projections + shared vocab readout
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        vocab_size: int = 64,
        mtp_k: int = 7,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.mtp_k = mtp_k
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(hidden_dim)
        # Per-horizon projection W_h[k]: [D, D], b_h[k]: [D], readout W_out[k]: [D, V]
        self.w_proj = rng.normal(0.0, scale, size=(mtp_k, hidden_dim, hidden_dim)).astype(np.float64)
        self.b_proj = np.zeros((mtp_k, hidden_dim), dtype=np.float64)
        self.w_out = rng.normal(0.0, scale, size=(mtp_k, hidden_dim, vocab_size)).astype(np.float64)
        self.b_out = np.zeros((mtp_k, vocab_size), dtype=np.float64)

        # AdamW moment buffers
        self._step = 0
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}

    def _params(self) -> Dict[str, np.ndarray]:
        return {
            "w_proj": self.w_proj,
            "b_proj": self.b_proj,
            "w_out": self.w_out,
            "b_out": self.b_out,
        }

    def forward(self, l39_hidden: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Produce draft logits of shape ``[K, N, V]`` from L39 hidden states ``[N, D]``."""
        # Pre-norm for numerical stability
        rms = np.sqrt(np.mean(l39_hidden**2, axis=-1, keepdims=True) + 1e-6)
        h_norm = l39_hidden / rms  # [N, D]
        n = h_norm.shape[0]
        logits = np.empty((self.mtp_k, n, self.vocab_size), dtype=np.float64)
        pre_act = np.empty((self.mtp_k, n, self.hidden_dim), dtype=np.float64)
        act = np.empty((self.mtp_k, n, self.hidden_dim), dtype=np.float64)

        for k in range(self.mtp_k):
            z = _matmul(h_norm, self.w_proj[k]) + self.b_proj[k]
            # SiLU activation: z * sigmoid(z) + residual
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            a = z * sig + h_norm
            pre_act[k] = z
            act[k] = a
            logits[k] = _matmul(a, self.w_out[k]) + self.b_out[k]

        cache = {"h_norm": h_norm, "pre_act": pre_act, "act": act}
        return logits, cache

    def step_distill(
        self,
        l39_hidden: np.ndarray,
        teacher_logits: np.ndarray,
        target_ids: np.ndarray,
        *,
        lr: float = 2e-2,
        weight_decay: float = 1e-4,
        top_k: int = 16,
        temperature: float = 1.5,
        kl_weight: float = 0.85,
        ce_weight: float = 0.15,
        decay: float = 0.85,
    ) -> Dict[str, float]:
        """Execute one full forward + Top-K KL/CE loss + analytical backward + AdamW step."""
        student_logits, cache = self.forward(l39_hidden)
        h_weights = horizon_weights(self.mtp_k, decay=decay)

        grads = {k: np.zeros_like(v) for k, v in self._params().items()}
        total_loss = 0.0
        total_kl = 0.0
        total_ce = 0.0

        h_norm = cache["h_norm"]
        for k in range(self.mtp_k):
            loss_k, kl_k, ce_k, grad_logits_k = compute_topk_kl_ce_loss_and_grad(
                student_logits[k],
                teacher_logits[k],
                target_ids[k],
                top_k=top_k,
                temperature=temperature,
                kl_weight=kl_weight,
                ce_weight=ce_weight,
            )
            wk = float(h_weights[k])
            total_loss += wk * loss_k
            total_kl += wk * kl_k
            total_ce += wk * ce_k

            g_logits = wk * grad_logits_k  # [N, V]
            act_k = cache["act"][k]  # [N, D]
            grads["w_out"][k] = _matmul(act_k.T, g_logits)
            grads["b_out"][k] = np.sum(g_logits, axis=0)

            g_act = _matmul(g_logits, self.w_out[k].T)  # [N, D]
            z = cache["pre_act"][k]
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            dsilu = sig * (1.0 + z * (1.0 - sig))
            g_z = g_act * dsilu
            grads["w_proj"][k] = _matmul(h_norm.T, g_z)
            grads["b_proj"][k] = np.sum(g_z, axis=0)

        # AdamW update
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        grad_norm_sq = 0.0
        for name, param in self._params().items():
            g = grads[name]
            grad_norm_sq += float(np.sum(g * g))
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g * g)
            m_hat = self._m[name] / (1.0 - b1**self._step)
            v_hat = self._v[name] / (1.0 - b2**self._step)
            param *= 1.0 - lr * weight_decay
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return {
            "loss": float(total_loss),
            "kl_loss": float(total_kl),
            "ce_loss": float(total_ce),
            "grad_norm": math.sqrt(grad_norm_sq),
        }

    def evaluate_acceptance(
        self,
        l39_hidden: np.ndarray,
        teacher_logits: np.ndarray,
        domains: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Compute DSpark K=7 greedy top-1 match rate and expected accepted draft tokens."""
        student_logits, _ = self.forward(l39_hidden)
        s_top1 = np.argmax(student_logits, axis=-1)  # [K, N]
        t_top1 = np.argmax(teacher_logits, axis=-1)  # [K, N]
        matches = (s_top1 == t_top1).astype(np.float64)  # [K, N]

        # Prefix acceptance: token k is accepted only if 0..k all matched
        prefix_accept = np.cumprod(matches, axis=0)  # [K, N]
        expected_draft_accepted = float(np.mean(np.sum(prefix_accept, axis=0)))
        per_horizon = [round(float(np.mean(matches[k])), 4) for k in range(self.mtp_k)]
        overall_rate = round(float(np.mean(matches)), 4)

        domain_rates: Dict[str, float] = {}
        if domains is not None:
            dom_arr = np.asarray(list(domains))
            for d in sorted(set(domains)):
                mask = dom_arr == d
                domain_rates[d] = round(float(np.mean(matches[:, mask])), 4)

        return {
            "overall_token_accept_rate": overall_rate,
            "expected_accepted_draft_tokens": round(expected_draft_accepted, 4),
            "per_horizon_accept_rate": per_horizon,
            "domain_accept_rate": domain_rates,
        }


def run_synthetic_mtp_smoke_test(
    *,
    steps: int = 30,
    batch_size: int = 32,
    hidden_dim: int = 24,
    vocab_size: int = 48,
    mtp_k: int = 7,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run an end-to-end synthetic DSpark K=7 distillation smoke test locally."""
    rng = np.random.default_rng(seed)
    # Build synthetic looped R5-A@300 L39 teacher mapping over the 4 target domains
    domain_list = ["coding", "tool_use", "json", "prose"]
    sample_domains = [domain_list[i % len(domain_list)] for i in range(batch_size)]
    l39_hidden = rng.standard_normal((batch_size, hidden_dim)).astype(np.float64)

    # Smooth teacher projections representing looped R5-A@300 L39 logits
    teacher_w = rng.normal(0.0, 1.2 / math.sqrt(hidden_dim), size=(mtp_k, hidden_dim, vocab_size))
    teacher_logits = np.empty((mtp_k, batch_size, vocab_size), dtype=np.float64)
    for k in range(mtp_k):
        teacher_logits[k] = _matmul(l39_hidden, teacher_w[k])
    target_ids = np.argmax(teacher_logits, axis=-1)

    head = SyntheticDSparkMTPHead(
        hidden_dim=hidden_dim, vocab_size=vocab_size, mtp_k=mtp_k, seed=seed + 1
    )
    before_acc = head.evaluate_acceptance(l39_hidden, teacher_logits, domains=sample_domains)

    losses: List[float] = []
    grad_norms: List[float] = []
    for _ in range(steps):
        metrics = head.step_distill(
            l39_hidden,
            teacher_logits,
            target_ids,
            lr=0.05,
            top_k=16,
            temperature=1.5,
            kl_weight=0.85,
            ce_weight=0.15,
        )
        losses.append(metrics["loss"])
        grad_norms.append(metrics["grad_norm"])

    after_acc = head.evaluate_acceptance(l39_hidden, teacher_logits, domains=sample_domains)
    return {
        "steps": steps,
        "mtp_k": mtp_k,
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "loss_decreased": losses[-1] < losses[0],
        "all_grad_norms_finite": all(math.isfinite(g) and g > 0.0 for g in grad_norms),
        "acceptance_before": before_acc,
        "acceptance_after": after_acc,
        "stock_reference_bands": STOCK_DSPARK_ACCEPTANCE_REFERENCE,
    }


def estimate_distill_cost_and_vram(
    cfg: MTPDistillConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget, VRAMBudget, Dict[str, float]]:
    """Estimate combined Phase A (4× H200 extract) + Phase B (1× H200 train) cost & VRAM.

    Explicitly bills Phase A at ``phase_a_num_gpus * phase_a_wall_hours`` GPU-hours
    and Phase B at ``num_gpus * phase_b_wall_hours`` GPU-hours so ``distill_mtp.py``
    and ``cost.py`` (``mtp_teacher_extract`` + ``mtp_distill_train``) match exactly.
    """
    # Phase A (4x H200 reading cached L20 states through L21-L39): ~1.0 wall-hr for 1500-step dataset
    phase_a_wall_hours = round(min(1.5, max(0.15, cfg.max_steps / 1500.0)), 3)
    phase_a_gpu_hours = round(phase_a_wall_hours * cfg.phase_a_num_gpus, 3)

    # Phase B (1x H200 training compact DSpark K=7 head on cached L39 states): ~125 steps/hr/GPU
    phase_b_wall_hours = round(max(0.25, (cfg.max_steps / 125.0) / max(1, cfg.num_gpus)), 3)
    phase_b_gpu_hours = round(phase_b_wall_hours * cfg.num_gpus, 3)

    total_gpu_hours = round(phase_a_gpu_hours + phase_b_gpu_hours, 3)
    # Express combined GPU-hours cleanly as single-GPU equivalent hours at cfg.gpu_type rate
    estimate = estimate_job_cost(
        job_name="distill_mtp_k7",
        tier=cfg.tier,
        gpu_type=cfg.gpu_type,
        num_gpus=1,
        wall_hours=total_gpu_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
        storage_gb=40.0,
        storage_days=14.0,
    )
    phase_a_vram = estimate_vram_budget(
        workload="mtp_teacher_extract",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.phase_a_num_gpus,
        seq_len=cfg.seq_len,
        micro_batch_size=min(2, cfg.batch_size),
        max_loop_depth=cfg.loop_depth,
    )
    phase_b_vram = estimate_vram_budget(
        workload="mtp_distill_train",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        adapter_params_m=1200.0,
        seq_len=cfg.seq_len,
        micro_batch_size=min(4, cfg.batch_size),
        max_loop_depth=cfg.loop_depth,
    )
    phase_breakdown = {
        "phase_a_num_gpus": float(cfg.phase_a_num_gpus),
        "phase_a_wall_hours": phase_a_wall_hours,
        "phase_a_gpu_hours": phase_a_gpu_hours,
        "phase_b_num_gpus": float(cfg.num_gpus),
        "phase_b_wall_hours": phase_b_wall_hours,
        "phase_b_gpu_hours": phase_b_gpu_hours,
        "total_gpu_hours": total_gpu_hours,
    }
    return estimate, phase_a_vram, phase_b_vram, phase_breakdown


@app.function(
    image=distill_image,
    gpu="H200:4",
    cpu=32.0,
    memory=262144,
    timeout=4 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def extract_mtp_teacher_logits_remote(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    loop_depth: int = 2,
    top_k_logits: int = 128,
) -> Dict[str, Any]:
    """Phase A (4× H200): Extract looped R5-A@300 L39 hidden states & top-K logits from cached L20."""
    import torch  # imported inside Modal GPU container

    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Precomputed L20 cache not found at {cache_dir}. Run modal/precompute_l20.py first."
        )
    raise NotImplementedError(
        f"Connect Phase A L21–L39 teacher extractor (torch={torch.__version__}, "
        f"adapter={adapter_variant}, T={loop_depth}, top_k={top_k_logits})."
    )


@app.function(
    image=distill_image,
    gpu="H200:1",
    cpu=16.0,
    memory=131072,
    timeout=18 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def distill_mtp_remote(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    max_steps: int = 1500,
    learning_rate: float = 3e-4,
    temperature: float = 1.5,
) -> Dict[str, Any]:
    """Modal H200 remote function distilling DSpark K=7 head against R5-A@300 L39 logits."""
    import torch  # imported inside Modal GPU container

    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    out_dir = Path(CHECKPOINTS_MOUNT_PATH) / "mtp_distill" / adapter_variant
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Precomputed L20 cache not found at {cache_dir}. Run modal/precompute_l20.py first."
        )
    raise NotImplementedError(
        f"Connect PyTorch DSpark K=7 trainer to staged volumes (torch={torch.__version__}, "
        f"adapter={adapter_variant}, max_steps={max_steps}, lr={learning_rate}, tau={temperature})."
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 1 DSpark K=7 MTP head distillation against looped R5-A@300 L39 logits."
    )
    parser.add_argument("--adapter-variant", default=DEFAULT_ADAPTER_VARIANT)
    parser.add_argument("--loop-depth", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--kl-weight", type=float, default=0.85)
    parser.add_argument("--ce-weight", type=float, default=0.15)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    cfg = MTPDistillConfig(
        adapter_variant=args.adapter_variant,
        loop_depth=args.loop_depth,
        top_k_logits=args.top_k,
        temperature=args.temperature,
        kl_weight=args.kl_weight,
        ce_weight=args.ce_weight,
        max_steps=args.max_steps,
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        tier=1,
    )
    validate_mtp_domains(dict(cfg.domain_mix))
    estimate, phase_a_vram, phase_b_vram, phase_breakdown = estimate_distill_cost_and_vram(
        cfg,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(estimate, dry_run=args.dry_run or args.local_smoke)
    enforce_vram_budget(phase_a_vram)
    enforce_vram_budget(phase_b_vram)

    payload: Dict[str, Any] = {
        "app": app.name,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "adapter_repo": ADAPTER_REPO,
        "config": asdict(cfg),
        "dry_run": args.dry_run,
        "phase_breakdown": phase_breakdown,
        "cost_estimate": estimate.to_dict(),
        "vram_budget": phase_b_vram.to_dict(),
        "phase_a_vram_budget": phase_a_vram.to_dict(),
        "phase_b_vram_budget": phase_b_vram.to_dict(),
    }
    assert_no_secrets(payload, context="distill_mtp_plan")

    if args.local_smoke:
        smoke_steps = min(args.max_steps, 40)
        smoke = run_synthetic_mtp_smoke_test(steps=smoke_steps)
        payload["local_smoke"] = smoke
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(format_preflight_banner(estimate, phase_b_vram, dry_run=True, max_steps=args.max_steps))
            print(
                f"Local MTP K=7 smoke test ({smoke_steps} steps): "
                f"loss {smoke['initial_loss']:.4f} -> {smoke['final_loss']:.4f}, "
                f"accept {smoke['acceptance_before']['overall_token_accept_rate']:.2%} -> "
                f"{smoke['acceptance_after']['overall_token_accept_rate']:.2%} "
                f"(E[draft_acc]={smoke['acceptance_after']['expected_accepted_draft_tokens']:.2f}/7)"
            )
        return 0 if smoke["loss_decreased"] and smoke["all_grad_norms_finite"] else 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight_banner(estimate, phase_b_vram, dry_run=args.dry_run, max_steps=args.max_steps))
        print(
            f"  Phase A (Extract) : {cfg.phase_a_num_gpus}x {cfg.gpu_type} for {phase_breakdown['phase_a_wall_hours']:.2f}h "
            f"({phase_breakdown['phase_a_gpu_hours']:.2f} GPU-hrs, peak {phase_a_vram.peak_vram_per_gpu_gb:.1f}/{phase_a_vram.gpu_vram_gb:.0f} GB/GPU)"
        )
        print(
            f"  Phase B (Train)   : {cfg.num_gpus}x {cfg.gpu_type} for {phase_breakdown['phase_b_wall_hours']:.2f}h "
            f"({phase_breakdown['phase_b_gpu_hours']:.2f} GPU-hrs, peak {phase_b_vram.peak_vram_per_gpu_gb:.1f}/{phase_b_vram.gpu_vram_gb:.0f} GB/GPU)"
        )
        print(f"  Target Adapter    : {ADAPTER_REPO} ({cfg.adapter_variant}), T={cfg.loop_depth}, omega={cfg.loopcd_omega}")
        print(f"  DSpark Horizon    : K={cfg.mtp_k}, top_k={cfg.top_k_logits}, tau={cfg.temperature}, KL/CE={cfg.kl_weight}/{cfg.ce_weight}")
        print(f"  Domain Mix        : {dict(cfg.domain_mix)}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    extract_mtp_teacher_logits_remote.remote(
        adapter_variant=cfg.adapter_variant,
        loop_depth=cfg.loop_depth,
        top_k_logits=cfg.top_k_logits,
    )
    res = distill_mtp_remote.remote(
        adapter_variant=cfg.adapter_variant,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        temperature=cfg.temperature,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
