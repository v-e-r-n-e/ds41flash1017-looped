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
    states + top-128 teacher logits to ``/vol/l20-cache/mtp_teacher/``
    (~1.0 wall-hr = 4.0 GPU-hrs).
  - Phase B (distill, 1× H200): Train the compact DSpark K=7 MTP draft head
    directly against cached L39 hidden states & top-K logits with cosine LR,
    periodic checkpointing, and export to ``/vol/weights/distilled_mtp/``
    (~12.0 GPU-hrs; combined Phase A + Phase B = 16.0 GPU-hrs, ~$79 total).

Usage (local dry-run & synthetic forward/backward smoke test):
  python3 modal/distill_mtp.py --dry-run
  python3 modal/distill_mtp.py --local-smoke --max-steps 25
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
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
    )


_sdk_mod, _cfg_mod, _cost_mod = _import_local_modal_submodules()
HAS_REAL_MODAL_SDK = _sdk_mod.HAS_REAL_MODAL_SDK
is_remote_launch_allowed = _sdk_mod.is_remote_launch_allowed
modal_sdk = _sdk_mod.modal_sdk

ADAPTER_REPO = _cfg_mod.ADAPTER_REPO
BASE_MODEL_REPO = _cfg_mod.BASE_MODEL_REPO
BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
CHECKPOINTS_MOUNT_PATH = _cfg_mod.CHECKPOINTS_MOUNT_PATH
CHECKPOINTS_VOLUME_NAME = _cfg_mod.CHECKPOINTS_VOLUME_NAME
DEFAULT_ADAPTER_VARIANT = _cfg_mod.DEFAULT_ADAPTER_VARIANT
DEFAULT_MTP_DOMAIN_MIX = _cfg_mod.DEFAULT_MTP_DOMAIN_MIX
DS41_ARCH = _cfg_mod.DS41_ARCH
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
L20_CACHE_MOUNT_PATH = _cfg_mod.L20_CACHE_MOUNT_PATH
L20_CACHE_VOLUME_NAME = _cfg_mod.L20_CACHE_VOLUME_NAME
STOCK_DSPARK_ACCEPTANCE_REFERENCE = _cfg_mod.STOCK_DSPARK_ACCEPTANCE_REFERENCE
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

app = modal_sdk.App("ds41-distill-mtp")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

distill_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.47.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
    )
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/app"})
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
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
    checkpoint_every: int = 250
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


def cosine_lr_schedule(
    step: int,
    max_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 50,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate for 0-indexed ``step``."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if base_lr <= 0.0:
        raise ValueError(f"base_lr must be > 0, got {base_lr}")
    eff_warmup = min(max(0, warmup_steps), max(0, max_steps - 1))
    clamped_step = max(0, min(step, max_steps))
    if eff_warmup > 0 and clamped_step < eff_warmup:
        return base_lr * float(clamped_step + 1) / float(eff_warmup)
    denom = max(1, max_steps - eff_warmup)
    progress = min(1.0, float(clamped_step - eff_warmup) / float(denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def resolve_mtp_paths(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    *,
    weights_mount: str = WEIGHTS_MOUNT_PATH,
    l20_cache_mount: str = L20_CACHE_MOUNT_PATH,
    checkpoints_mount: str = CHECKPOINTS_MOUNT_PATH,
    base_revision: str = BASE_MODEL_REVISION,
) -> Dict[str, Path]:
    """Return canonical Modal Volume paths for Phase A teacher cache and Phase B distilled MTP export."""
    return {
        "base_dir": Path(weights_mount) / "base" / base_revision,
        "adapter_dir": Path(weights_mount) / "adapters" / adapter_variant,
        "l20_cache_dir": Path(l20_cache_mount) / base_revision,
        "teacher_dir": Path(l20_cache_mount) / "mtp_teacher" / adapter_variant,
        "checkpoint_dir": Path(checkpoints_mount) / "mtp_distill" / adapter_variant,
        "distilled_weights_dir": Path(weights_mount) / "distilled_mtp" / adapter_variant,
    }


def build_teacher_shard_plan(
    l20_shard_names: Sequence[str],
    *,
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    loop_depth: int = 2,
    top_k_logits: int = 128,
) -> Dict[str, Any]:
    """Map input L20 cache shards to deterministic Phase A teacher shard output filenames."""
    pairs = [
        {
            "index": idx,
            "l20_shard": name,
            "teacher_shard": f"teacher_shard_{idx:05d}.safetensors",
            "meta_name": f"teacher_shard_{idx:05d}.meta.json",
        }
        for idx, name in enumerate(sorted(l20_shard_names))
    ]
    return {
        "adapter_variant": adapter_variant,
        "loop_depth": loop_depth,
        "top_k_logits": top_k_logits,
        "num_shards": len(pairs),
        "shards": pairs,
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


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
    for step_idx in range(steps):
        lr_step = cosine_lr_schedule(step_idx, steps, base_lr=0.05, warmup_steps=min(5, steps // 5))
        metrics = head.step_distill(
            l39_hidden,
            teacher_logits,
            target_ids,
            lr=lr_step,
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


def _load_safetensors_dir(directory: Path) -> Dict[str, Any]:
    """Load all ``*.safetensors`` files under ``directory`` into a flat CPU tensor dict."""
    from safetensors.torch import load_file

    tensors: Dict[str, Any] = {}
    if not directory.exists():
        return tensors
    for sf in sorted(directory.rglob("*.safetensors")):
        loaded = load_file(str(sf), device="cpu")
        tensors.update(loaded)
    return tensors


def _apply_lora_deltas_for_layer(
    layer_module: Any,
    layer_idx: int,
    lora_tensors: Mapping[str, Any],
    *,
    lora_scale: float,
    device: str,
    dtype: Any,
) -> List[Any]:
    """Attach forward hooks applying Core/Coda LoRA deltas to matching linear submodules of a layer."""
    import torch

    hooks: List[Any] = []
    # Pair lora_A / lora_B tensors matching layer_idx
    a_keys = [
        k for k in lora_tensors.keys()
        if f".{layer_idx}." in k and (k.endswith(".lora_A.weight") or k.endswith(".lora_a"))
    ]
    for a_key in a_keys:
        if a_key.endswith(".lora_A.weight"):
            b_key = a_key[:-len(".lora_A.weight")] + ".lora_B.weight"
            prefix_part = a_key[:-len(".lora_A.weight")]
        else:
            b_key = a_key[:-len(".lora_a")] + ".lora_b"
            prefix_part = a_key[:-len(".lora_a")]
        if b_key not in lora_tensors:
            continue
        sub_path = prefix_part.split(f".{layer_idx}.")[-1]
        target_mod = layer_module
        resolved = True
        for attr in sub_path.split("."):
            if not hasattr(target_mod, attr):
                resolved = False
                break
            target_mod = getattr(target_mod, attr)
        if not resolved:
            continue

        mat_a = lora_tensors[a_key].to(device=device, dtype=dtype)
        mat_b = lora_tensors[b_key].to(device=device, dtype=dtype)

        def _make_hook(a_w: Any, b_w: Any, scale: float) -> Any:
            def _hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> Any:
                x = inputs[0]
                if a_w.shape[1] == x.shape[-1]:
                    delta = torch.nn.functional.linear(torch.nn.functional.linear(x, a_w), b_w)
                else:
                    delta = (x @ a_w) @ b_w
                return output + scale * delta

            return _hook

        hooks.append(target_mod.register_forward_hook(_make_hook(mat_a, mat_b, lora_scale)))
    return hooks


def _apply_workspace_entry_gate(
    anchor: Any,
    state: Any,
    entry_tensors: Mapping[str, Any],
) -> Any:
    """Apply R5-A zero-init workspace EntryGate ``g(anchor, state)`` between recurrent passes."""
    import torch

    if not entry_tensors:
        return state
    down_w = next((v for k, v in entry_tensors.items() if "down" in k or "w1" in k or "proj_in" in k), None)
    up_w = next((v for k, v in entry_tensors.items() if "up" in k or "w2" in k or "proj_out" in k), None)
    alpha = next((v for k, v in entry_tensors.items() if "alpha" in k or "gate" in k), None)
    if down_w is None or up_w is None:
        return state

    diff = (anchor - state).reshape(state.shape[0], state.shape[1], -1)
    dev, dt = diff.device, diff.dtype
    dw = down_w.to(device=dev, dtype=dt)
    uw = up_w.to(device=dev, dtype=dt)
    if dw.shape[1] == diff.shape[-1]:
        mid = torch.nn.functional.silu(torch.nn.functional.linear(diff, dw))
        gated = torch.nn.functional.linear(mid, uw)
    else:
        mid = torch.nn.functional.silu(diff @ dw)
        gated = mid @ uw
    scale = torch.tanh(alpha.to(device=dev, dtype=dt)).reshape(-1)[0] if alpha is not None else 1.0
    return state + scale * gated.view_as(state)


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
    loopcd_omega: float = 0.0,
    max_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Phase A (4× H200): Run looped R5-A@300 L21–L39 over cached L20 shards and save Top-K teacher logits.

    Writes sharded ``teacher_shard_XXXXX.safetensors`` (containing ``l39_hidden``,
    ``topk_logits``, ``topk_indices``, ``target_ids``, ``sample_offsets``) plus a
    resumable SHA-256 ``teacher_manifest.json`` into ``/vol/l20-cache/mtp_teacher/<adapter_variant>/``,
    committing ``l20_cache_volume`` after every shard so preemption loses at most 1 shard.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file as load_safetensors
    from safetensors.torch import save_file as save_safetensors
    from transformers import AutoConfig, AutoModelForCausalLM

    paths = resolve_mtp_paths(adapter_variant)
    base_dir = paths["base_dir"]
    adapter_dir = paths["adapter_dir"]
    l20_cache_dir = paths["l20_cache_dir"]
    teacher_dir = paths["teacher_dir"]
    teacher_dir.mkdir(parents=True, exist_ok=True)

    if not l20_cache_dir.exists():
        raise FileNotFoundError(
            f"Precomputed L20 cache not found at {l20_cache_dir}. Run modal/precompute_l20.py first."
        )
    if not base_dir.exists():
        raise FileNotFoundError(
            f"Staged base weights not found at {base_dir}. Run modal/volume_stage.py first."
        )

    # Discover L20 shards (from manifest or directory scan)
    l20_manifest_path = l20_cache_dir / "l20_manifest.json"
    if l20_manifest_path.exists():
        l20_manifest = json.loads(l20_manifest_path.read_text(encoding="utf-8"))
        l20_shard_names = sorted(l20_manifest.get("shards", {}).keys())
    else:
        l20_shard_names = sorted(
            p.name for p in l20_cache_dir.iterdir() if p.suffix in (".safetensors", ".npz")
        )
    if not l20_shard_names:
        raise FileNotFoundError(f"No L20 shards found in {l20_cache_dir}.")

    plan = build_teacher_shard_plan(
        l20_shard_names,
        adapter_variant=adapter_variant,
        loop_depth=loop_depth,
        top_k_logits=top_k_logits,
    )

    teacher_manifest_path = teacher_dir / "teacher_manifest.json"
    existing_teacher_shards: Dict[str, Any] = {}
    if teacher_manifest_path.exists():
        existing_teacher_shards = json.loads(teacher_manifest_path.read_text(encoding="utf-8")).get("shards", {})

    # Load adapter config + weights (loop.json, entry.safetensors, core/, coda/)
    loop_cfg: Dict[str, Any] = {}
    if (adapter_dir / "loop.json").exists():
        loop_cfg = json.loads((adapter_dir / "loop.json").read_text(encoding="utf-8"))
    lora_rank = float(loop_cfg.get("lora_rank", 16))
    lora_alpha = float(loop_cfg.get("lora_alpha", 32.0))
    lora_scale = lora_alpha / max(1.0, lora_rank)
    entry_tensors = (
        load_safetensors(str(adapter_dir / "entry.safetensors"), device="cpu")
        if (adapter_dir / "entry.safetensors").exists()
        else {}
    )
    core_lora_tensors = _load_safetensors_dir(adapter_dir / "core")
    coda_lora_tensors = _load_safetensors_dir(adapter_dir / "coda")

    # Build meta skeleton & materialize ONLY consumer layers L21..L39 + norm + lm_head across 4x H200
    num_devices = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    devices = [f"cuda:{i}" for i in range(num_devices)] if torch.cuda.is_available() else ["cpu"]
    compute_dtype = torch.bfloat16

    model_cfg = AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True, local_files_only=True)
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = {
            k: base_dir / v
            for k, v in json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {}).items()
        }
    else:
        weight_map = {}
        for sf in sorted(base_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = sf

    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(model_cfg, trust_remote_code=True)
    backbone = getattr(skeleton, "model", skeleton)
    layers = backbone.layers
    final_norm = getattr(backbone, "norm", None)
    lm_head = getattr(skeleton, "lm_head", None)
    rotary_emb = getattr(backbone, "rotary_emb", None)

    consumer_start = min(DS41_ARCH.consumer_start, len(layers) - 1)
    consumer_end = min(DS41_ARCH.consumer_end, len(layers) - 1)
    consumer_indices = list(range(consumer_start, consumer_end + 1))

    def _load_prefix(module: Any, prefix: str, target_dev: str) -> None:
        by_file: Dict[Path, List[Tuple[str, str]]] = {}
        for full_k, fpath in weight_map.items():
            if full_k.startswith(prefix):
                by_file.setdefault(fpath, []).append((full_k, full_k[len(prefix) :]))
        sd: Dict[str, Any] = {}
        for fpath, pairs in by_file.items():
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                for full_k, rel_k in pairs:
                    t = sf.get_tensor(full_k)
                    if t.is_floating_point() and t.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                        t = t.to(dtype=compute_dtype)
                    sd[rel_k] = t.to(device=target_dev, non_blocking=True)
        module.load_state_dict(sd, strict=False, assign=True)
        module.to(device=target_dev)
        module.eval()

    layer_device: Dict[int, str] = {}
    for pos, layer_idx in enumerate(consumer_indices):
        dev = devices[(pos * len(devices)) // max(1, len(consumer_indices))]
        layer_device[layer_idx] = dev
        _load_prefix(layers[layer_idx], f"model.layers.{layer_idx}.", dev)

    head_device = devices[-1]
    if final_norm is not None:
        _load_prefix(final_norm, "model.norm.", head_device)
    if lm_head is not None:
        _load_prefix(lm_head, "lm_head.", head_device)
    if rotary_emb is not None:
        _load_prefix(rotary_emb, "model.rotary_emb.", devices[0])

    # Attach Coda LoRA hooks permanently for L36..L39 when loop_depth > 1
    coda_hooks: List[Any] = []
    if loop_depth > 1:
        for l_idx in range(DS41_ARCH.coda_start, consumer_end + 1):
            if l_idx in layer_device:
                coda_hooks.extend(
                    _apply_lora_deltas_for_layer(
                        layers[l_idx],
                        l_idx,
                        coda_lora_tensors,
                        lora_scale=lora_scale,
                        device=layer_device[l_idx],
                        dtype=compute_dtype,
                    )
                )

    def _run_layer_range(h_in: Any, start_idx: int, end_idx: int) -> Any:
        h = h_in
        bsz, seq_len = h.shape[0], h.shape[1]
        for l_idx in range(start_idx, end_idx + 1):
            if l_idx not in layer_device:
                continue
            dev = layer_device[l_idx]
            h = h.to(device=dev, dtype=compute_dtype, non_blocking=True)
            pos_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            causal = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=dev, dtype=compute_dtype),
                diagonal=1,
            ).unsqueeze(0).unsqueeze(0)
            kwargs: Dict[str, Any] = {
                "attention_mask": causal,
                "position_ids": pos_ids,
                "use_cache": False,
            }
            if rotary_emb is not None:
                rot_dev = next(rotary_emb.parameters(), torch.empty(0, device=dev)).device
                pos_emb = rotary_emb(h.to(rot_dev), pos_ids.to(rot_dev))
                kwargs["position_embeddings"] = tuple(t.to(dev) for t in pos_emb) if isinstance(pos_emb, tuple) else pos_emb.to(dev)
            try:
                out = layers[l_idx](h, **kwargs)
            except TypeError:
                kwargs.pop("position_embeddings", None)
                out = layers[l_idx](h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return h

    extracted_this_run = 0
    skipped_verified = 0
    total_tokens_extracted = 0

    try:
        for entry in plan["shards"]:
            t_shard_name = entry["teacher_shard"]
            t_meta_name = entry["meta_name"]
            t_shard_path = teacher_dir / t_shard_name
            t_meta_path = teacher_dir / t_meta_name

            prev = existing_teacher_shards.get(t_shard_name)
            if (
                prev is not None
                and t_shard_path.exists()
                and t_meta_path.exists()
                and _sha256_file(t_shard_path) == prev.get("sha256")
            ):
                skipped_verified += 1
                continue
            if max_shards is not None and extracted_this_run >= max_shards:
                break

            l20_path = l20_cache_dir / entry["l20_shard"]
            if l20_path.suffix == ".safetensors":
                loaded = load_safetensors(str(l20_path), device="cpu")
                l20_states = loaded["l20_states"].to(dtype=compute_dtype)
                input_ids = loaded["input_ids"].to(dtype=torch.int32)
                sample_offsets = loaded["sample_offsets"].to(dtype=torch.int64)
            else:
                npz = np.load(l20_path)
                l20_states = torch.from_numpy(npz["l20_states"]).to(dtype=compute_dtype)
                input_ids = torch.from_numpy(npz["input_ids"]).to(dtype=torch.int32)
                sample_offsets = torch.from_numpy(npz["sample_offsets"]).to(dtype=torch.int64)

            l39_hidden_chunks: List[Any] = []
            topk_vals_chunks: List[Any] = []
            topk_idx_chunks: List[Any] = []
            target_chunks: List[Any] = []
            out_offsets: List[int] = [0]
            running_n = 0

            with torch.inference_mode():
                num_seqs = int(sample_offsets.numel() - 1)
                for s_i in range(num_seqs):
                    s0 = int(sample_offsets[s_i].item())
                    s1 = int(sample_offsets[s_i + 1].item())
                    if s1 - s0 < 2:
                        continue
                    seq_l20 = l20_states[s0:s1]  # [S, 4, D]
                    seq_ids = input_ids[s0:s1]   # [S]
                    # Collapse 4-stream state for standard transformer consumer layers when hidden_size matches
                    h = (
                        seq_l20.mean(dim=1).unsqueeze(0)
                        if seq_l20.ndim == 3
                        else seq_l20.unsqueeze(0)
                    )  # [1, S, D]

                    # L21..L23 consumer prefix
                    h = _run_layer_range(h, consumer_start, min(DS41_ARCH.loop_core_start - 1, consumer_end))
                    anchor = h.clone()

                    # Pass 0 through L24..L35 (base weights)
                    h = _run_layer_range(h, DS41_ARCH.loop_core_start, min(DS41_ARCH.loop_core_end, consumer_end))
                    h_prev = h.clone()

                    # Passes 1..T-1 through L24..L35 with EntryGate + Core LoRA
                    if loop_depth > 1:
                        core_hooks: List[Any] = []
                        try:
                            for l_idx in range(DS41_ARCH.loop_core_start, min(DS41_ARCH.loop_core_end, consumer_end) + 1):
                                if l_idx in layer_device:
                                    core_hooks.extend(
                                        _apply_lora_deltas_for_layer(
                                            layers[l_idx],
                                            l_idx,
                                            core_lora_tensors,
                                            lora_scale=lora_scale,
                                            device=layer_device[l_idx],
                                            dtype=compute_dtype,
                                        )
                                    )
                            for _p in range(1, loop_depth):
                                h_prev = h.clone()
                                h = _apply_workspace_entry_gate(anchor.to(h.device), h, entry_tensors)
                                h = _run_layer_range(
                                    h, DS41_ARCH.loop_core_start, min(DS41_ARCH.loop_core_end, consumer_end)
                                )
                        finally:
                            for hk in core_hooks:
                                hk.remove()

                        if loopcd_omega != 0.0:
                            h = h + float(loopcd_omega) * (h - h_prev.to(h.device))

                    # L36..L39 Coda readout + final norm + LM head
                    h = _run_layer_range(h, DS41_ARCH.coda_start, consumer_end)
                    h = h.to(device=head_device, dtype=compute_dtype)
                    if final_norm is not None:
                        h = final_norm(h)
                    logits = lm_head(h) if lm_head is not None else h  # [1, S, V]

                    # Align positions 0..S-2 predicting next tokens 1..S-1
                    h_pos = h[0, :-1].contiguous()
                    logits_pos = logits[0, :-1].float()
                    k_eff = min(top_k_logits, int(logits_pos.shape[-1]))
                    top_v, top_i = torch.topk(logits_pos, k=k_eff, dim=-1)

                    l39_hidden_chunks.append(h_pos.to(dtype=torch.bfloat16).cpu())
                    topk_vals_chunks.append(top_v.to(dtype=torch.bfloat16).cpu())
                    topk_idx_chunks.append(top_i.to(dtype=torch.int32).cpu())
                    target_chunks.append(seq_ids[1:].to(dtype=torch.int32).cpu())
                    running_n += int(h_pos.shape[0])
                    out_offsets.append(running_n)

            if not l39_hidden_chunks:
                continue

            l39_all = torch.cat(l39_hidden_chunks, dim=0).contiguous()
            vals_all = torch.cat(topk_vals_chunks, dim=0).contiguous()
            idx_all = torch.cat(topk_idx_chunks, dim=0).contiguous()
            tgt_all = torch.cat(target_chunks, dim=0).contiguous()
            off_all = torch.tensor(out_offsets, dtype=torch.int64)

            tmp_shard = teacher_dir / f".{t_shard_name}.tmp"
            save_safetensors(
                {
                    "l39_hidden": l39_all,
                    "topk_logits": vals_all,
                    "topk_indices": idx_all,
                    "target_ids": tgt_all,
                    "sample_offsets": off_all,
                },
                str(tmp_shard),
            )
            tmp_shard.replace(t_shard_path)

            t_meta = {
                "teacher_shard": t_shard_name,
                "source_l20_shard": entry["l20_shard"],
                "adapter_variant": adapter_variant,
                "loop_depth": loop_depth,
                "loopcd_omega": loopcd_omega,
                "top_k_logits": int(vals_all.shape[-1]),
                "num_positions": int(l39_all.shape[0]),
                "hidden_size": int(l39_all.shape[-1]),
                "size_bytes": t_shard_path.stat().st_size,
                "sha256": _sha256_file(t_shard_path),
            }
            tmp_meta = t_meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(t_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp_meta.replace(t_meta_path)

            existing_teacher_shards[t_shard_name] = t_meta
            manifest = {
                "schema_version": 1,
                "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "base_repo": BASE_MODEL_REPO,
                "base_revision": BASE_MODEL_REVISION,
                "adapter_repo": ADAPTER_REPO,
                "adapter_variant": adapter_variant,
                "loop_depth": loop_depth,
                "top_k_logits": top_k_logits,
                "completed_shards": len(existing_teacher_shards),
                "total_shards_planned": plan["num_shards"],
                "shards": existing_teacher_shards,
            }
            assert_no_secrets(manifest, context="mtp_teacher_manifest")
            tmp_manifest = teacher_manifest_path.with_suffix(".json.tmp")
            tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp_manifest.replace(teacher_manifest_path)

            l20_cache_volume.commit()
            extracted_this_run += 1
            total_tokens_extracted += int(l39_all.shape[0])
    finally:
        for hk in coda_hooks:
            hk.remove()

    return {
        "status": "ok",
        "phase": "A_extract_teacher_logits",
        "teacher_dir": str(teacher_dir),
        "adapter_variant": adapter_variant,
        "loop_depth": loop_depth,
        "top_k_logits": top_k_logits,
        "extracted_this_run": extracted_this_run,
        "skipped_verified": skipped_verified,
        "completed_shards": len(existing_teacher_shards),
        "total_tokens_extracted": total_tokens_extracted,
        "manifest_path": str(teacher_manifest_path),
    }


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
    kl_weight: float = 0.85,
    ce_weight: float = 0.15,
    mtp_k: int = DS41_ARCH.mtp_draft_tokens,
    horizon_decay: float = 0.85,
    batch_size: int = 2048,
    checkpoint_every: int = 250,
) -> Dict[str, Any]:
    """Phase B (1× H200): PyTorch KL+CE distillation of K=7 DSpark MTP head with cosine LR.

    Reads Phase A teacher shards from ``/vol/l20-cache/mtp_teacher/<adapter_variant>/``,
    trains a K=7 multi-horizon DSpark draft head using Top-K KL + CE loss with linear
    warmup + cosine LR decay, checkpoints every ``checkpoint_every`` steps onto
    ``/vol/checkpoints/mtp_distill/<adapter_variant>/``, and saves final distilled
    weights + metrics JSON to ``/vol/weights/distilled_mtp/<adapter_variant>/``.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file as load_safetensors
    from safetensors.torch import save_file as save_safetensors

    paths = resolve_mtp_paths(adapter_variant)
    teacher_dir = paths["teacher_dir"]
    ckpt_dir = paths["checkpoint_dir"]
    distilled_dir = paths["distilled_weights_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    distilled_dir.mkdir(parents=True, exist_ok=True)

    if not teacher_dir.exists():
        raise FileNotFoundError(
            f"Phase A teacher logits not found at {teacher_dir}. Run Phase A extraction first."
        )

    teacher_files = sorted(teacher_dir.glob("teacher_shard_*.safetensors"))
    if not teacher_files:
        raise FileNotFoundError(f"No teacher_shard_*.safetensors files found in {teacher_dir}.")

    # Inspect dimensions from first teacher shard
    first = load_safetensors(str(teacher_files[0]), device="cpu")
    hidden_size = int(first["l39_hidden"].shape[-1])
    vocab_size = DS41_ARCH.vocab_size
    cfg_path = paths["base_dir"] / "config.json"
    if cfg_path.exists():
        base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab_size = int(base_cfg.get("vocab_size", vocab_size))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class TorchDSparkMTPHead(nn.Module):
        """K=7 horizon-conditioned DSpark MTP draft head with RMSNorm + SiLU residual blocks."""

        def __init__(self, d_model: int, v_size: int, k_horizons: int) -> None:
            super().__init__()
            self.d_model = d_model
            self.vocab_size = v_size
            self.k_horizons = k_horizons
            self.norm_weight = nn.Parameter(torch.ones(d_model))
            self.horizon_projs = nn.ModuleList(
                [nn.Linear(d_model, d_model, bias=True) for _ in range(k_horizons)]
            )
            self.lm_head = nn.Linear(d_model, v_size, bias=False)

        def rms_norm(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (x.float() * rms).to(x.dtype) * self.norm_weight.to(x.dtype)

        def forward_horizon(self, h_norm: torch.Tensor, horizon_idx: int) -> torch.Tensor:
            z = self.horizon_projs[horizon_idx](h_norm)
            a = F.silu(z) + h_norm
            return self.lm_head(a)

    model = TorchDSparkMTPHead(hidden_size, vocab_size, mtp_k).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=1e-2)

    # Resume from latest checkpoint if available
    start_step = 0
    existing_ckpts = sorted(ckpt_dir.glob("step_*"))
    if existing_ckpts:
        latest_ckpt = existing_ckpts[-1]
        weights_file = latest_ckpt / "mtp_head.safetensors"
        state_file = latest_ckpt / "trainer_state.pt"
        if weights_file.exists():
            model.load_state_dict(load_safetensors(str(weights_file), device=device), strict=True)
        if state_file.exists():
            st = torch.load(str(state_file), map_location=device, weights_only=True)
            start_step = int(st.get("step", 0))
            if "optimizer" in st:
                optimizer.load_state_dict(st["optimizer"])

    h_weights = torch.tensor(horizon_weights(mtp_k, decay=horizon_decay), device=device, dtype=torch.float32)
    tau = float(temperature)
    warmup_steps = min(50, max(1, max_steps // 10))

    loss_history: List[float] = []
    kl_history: List[float] = []
    ce_history: List[float] = []
    checkpoints_written: List[str] = []

    shard_cursor = 0
    cached_shard: Optional[Dict[str, Any]] = None
    pos_cursor = 0

    def _next_batch(n_positions: int) -> Tuple[Any, Any, Any, Any]:
        nonlocal shard_cursor, cached_shard, pos_cursor
        if cached_shard is None or pos_cursor + n_positions + mtp_k >= cached_shard["l39_hidden"].shape[0]:
            sf_path = teacher_files[shard_cursor % len(teacher_files)]
            shard_cursor += 1
            cached_shard = load_safetensors(str(sf_path), device="cpu")
            pos_cursor = 0
        max_n = int(cached_shard["l39_hidden"].shape[0]) - mtp_k
        take = max(1, min(n_positions, max_n - pos_cursor))
        s0, s1 = pos_cursor, pos_cursor + take
        pos_cursor = s1
        return (
            cached_shard["l39_hidden"][s0:s1],
            cached_shard["topk_logits"][s0 : s1 + mtp_k],
            cached_shard["topk_indices"][s0 : s1 + mtp_k],
            cached_shard["target_ids"][s0 : s1 + mtp_k],
        )

    model.train()
    for step in range(start_step, max_steps):
        lr_now = cosine_lr_schedule(step, max_steps, learning_rate, warmup_steps=warmup_steps, min_lr_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        h_cpu, topk_v_cpu, topk_i_cpu, tgt_cpu = _next_batch(batch_size)
        h_in = h_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        topk_v_all = topk_v_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
        topk_i_all = topk_i_cpu.to(device=device, dtype=torch.long, non_blocking=True)
        tgt_all = tgt_cpu.to(device=device, dtype=torch.long, non_blocking=True)
        n_tok = h_in.shape[0]

        optimizer.zero_grad(set_to_none=True)
        h_norm = model.rms_norm(h_in)

        step_loss = torch.zeros((), device=device, dtype=torch.float32)
        step_kl = 0.0
        step_ce = 0.0

        for k in range(mtp_k):
            t_vals = topk_v_all[k : k + n_tok]   # [N, top_k]
            t_idx = topk_i_all[k : k + n_tok]    # [N, top_k]
            y_k = tgt_all[k : k + n_tok]         # [N]

            s_logits = model.forward_horizon(h_norm, k).float()  # [N, V]
            s_topk = torch.gather(s_logits, dim=-1, index=t_idx)  # [N, top_k]

            log_p_t = F.log_softmax(t_vals / tau, dim=-1)
            p_t = log_p_t.exp()
            log_q_s = F.log_softmax(s_topk / tau, dim=-1)
            kl_k = torch.sum(p_t * (log_p_t - log_q_s), dim=-1).mean() * (tau**2)
            ce_k = F.cross_entropy(s_logits, y_k)

            wk = h_weights[k]
            step_loss = step_loss + wk * (kl_weight * kl_k + ce_weight * ce_k)
            step_kl += float((wk * kl_k).detach().item())
            step_ce += float((wk * ce_k).detach().item())

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_history.append(float(step_loss.detach().item()))
        kl_history.append(step_kl)
        ce_history.append(step_ce)

        # Periodic checkpointing every N steps
        if checkpoint_every > 0 and ((step + 1) % checkpoint_every == 0):
            step_ckpt_dir = ckpt_dir / f"step_{step + 1:06d}"
            step_ckpt_dir.mkdir(parents=True, exist_ok=True)
            tmp_w = step_ckpt_dir / ".mtp_head.safetensors.tmp"
            save_safetensors({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp_w))
            tmp_w.replace(step_ckpt_dir / "mtp_head.safetensors")
            torch.save({"step": step + 1, "optimizer": optimizer.state_dict()}, str(step_ckpt_dir / "trainer_state.pt"))
            checkpoints_volume.commit()
            checkpoints_written.append(str(step_ckpt_dir))

    # Evaluate final K=7 greedy acceptance on a validation slice
    model.eval()
    h_val_cpu, topk_val_v, topk_val_i, _ = _next_batch(min(batch_size, 1024))
    with torch.inference_mode():
        h_val = model.rms_norm(h_val_cpu.to(device=device, dtype=torch.bfloat16))
        n_val = h_val.shape[0]
        matches_per_k: List[Any] = []
        per_horizon_acc: List[float] = []
        for k in range(mtp_k):
            s_top1 = model.forward_horizon(h_val, k).argmax(dim=-1)
            t_top1 = topk_val_i[k : k + n_val, 0].to(device=device, dtype=torch.long)
            m_k = (s_top1 == t_top1).float()
            matches_per_k.append(m_k)
            per_horizon_acc.append(round(float(m_k.mean().item()), 4))
        stacked = torch.stack(matches_per_k, dim=0)  # [K, N]
        prefix_acc = torch.cumprod(stacked, dim=0)
        expected_accepted = round(float(prefix_acc.sum(dim=0).mean().item()), 4)
        overall_acc = round(float(stacked.mean().item()), 4)

    # Save final distilled weights + config + metrics to /vol/weights/distilled_mtp/<adapter_variant>/
    final_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    tmp_final = distilled_dir / ".mtp_head.safetensors.tmp"
    save_safetensors(final_state, str(tmp_final))
    final_weights_path = distilled_dir / "mtp_head.safetensors"
    tmp_final.replace(final_weights_path)

    head_cfg = {
        "schema_version": 1,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "adapter_repo": ADAPTER_REPO,
        "adapter_variant": adapter_variant,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "mtp_k": mtp_k,
        "dtype": "bfloat16",
        "sha256": _sha256_file(final_weights_path),
    }
    (distilled_dir / "config.json").write_text(json.dumps(head_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metrics_payload: Dict[str, Any] = {
        "status": "ok",
        "phase": "B_distill_mtp_k7",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adapter_variant": adapter_variant,
        "steps_completed": max_steps,
        "resumed_from_step": start_step,
        "learning_rate": learning_rate,
        "temperature": temperature,
        "kl_weight": kl_weight,
        "ce_weight": ce_weight,
        "mtp_k": mtp_k,
        "initial_loss": round(loss_history[0], 6) if loss_history else None,
        "final_loss": round(loss_history[-1], 6) if loss_history else None,
        "final_kl_loss": round(kl_history[-1], 6) if kl_history else None,
        "final_ce_loss": round(ce_history[-1], 6) if ce_history else None,
        "overall_token_accept_rate": overall_acc,
        "expected_accepted_draft_tokens": expected_accepted,
        "per_horizon_accept_rate": per_horizon_acc,
        "distilled_weights_path": str(final_weights_path),
        "checkpoints_written": checkpoints_written,
    }
    assert_no_secrets(metrics_payload, context="mtp_distill_metrics")
    metrics_path = distilled_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Mirror final export into checkpoints volume as well and commit both volumes durably
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_safetensors(final_state, str(ckpt_dir / "mtp_head.safetensors"))
    weights_volume.commit()
    checkpoints_volume.commit()

    return metrics_payload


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
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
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
        checkpoint_every=args.checkpoint_every,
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

    mtp_paths = {k: str(v) for k, v in resolve_mtp_paths(cfg.adapter_variant).items()}
    payload: Dict[str, Any] = {
        "app": app.name,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "adapter_repo": ADAPTER_REPO,
        "paths": mtp_paths,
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
        print(f"  Output Paths      : teacher={mtp_paths['teacher_dir']}, weights={mtp_paths['distilled_weights_dir']}")
        print(f"  Domain Mix        : {dict(cfg.domain_mix)}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        phase_a_res = extract_mtp_teacher_logits_remote.remote(
            adapter_variant=cfg.adapter_variant,
            loop_depth=cfg.loop_depth,
            top_k_logits=cfg.top_k_logits,
            loopcd_omega=cfg.loopcd_omega,
        )
        phase_b_res = distill_mtp_remote.remote(
            adapter_variant=cfg.adapter_variant,
            max_steps=cfg.max_steps,
            learning_rate=cfg.learning_rate,
            temperature=cfg.temperature,
            kl_weight=cfg.kl_weight,
            ce_weight=cfg.ce_weight,
            mtp_k=cfg.mtp_k,
            horizon_decay=cfg.horizon_decay,
            checkpoint_every=cfg.checkpoint_every,
        )
    print(json.dumps({"phase_a": phase_a_res, "phase_b": phase_b_res}, indent=2))
    return 0


@app.local_entrypoint()
def modal_entrypoint(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    loop_depth: int = 2,
    top_k: int = 128,
    temperature: float = 1.5,
    kl_weight: float = 0.85,
    ce_weight: float = 0.15,
    max_steps: int = 1500,
    checkpoint_every: int = 250,
    gpu: str = "H200",
    num_gpus: int = 1,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    dry_run: bool = False,
    local_smoke: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/distill_mtp.py ...`)."""
    argv: List[str] = [
        "--adapter-variant",
        adapter_variant,
        "--loop-depth",
        str(loop_depth),
        "--top-k",
        str(top_k),
        "--temperature",
        str(temperature),
        "--kl-weight",
        str(kl_weight),
        "--ce-weight",
        str(ce_weight),
        "--max-steps",
        str(max_steps),
        "--checkpoint-every",
        str(checkpoint_every),
        "--gpu",
        gpu,
        "--num-gpus",
        str(num_gpus),
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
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
