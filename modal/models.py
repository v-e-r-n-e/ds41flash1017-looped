"""Tier 2 recurrent-depth adapter modules: Pass-Conditioned LoRA, MoE Router Adaptation,
Per-Pass Workspace Entry Gates, Step Embeddings, and LoopCD-Hidden.

Implements:
  1. Exact full-scale parameter counter for DeepSeek-V4.1-Flash-1017 verifying
     Tier 2 capacity sits in the 300M–600M trainable parameter band across r=64..128.
  2. Pure-NumPy analytical forward + backward ``SyntheticRecurrentConsumer`` so local
     tests verify bit-exact T=1 parity, randomized depth T in {1, 2, 3}, distinct
     pass-conditioned Core LoRA & MoE router updates, and decreasing loss without
     requiring PyTorch or GPUs.
  3. Native PyTorch ``nn.Module`` builder (activated when ``torch`` is installed inside
     the 4x–8x H200 Modal FSDP container).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # optional at parse time for standalone `modal run`
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from .config import DS41_ARCH, ModelArchitecture
from .weights_io import (
    DEFAULT_CORE_TARGET_MODULES,
    build_canonical_loop_json,
    discover_layer_lora_targets,
    export_loop_adapter_checkpoint,
)


@dataclass(frozen=True)
class Tier1PilotAdapterConfig:
    """Configuration for Tier 1 custom looped SFT pilot (R5-A-compatible ~35M–90M params)."""

    lora_rank: int = 16               # r in [8, 32] -> ~35M..75M params
    lora_alpha: float = 32.0
    max_depth: int = 2                # T in {1, 2}
    loopcd_omega: float = 0.0
    pass_conditioned_router: bool = False
    router_lora_rank: int = 0
    router_lora_alpha: float = 0.0
    enforce_t1_stock_parity: bool = True

    def validate(self) -> None:
        if not (4 <= self.lora_rank <= 64):
            raise ValueError(
                f"Tier 1 pilot lora_rank must be in [4, 64], got {self.lora_rank}"
            )
        if self.max_depth < 2 or self.max_depth > 3:
            raise ValueError(f"Tier 1 pilot max_depth must be in [2, 3], got {self.max_depth}")


def estimate_tier1_pilot_adapter_params(
    cfg: Tier1PilotAdapterConfig,
    arch: ModelArchitecture = DS41_ARCH,
) -> Dict[str, Any]:
    """Compute exact full-scale trainable parameter count for a Tier 1 custom looped adapter."""
    h = arch.hidden_size
    q_dim = arch.num_attention_heads * arch.head_dim
    kv_dim = arch.num_kv_heads * arch.head_dim
    i_moe = arch.moe_intermediate_size

    per_layer_per_rank = (
        (h + q_dim)
        + (h + kv_dim)
        + (h + kv_dim)
        + (q_dim + h)
        + (h + i_moe)
        + (h + i_moe)
        + (i_moe + h)
    )
    # Shared Core LoRA (R5-A layout: 1 Core LoRA shared across passes p>=1) + Coda LoRA
    core_lora_params = arch.num_loop_core_layers * per_layer_per_rank * cfg.lora_rank
    coda_lora_params = arch.num_coda_layers * per_layer_per_rank * cfg.lora_rank
    # Canonical 4-stream gated RMSNorm EntryGate: gamma_gate [4, D] + norm_weight [4, D]
    entry_params = 2 * arch.hc_streams * h
    total_params = core_lora_params + coda_lora_params + entry_params
    return {
        "core_lora_params": core_lora_params,
        "coda_lora_params": coda_lora_params,
        "router_adaptation_params": 0,
        "entry_gate_and_step_params": entry_params,
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
        "within_tier2_band_300m_600m": False,
        "within_tier1_pilot_band": 10.0 <= (total_params / 1e6) <= 150.0,
        "percent_of_base_552b": round((total_params / (arch.total_params_b * 1e9)) * 100.0, 5),
    }


@dataclass(frozen=True)
class Tier2AdapterConfig:
    """Configuration for Tier 2 pass-conditioned recurrent-depth adapters."""

    lora_rank: int = 96               # r in [64, 128] -> 307M..593M params
    lora_alpha: float = 192.0
    router_lora_rank: int = 48        # Pass-conditioned MoE router LoRA rank in L24–L35
    router_lora_alpha: float = 48.0
    entry_bottleneck: int = 256       # Per-pass 4-stream workspace EntryGate bottleneck
    max_depth: int = 3                # T in {1, 2, 3}
    loopcd_omega: float = 0.0         # arXiv:2610.02185; 0.0 default on FP GPUs
    router_aux_loss_weight: float = 0.02
    enforce_t1_stock_parity: bool = True

    def validate(self) -> None:
        if not (64 <= self.lora_rank <= 128):
            raise ValueError(
                f"Tier 2 lora_rank must be in [64, 128] for 300M-600M capacity, got {self.lora_rank}"
            )
        if self.max_depth < 2 or self.max_depth > 4:
            raise ValueError(f"max_depth must be in [2, 4], got {self.max_depth}")
        if self.router_lora_rank < 4:
            raise ValueError(f"router_lora_rank must be >= 4, got {self.router_lora_rank}")


def estimate_tier2_adapter_params(
    cfg: Tier2AdapterConfig,
    arch: ModelArchitecture = DS41_ARCH,
) -> Dict[str, Any]:
    """Compute exact full-scale trainable parameter count for DeepSeek-V4.1-Flash-1017.

    Targeted linear projections per transformer layer:
      - Attention: q_proj (H -> n_heads*d_head), k_proj (H -> n_kv*d_head),
                   v_proj (H -> n_kv*d_head), o_proj (n_heads*d_head -> H)
      - Shared expert: gate_proj (H -> I_moe), up_proj (H -> I_moe), down_proj (I_moe -> H)
    Plus:
      - Pass-conditioned MoE router bias + LoRA in L24–L35 (384 routed experts)
      - Per-pass 4-stream workspace EntryGate (transitions 0->1, 1->2) & pass step embeddings.
    """
    h = arch.hidden_size
    q_dim = arch.num_attention_heads * arch.head_dim
    kv_dim = arch.num_kv_heads * arch.head_dim
    i_moe = arch.moe_intermediate_size

    per_layer_per_rank = (
        (h + q_dim)      # q_proj
        + (h + kv_dim)   # k_proj
        + (h + kv_dim)   # v_proj
        + (q_dim + h)    # o_proj
        + (h + i_moe)    # shared gate_proj
        + (h + i_moe)    # shared up_proj
        + (i_moe + h)    # shared down_proj
    )

    core_passes = cfg.max_depth  # p=0 (draft), p=1 (verify), p=2 (refine) when T>1
    core_lora_params = arch.num_loop_core_layers * core_passes * per_layer_per_rank * cfg.lora_rank
    coda_lora_params = arch.num_coda_layers * per_layer_per_rank * cfg.lora_rank

    router_bias_params = arch.num_loop_core_layers * core_passes * arch.num_routed_experts
    router_lora_params = (
        arch.num_loop_core_layers
        * core_passes
        * (h + arch.num_routed_experts)
        * cfg.router_lora_rank
    )
    router_total = router_bias_params + router_lora_params

    stream_dim = arch.hc_streams * h  # 4 * 5120 = 20,480
    num_transitions = cfg.max_depth - 1
    # Zero-init low-rank gated EntryGate per transition: [2*stream_dim -> bottleneck -> stream_dim]
    # Factorized over stream projection (stream_dim -> bottleneck for a and h separately, + out)
    entry_gate_params = num_transitions * (
        (stream_dim * cfg.entry_bottleneck) + (cfg.entry_bottleneck * stream_dim) + 1
    )
    step_embed_params = core_passes * (stream_dim + 1)
    entry_and_step_total = entry_gate_params + step_embed_params

    total_params = core_lora_params + coda_lora_params + router_total + entry_and_step_total
    return {
        "core_lora_params": core_lora_params,
        "coda_lora_params": coda_lora_params,
        "router_adaptation_params": router_total,
        "entry_gate_and_step_params": entry_and_step_total,
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
        "within_tier2_band_300m_600m": 300.0 <= (total_params / 1e6) <= 600.0,
        "percent_of_base_552b": round((total_params / (arch.total_params_b * 1e9)) * 100.0, 4),
    }


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiply avoiding spurious macOS Accelerate FP flags while asserting finiteness."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite value produced in matrix multiplication.")
    return out


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def apply_loopcd_hidden(h_final: np.ndarray, h_earlier: np.ndarray, omega: float = 0.0) -> np.ndarray:
    """LoopCD-Hidden (arXiv:2610.02185): ``h' = h_R + omega * (h_R - h_earlier)``."""
    if omega == 0.0:
        return h_final
    return h_final + omega * (h_final - h_earlier)


class SyntheticRecurrentConsumer:
    """Pure-NumPy recurrent consumer (L24–L35 Core + MoE Router + L36–L39 Coda) with backprop.

    Models the exact mathematical structure of Tier 2 looped DeepSeek-V4.1-Flash on
    compact dimensions so unit tests execute genuine forward passes, randomized depth
    ``T in {1, 2, 3}``, analytical gradient computations, and AdamW parameter updates:
      - Frozen base weights (Core linear, MoE router, E routed experts, Coda linear, LM head)
      - Pass-conditioned Core LoRA ``(A_core[p], B_core[p])`` for ``p in {0, 1, 2}``
      - Pass-conditioned MoE Router adaptation ``(b_router[p], A_router[p], B_router[p])``
      - Zero-init Per-Pass Workspace EntryGate + Step Embeddings over 4-stream mHC state
      - Coda LoRA ``(A_coda, B_coda)``
      - Bit-exact ``T=1`` stock fallback when ``depth == 1``.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        hc_streams: int = 4,
        num_experts: int = 8,
        top_k_experts: int = 2,
        vocab_size: int = 32,
        lora_rank: int = 4,
        router_rank: int = 2,
        max_depth: int = 3,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.hc_streams = hc_streams
        self.num_experts = num_experts
        self.top_k_experts = top_k_experts
        self.vocab_size = vocab_size
        self.lora_rank = lora_rank
        self.router_rank = router_rank
        self.max_depth = max_depth
        self.lora_scale = 1.0 / math.sqrt(lora_rank)
        self.router_scale = 1.0 / math.sqrt(router_rank)

        rng = np.random.default_rng(seed)
        s_h = 1.0 / math.sqrt(hidden_dim)

        # Frozen base weights (never updated during adapter training)
        self.base_core_w = rng.normal(0.0, s_h, size=(hidden_dim, hidden_dim))
        self.base_router_w = rng.normal(0.0, s_h, size=(hidden_dim, num_experts))
        self.base_experts_w = rng.normal(0.0, s_h * 0.5, size=(num_experts, hidden_dim, hidden_dim))
        self.base_coda_w = rng.normal(0.0, s_h, size=(hidden_dim, hidden_dim))
        self.base_lm_head = rng.normal(0.0, s_h, size=(hidden_dim, vocab_size))

        # Trainable Tier 2 adapters (B matrices & gates zero-initialized for smooth startup)
        self.core_lora_a = rng.normal(0.0, 0.1, size=(max_depth, hidden_dim, lora_rank))
        self.core_lora_b = np.zeros((max_depth, lora_rank, hidden_dim), dtype=np.float64)

        self.router_bias = np.zeros((max_depth, num_experts), dtype=np.float64)
        self.router_lora_a = rng.normal(0.0, 0.1, size=(max_depth, hidden_dim, router_rank))
        self.router_lora_b = np.zeros((max_depth, router_rank, num_experts), dtype=np.float64)

        # Per-pass 4-stream workspace entry gate (for transitions 0->1, 1->2)
        self.entry_gate_w = rng.normal(
            0.0, 0.1, size=(max_depth - 1, hc_streams * hidden_dim, hc_streams * hidden_dim)
        )
        self.entry_gate_alpha = np.zeros((max_depth - 1,), dtype=np.float64)

        # Pass-specific step embeddings over 4-stream highway
        self.step_embed = rng.normal(0.0, 0.05, size=(max_depth, hc_streams, hidden_dim))
        self.step_alpha = np.zeros((max_depth,), dtype=np.float64)

        # Coda LoRA (L36-L39 readout)
        self.coda_lora_a = rng.normal(0.0, 0.1, size=(hidden_dim, lora_rank))
        self.coda_lora_b = np.zeros((lora_rank, hidden_dim), dtype=np.float64)

        # AdamW state
        self._step = 0
        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}

    def trainable_params(self) -> Dict[str, np.ndarray]:
        return {
            "core_lora_a": self.core_lora_a,
            "core_lora_b": self.core_lora_b,
            "router_bias": self.router_bias,
            "router_lora_a": self.router_lora_a,
            "router_lora_b": self.router_lora_b,
            "entry_gate_w": self.entry_gate_w,
            "entry_gate_alpha": self.entry_gate_alpha,
            "step_embed": self.step_embed,
            "step_alpha": self.step_alpha,
            "coda_lora_a": self.coda_lora_a,
            "coda_lora_b": self.coda_lora_b,
        }

    def forward_stock(self, l20_streams: np.ndarray) -> np.ndarray:
        """Exact 1-pass stock forward (L24-L35 -> L36-L39 -> LM head), zero adapter path."""
        x = np.mean(l20_streams, axis=1)  # collapse 4-stream highway -> [N, D]
        core_lin = _matmul(x, self.base_core_w)
        router_probs = _softmax(_matmul(x, self.base_router_w), axis=-1)  # [N, E]
        moe_out = np.einsum("ne,ned->nd", router_probs, np.einsum("nd,edo->neo", x, self.base_experts_w))
        h1 = np.tanh(x + 0.3 * core_lin + 0.3 * moe_out)
        coda_out = np.tanh(h1 + 0.3 * _matmul(h1, self.base_coda_w))
        return _matmul(coda_out, self.base_lm_head)

    def forward_with_cache(
        self,
        l20_streams: np.ndarray,
        *,
        depth: int = 2,
        loopcd_omega: float = 0.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass for ``depth in {1, 2, 3}``, returning logits and backprop cache."""
        if depth < 1 or depth > self.max_depth:
            raise ValueError(f"depth must be in [1, {self.max_depth}], got {depth}")

        if depth == 1:
            logits = self.forward_stock(l20_streams)
            return logits, {"depth": 1, "router_probs_per_pass": []}

        n_tok = l20_streams.shape[0]
        anchor = l20_streams.copy()  # [N, 4, D]
        streams = l20_streams.copy()
        pass_caches: List[Dict[str, Any]] = []
        router_probs_list: List[np.ndarray] = []
        h_prev_collapsed: Optional[np.ndarray] = None

        for p in range(depth):
            entry_cache: Optional[Dict[str, Any]] = None
            if p > 0:
                t_idx = p - 1
                diff_flat = (anchor - streams).reshape(n_tok, -1)  # [N, 4*D]
                gate_raw = _matmul(diff_flat, self.entry_gate_w[t_idx])  # [N, 4*D]
                gate_scalar = float(np.tanh(self.entry_gate_alpha[t_idx]))
                streams_after_gate = streams + gate_scalar * gate_raw.reshape(
                    n_tok, self.hc_streams, self.hidden_dim
                )
                entry_cache = {
                    "t_idx": t_idx,
                    "diff_flat": diff_flat,
                    "gate_raw": gate_raw,
                    "gate_scalar": gate_scalar,
                }
            else:
                streams_after_gate = streams

            step_scalar = float(np.tanh(self.step_alpha[p]))
            streams_step = streams_after_gate + step_scalar * self.step_embed[p][None, :, :]

            x = np.mean(streams_step, axis=1)  # [N, D]
            core_base = _matmul(x, self.base_core_w)
            core_a_out = _matmul(x, self.core_lora_a[p])  # [N, r]
            core_lora = self.lora_scale * _matmul(core_a_out, self.core_lora_b[p])

            # Pass-conditioned MoE router logits
            r_base = _matmul(x, self.base_router_w)
            r_a_out = _matmul(x, self.router_lora_a[p])  # [N, r_r]
            r_logits = r_base + self.router_bias[p] + self.router_scale * _matmul(r_a_out, self.router_lora_b[p])
            r_probs = _softmax(r_logits, axis=-1)  # [N, E]
            router_probs_list.append(r_probs)

            expert_outs = np.einsum("nd,edo->neo", x, self.base_experts_w)  # [N, E, D]
            moe_out = np.einsum("ne,ned->nd", r_probs, expert_outs)

            pre_tanh = x + 0.3 * (core_base + core_lora) + 0.3 * moe_out
            h_out = np.tanh(pre_tanh)

            pass_caches.append(
                {
                    "p": p,
                    "entry_cache": entry_cache,
                    "step_scalar": step_scalar,
                    "x": x,
                    "core_a_out": core_a_out,
                    "r_a_out": r_a_out,
                    "r_probs": r_probs,
                    "expert_outs": expert_outs,
                    "h_out": h_out,
                }
            )

            if p < depth - 1:
                h_prev_collapsed = h_out
                # Write updated representation back into 4-stream workspace
                streams = streams_step + 0.25 * (h_out[:, None, :] - x[:, None, :])

        h_final = pass_caches[-1]["h_out"]
        if h_prev_collapsed is not None and loopcd_omega != 0.0:
            h_readout = apply_loopcd_hidden(h_final, h_prev_collapsed, omega=loopcd_omega)
        else:
            h_readout = h_final

        coda_a_out = _matmul(h_readout, self.coda_lora_a)
        coda_lora = self.lora_scale * _matmul(coda_a_out, self.coda_lora_b)
        coda_pre = h_readout + 0.3 * (_matmul(h_readout, self.base_coda_w) + coda_lora)
        coda_out = np.tanh(coda_pre)
        logits = _matmul(coda_out, self.base_lm_head)

        cache = {
            "depth": depth,
            "loopcd_omega": loopcd_omega,
            "pass_caches": pass_caches,
            "h_final": h_final,
            "h_readout": h_readout,
            "coda_a_out": coda_a_out,
            "coda_out": coda_out,
            "router_probs_per_pass": router_probs_list,
        }
        return logits, cache

    def backward_from_dlogits(
        self,
        d_logits: np.ndarray,
        cache: Dict[str, Any],
        router_aux_weight: float = 0.02,
    ) -> Dict[str, np.ndarray]:
        """Exact analytical backprop through Coda, Core LoRA, MoE Router, EntryGate & StepEmb."""
        grads = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        if cache["depth"] == 1:
            return grads

        coda_out = cache["coda_out"]
        h_readout = cache["h_readout"]
        coda_a_out = cache["coda_a_out"]

        d_coda_out = _matmul(d_logits, self.base_lm_head.T)
        d_coda_pre = d_coda_out * (1.0 - coda_out**2)

        # Coda LoRA gradients
        d_coda_lora = 0.3 * d_coda_pre
        grads["coda_lora_b"] += self.lora_scale * _matmul(coda_a_out.T, d_coda_lora)
        d_coda_a_out = self.lora_scale * _matmul(d_coda_lora, self.coda_lora_b.T)
        grads["coda_lora_a"] += _matmul(h_readout.T, d_coda_a_out)

        # Propagate gradient into h_final (ignoring omega=0 branch when omega==0)
        d_h_final = (
            d_coda_pre
            + 0.3 * _matmul(d_coda_pre, self.base_coda_w.T)
            + _matmul(d_coda_a_out, self.coda_lora_a.T)
        )

        # Backprop through recurrent passes in reverse order
        pass_caches: List[Dict[str, Any]] = cache["pass_caches"]
        d_streams: Optional[np.ndarray] = None

        for idx in range(len(pass_caches) - 1, -1, -1):
            pc = pass_caches[idx]
            p = pc["p"]
            h_out = pc["h_out"]
            x = pc["x"]
            n_tok = x.shape[0]

            if idx == len(pass_caches) - 1:
                d_h_out = d_h_final
                d_streams_step = np.zeros((n_tok, self.hc_streams, self.hidden_dim), dtype=np.float64)
            else:
                assert d_streams is not None
                # streams_next = streams_step + 0.25 * (h_out[:, None, :] - x[:, None, :])
                d_h_out = 0.25 * np.sum(d_streams, axis=1)
                d_streams_step = d_streams.copy()

            d_pre_tanh = d_h_out * (1.0 - h_out**2)

            # Core LoRA gradients for pass p
            d_core_lora = 0.3 * d_pre_tanh
            grads["core_lora_b"][p] += self.lora_scale * _matmul(pc["core_a_out"].T, d_core_lora)
            d_core_a = self.lora_scale * _matmul(d_core_lora, self.core_lora_b[p].T)
            grads["core_lora_a"][p] += _matmul(x.T, d_core_a)

            # Pass-conditioned MoE Router gradients (task loss + load-balancing aux loss)
            r_probs = pc["r_probs"]
            expert_outs = pc["expert_outs"]
            d_moe_out = 0.3 * d_pre_tanh
            d_r_probs = np.einsum("nd,ned->ne", d_moe_out, expert_outs)

            # Aux load-balancing loss: 0.5 * E * sum((mean_n(p_e) - 1/E)^2)
            mean_p = np.mean(r_probs, axis=0)
            target_u = 1.0 / self.num_experts
            d_r_probs += (router_aux_weight * self.num_experts / float(n_tok)) * (mean_p - target_u)[None, :]

            # Softmax Jacobian: p * (d_p - sum(p * d_p))
            dot_rp = np.sum(r_probs * d_r_probs, axis=-1, keepdims=True)
            d_r_logits = r_probs * (d_r_probs - dot_rp)

            grads["router_bias"][p] += np.sum(d_r_logits, axis=0)
            grads["router_lora_b"][p] += self.router_scale * _matmul(pc["r_a_out"].T, d_r_logits)
            d_r_a = self.router_scale * _matmul(d_r_logits, self.router_lora_b[p].T)
            grads["router_lora_a"][p] += _matmul(x.T, d_r_a)

            # Gradient wrt collapsed x
            d_x = (
                d_pre_tanh
                + 0.3 * _matmul(d_pre_tanh, self.base_core_w.T)
                + _matmul(d_core_a, self.core_lora_a[p].T)
                + _matmul(d_r_logits, self.base_router_w.T)
                + _matmul(d_r_a, self.router_lora_a[p].T)
            )
            if idx < len(pass_caches) - 1 and d_streams is not None:
                d_x -= 0.25 * np.sum(d_streams, axis=1)

            # x = mean(streams_step, axis=1)
            d_streams_step += d_x[:, None, :] / float(self.hc_streams)

            # Step embedding & scalar gate gradients
            step_scalar = pc["step_scalar"]
            grads["step_embed"][p] += step_scalar * np.sum(d_streams_step, axis=0)
            grads["step_alpha"][p] += (
                float(np.sum(d_streams_step * self.step_embed[p][None, :, :]))
                * (1.0 - step_scalar**2)
            )

            # Workspace entry gate gradients (for p > 0)
            ec = pc["entry_cache"]
            if ec is not None:
                t_idx = ec["t_idx"]
                g_scalar = ec["gate_scalar"]
                d_flat = d_streams_step.reshape(n_tok, -1)
                grads["entry_gate_alpha"][t_idx] += (
                    float(np.sum(d_flat * ec["gate_raw"])) * (1.0 - g_scalar**2)
                )
                d_gate_raw = g_scalar * d_flat
                grads["entry_gate_w"][t_idx] += _matmul(ec["diff_flat"].T, d_gate_raw)
                d_diff_flat = _matmul(d_gate_raw, self.entry_gate_w[t_idx].T)
                d_streams = d_streams_step - d_diff_flat.reshape(n_tok, self.hc_streams, self.hidden_dim)
            else:
                d_streams = d_streams_step

        return grads

    def apply_adamw(self, grads: Dict[str, np.ndarray], lr: float = 2e-2, weight_decay: float = 1e-4) -> float:
        """Apply one AdamW step across all trainable adapter parameters; return L2 grad norm."""
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        norm_sq = 0.0
        for name, param in self.trainable_params().items():
            g = grads[name]
            norm_sq += float(np.sum(g * g))
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g * g)
            m_hat = self._m[name] / (1.0 - b1**self._step)
            v_hat = self._v[name] / (1.0 - b2**self._step)
            param *= 1.0 - lr * weight_decay
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return math.sqrt(norm_sq)

    def cross_pass_router_diversity(self, router_probs_per_pass: Sequence[np.ndarray]) -> float:
        """Measure mean L1 routing shift between pass 1 and later passes (expert diversity)."""
        if len(router_probs_per_pass) < 2:
            return 0.0
        p0 = router_probs_per_pass[0]
        diffs = [float(np.mean(np.sum(np.abs(p - p0), axis=-1)) * 0.5) for p in router_probs_per_pass[1:]]
        return round(float(np.mean(diffs)), 6)


def export_adapter_loop_json(
    cfg: Any,
    arch: ModelArchitecture = DS41_ARCH,
    *,
    adapter_id: str = "ds41-custom-loop",
) -> Dict[str, Any]:
    """Emit ``loop.json`` compatible with BOTH ``flare/packager/package_loop.py`` AND ``vllm_loop``."""
    is_tier1 = isinstance(cfg, Tier1PilotAdapterConfig)
    param_info = (
        estimate_tier1_pilot_adapter_params(cfg, arch)
        if is_tier1
        else estimate_tier2_adapter_params(cfg, arch)
    )
    has_router = not is_tier1
    has_steps = not is_tier1
    base = build_canonical_loop_json(
        adapter_id=adapter_id,
        hidden_size=arch.hidden_size,
        n_streams=arch.hc_streams,
        core_start_layer=arch.loop_core_start,
        core_end_layer=arch.loop_core_end,
        coda_start_layer=arch.coda_start,
        coda_end_layer=arch.coda_end,
        core_lora_rank=cfg.lora_rank,
        core_lora_alpha=cfg.lora_alpha,
        coda_lora_rank=cfg.lora_rank,
        coda_lora_alpha=cfg.lora_alpha,
        core_target_modules=DEFAULT_CORE_TARGET_MODULES,
        coda_target_modules=DEFAULT_CORE_TARGET_MODULES,
        default_loop_depth=2,
        max_loop_depth=cfg.max_depth,
        loopcd_omega=cfg.loopcd_omega,
        pass_conditioned_router=has_router,
        pass_step_embeddings=has_steps,
        router_lora_rank=getattr(cfg, "router_lora_rank", 0),
        router_lora_alpha=getattr(cfg, "router_lora_alpha", 0.0),
    )
    base.update(
        {
            "schema_version": 2 if not is_tier1 else 1,
            "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "hc_streams": arch.hc_streams,
            "pass_conditioned_core_lora": not is_tier1,
            "per_pass_workspace_gates": not is_tier1,
            "enforce_t1_stock_parity": cfg.enforce_t1_stock_parity,
            "trainable_params_m": param_info["total_params_m"],
        }
    )
    return base


def build_torch_loop_adapter_suite(
    *,
    layers: Any,
    layer_device_map: Mapping[int, str],
    hidden_size: int = DS41_ARCH.hidden_size,
    n_streams: int = DS41_ARCH.hc_streams,
    num_routed_experts: int = DS41_ARCH.num_routed_experts,
    core_start: int = DS41_ARCH.loop_core_start,
    core_end: int = DS41_ARCH.loop_core_end,
    coda_start: int = DS41_ARCH.coda_start,
    coda_end: int = DS41_ARCH.coda_end,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    max_depth: int = 2,
    pass_conditioned_core: bool = False,
    pass_conditioned_router: bool = False,
    router_lora_rank: int = 0,
    router_lora_alpha: float = 0.0,
    pass_step_embeddings: bool = False,
    dtype: Any = None,
) -> Any:
    """Build a real PyTorch ``TorchLoopedAdapterController`` attached via forward hooks to ``L24–L39``.

    Supports BOTH:
      - **Tier 1 pilot (R5-A layout):** Shared Core LoRA on ``L24–L35``, Coda LoRA on ``L36–L39``,
        zero-initialized 4-stream RMSNorm ``EntryGate`` (``entry_gate.gamma_gate``, ``entry_gate.norm_weight``).
      - **Tier 2 scaled layout:** Pass-conditioned Core LoRA (``p in {0..max_depth-1}``),
        pass-conditioned MoE router bias+LoRA on ``L24–L35`` with load-balancing aux loss,
        and per-pass step embeddings (``entry_gate.pass_step_embeddings``).

    Exports directly into the canonical ``vllm_loop`` + ``flare/packager/package_loop.py`` layout!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    param_dtype = dtype or torch.bfloat16
    entry_device = layer_device_map.get(core_start, "cuda:0" if torch.cuda.is_available() else "cpu")

    class TorchRMSNormEntryGate(nn.Module):
        """Canonical zero-init 4-stream RMSNorm EntryGate matching ``flare/crates/helios-loop/src/math.rs``."""

        def __init__(self, streams: int, d_model: int, depth_max: int, use_steps: bool, eps: float = 1e-6) -> None:
            super().__init__()
            self.streams = streams
            self.d_model = d_model
            self.eps = eps
            self.gamma_gate = nn.Parameter(torch.zeros(streams, d_model, device=entry_device, dtype=torch.float32))
            self.norm_weight = nn.Parameter(torch.ones(streams, d_model, device=entry_device, dtype=torch.float32))
            if use_steps and depth_max > 1:
                self.pass_step_embeddings: Optional[nn.Parameter] = nn.Parameter(
                    torch.zeros(depth_max - 1, streams, d_model, device=entry_device, dtype=torch.float32)
                )
            else:
                self.pass_step_embeddings = None

        def forward(self, anchor: torch.Tensor, h_prev: torch.Tensor, pass_idx: int) -> torch.Tensor:
            dev = h_prev.device
            dt = h_prev.dtype
            h_f32 = h_prev.float()
            rms = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = h_f32 * rms
            g = self.gamma_gate.to(device=dev)
            nw = self.norm_weight.to(device=dev)

            if h_prev.ndim == 4:
                g_v = g.unsqueeze(0).unsqueeze(0)
                nw_v = nw.unsqueeze(0).unsqueeze(0)
            else:
                g_v = g.mean(dim=0, keepdim=True).unsqueeze(0)
                nw_v = nw.mean(dim=0, keepdim=True).unsqueeze(0)

            out = anchor.to(device=dev, dtype=torch.float32) + (normed * nw_v) * g_v
            if self.pass_step_embeddings is not None and pass_idx >= 1:
                slot = min(pass_idx - 1, int(self.pass_step_embeddings.shape[0]) - 1)
                sv = self.pass_step_embeddings[slot].to(device=dev)
                if h_prev.ndim == 4:
                    out = out + sv.unsqueeze(0).unsqueeze(0)
                else:
                    out = out + sv.mean(dim=0, keepdim=True).unsqueeze(0)
            return out.to(dtype=dt)

    class TorchLinearLoRA(nn.Module):
        """Standard PEFT-compatible LoRA delta ``scale * (x @ A^T) @ B^T`` (zero-init B)."""

        def __init__(self, in_f: int, out_f: int, r: int, alpha: float, num_slots: int, dev: str) -> None:
            super().__init__()
            self.in_features = in_f
            self.out_features = out_f
            self.rank = r
            self.scale = float(alpha) / float(r)
            self.num_slots = num_slots
            # Shape: [slots, r, in_f] and [slots, out_f, r] (matching PEFT [r, in] / [out, r])
            a_init = torch.empty(num_slots, r, in_f, device=dev, dtype=param_dtype)
            for s in range(num_slots):
                nn.init.kaiming_uniform_(a_init[s], a=math.sqrt(5))
            self.lora_A = nn.Parameter(a_init)
            self.lora_B = nn.Parameter(torch.zeros(num_slots, out_f, r, device=dev, dtype=param_dtype))

        def delta(self, x: torch.Tensor, slot: int) -> torch.Tensor:
            s_idx = min(max(0, slot), self.num_slots - 1)
            a_w = self.lora_A[s_idx].to(device=x.device, dtype=x.dtype)
            b_w = self.lora_B[s_idx].to(device=x.device, dtype=x.dtype)
            return F.linear(F.linear(x, a_w), b_w) * self.scale

    class TorchRouterDelta(nn.Module):
        """Pass-conditioned MoE router bias + low-rank delta for ``L24–L35``."""

        def __init__(self, d_in: int, n_exp: int, r: int, alpha: float, depth_max: int, dev: str) -> None:
            super().__init__()
            self.scale = float(alpha) / float(max(1, r))
            self.bias = nn.Parameter(torch.zeros(depth_max, n_exp, device=dev, dtype=torch.float32))
            if r > 0:
                a_init = torch.empty(depth_max, r, d_in, device=dev, dtype=param_dtype)
                for p in range(depth_max):
                    nn.init.kaiming_uniform_(a_init[p], a=math.sqrt(5))
                self.lora_A: Optional[nn.Parameter] = nn.Parameter(a_init)
                self.lora_B: Optional[nn.Parameter] = nn.Parameter(
                    torch.zeros(depth_max, n_exp, r, device=dev, dtype=param_dtype)
                )
            else:
                self.lora_A = None
                self.lora_B = None

        def delta(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
            p = min(max(0, pass_idx), int(self.bias.shape[0]) - 1)
            out = self.bias[p].to(device=x.device, dtype=x.dtype)
            if self.lora_A is not None and self.lora_B is not None:
                a_w = self.lora_A[p].to(device=x.device, dtype=x.dtype)
                b_w = self.lora_B[p].to(device=x.device, dtype=x.dtype)
                out = out + F.linear(F.linear(x, a_w), b_w) * self.scale
            return out

    class TorchLoopedAdapterController(nn.Module):
        """Manages active pass state, forward hooks, parameter loading, and Flare/vllm_loop export."""

        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.n_streams = n_streams
            self.core_start = core_start
            self.core_end = core_end
            self.coda_start = coda_start
            self.coda_end = coda_end
            self.lora_rank = lora_rank
            self.lora_alpha = lora_alpha
            self.max_depth = max_depth
            self.pass_conditioned_core = pass_conditioned_core
            self.pass_conditioned_router = pass_conditioned_router
            self.router_lora_rank = router_lora_rank
            self.router_lora_alpha = router_lora_alpha
            self.pass_step_embeddings = pass_step_embeddings

            self.active_core: bool = False
            self.active_coda: bool = False
            self.active_pass_idx: int = 0
            self.router_aux_losses: List[torch.Tensor] = []
            self._hooks: List[Any] = []

            self.entry_gate = TorchRMSNormEntryGate(
                streams=n_streams,
                d_model=hidden_size,
                depth_max=max_depth,
                use_steps=pass_step_embeddings,
            )
            self.core_loras = nn.ModuleDict()
            self.coda_loras = nn.ModuleDict()
            self.router_adapters = nn.ModuleDict()
            self.core_target_names: List[str] = []
            self.coda_target_names: List[str] = []

            def _get_layer(idx: int) -> Optional[Any]:
                if isinstance(layers, Mapping):
                    return layers.get(idx)
                if 0 <= idx < len(layers):
                    return layers[idx]
                return None

            core_slots = max_depth if pass_conditioned_core else 1
            seen_core_mods = set()
            for l_idx in range(core_start, core_end + 1):
                layer_mod = _get_layer(l_idx)
                if layer_mod is None or l_idx not in layer_device_map:
                    continue
                dev = layer_device_map[l_idx]
                targets = discover_layer_lora_targets(layer_mod, DEFAULT_CORE_TARGET_MODULES)
                for mod_path, sub, in_f, out_f in targets:
                    key = f"L{l_idx}__{mod_path.replace('.', '__')}"
                    lora_mod = TorchLinearLoRA(in_f, out_f, lora_rank, lora_alpha, core_slots, dev)
                    self.core_loras[key] = lora_mod
                    seen_core_mods.add(mod_path)
                    self._register_lora_hook(sub, lora_mod, is_core=True)

                if pass_conditioned_router:
                    gate_hook_sub = getattr(getattr(getattr(layer_mod, "ffn", None), "gate", None), "logits_proj", None)
                    if gate_hook_sub is None:
                        gate_hook_sub = getattr(getattr(layer_mod, "mlp", None), "gate", None)
                    if gate_hook_sub is not None:
                        n_exp = int(
                            getattr(
                                gate_hook_sub,
                                "n_routed_experts",
                                getattr(gate_hook_sub, "out_features", num_routed_experts),
                            )
                        )
                        r_mod = TorchRouterDelta(
                            hidden_size, n_exp, router_lora_rank, router_lora_alpha, max_depth, dev
                        )
                        self.router_adapters[f"L{l_idx}"] = r_mod
                        self._register_router_hook(gate_hook_sub, r_mod)

            seen_coda_mods = set()
            for l_idx in range(coda_start, coda_end + 1):
                layer_mod = _get_layer(l_idx)
                if layer_mod is None or l_idx not in layer_device_map:
                    continue
                dev = layer_device_map[l_idx]
                targets = discover_layer_lora_targets(layer_mod, DEFAULT_CORE_TARGET_MODULES)
                for mod_path, sub, in_f, out_f in targets:
                    key = f"L{l_idx}__{mod_path.replace('.', '__')}"
                    lora_mod = TorchLinearLoRA(in_f, out_f, lora_rank, lora_alpha, 1, dev)
                    self.coda_loras[key] = lora_mod
                    seen_coda_mods.add(mod_path)
                    self._register_lora_hook(sub, lora_mod, is_core=False)

            self.core_target_names = sorted(seen_core_mods) or list(DEFAULT_CORE_TARGET_MODULES)
            self.coda_target_names = sorted(seen_coda_mods) or list(DEFAULT_CORE_TARGET_MODULES)

        def _register_lora_hook(self, sub: Any, lora_mod: TorchLinearLoRA, *, is_core: bool) -> None:
            controller = self

            def _hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> Any:
                if is_core and not controller.active_core:
                    return output
                if (not is_core) and not controller.active_coda:
                    return output
                x = inputs[0]
                slot = controller.active_pass_idx if (is_core and controller.pass_conditioned_core) else 0
                delta = lora_mod.delta(x, slot)
                if isinstance(output, tuple):
                    return (output[0] + delta, *output[1:])
                return output + delta

            self._hooks.append(sub.register_forward_hook(_hook))

        def _register_router_hook(self, gate_sub: Any, r_mod: TorchRouterDelta) -> None:
            controller = self

            def _hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> Any:
                if not controller.active_core:
                    return output
                x = inputs[0]
                delta = r_mod.delta(x, controller.active_pass_idx)
                if isinstance(output, torch.Tensor) and output.shape[-1] == delta.shape[-1]:
                    shifted = output + delta
                    probs = torch.softmax(shifted.float(), dim=-1)
                    mean_p = probs.reshape(-1, probs.shape[-1]).mean(dim=0)
                    target_u = 1.0 / float(probs.shape[-1])
                    aux = 0.5 * float(probs.shape[-1]) * ((mean_p - target_u) ** 2).sum()
                    controller.router_aux_losses.append(aux)
                    return shifted
                return output

            self._hooks.append(gate_sub.register_forward_hook(_hook))

        def set_mode(self, *, core: bool, coda: bool, pass_idx: int = 0) -> None:
            self.active_core = core
            self.active_coda = coda
            self.active_pass_idx = pass_idx

        def pop_router_aux_loss(self, device: str) -> torch.Tensor:
            if not self.router_aux_losses:
                return torch.zeros((), device=device, dtype=torch.float32)
            total = sum(loss.to(device=device) for loss in self.router_aux_losses) / float(len(self.router_aux_losses))
            self.router_aux_losses.clear()
            return total

        def remove_hooks(self) -> None:
            for hk in self._hooks:
                hk.remove()
            self._hooks.clear()

        def load_from_adapter_dir(self, adapter_dir: Path) -> Dict[str, int]:
            """Warm-start trainable parameters from an existing ``loop.json``/``entry.safetensors``/``core``/``coda`` dir."""
            from safetensors.torch import load_file as st_load

            adapter_dir = Path(adapter_dir)
            loaded_counts = {"entry": 0, "core": 0, "coda": 0, "router": 0}
            with torch.no_grad():
                entry_file = adapter_dir / "entry.safetensors"
                if entry_file.exists():
                    et = st_load(str(entry_file), device="cpu")
                    if "entry_gate.gamma_gate" in et and tuple(et["entry_gate.gamma_gate"].shape) == tuple(self.entry_gate.gamma_gate.shape):
                        self.entry_gate.gamma_gate.copy_(et["entry_gate.gamma_gate"].to(device=self.entry_gate.gamma_gate.device, dtype=torch.float32))
                        loaded_counts["entry"] += 1
                    if "entry_gate.norm_weight" in et and tuple(et["entry_gate.norm_weight"].shape) == tuple(self.entry_gate.norm_weight.shape):
                        self.entry_gate.norm_weight.copy_(et["entry_gate.norm_weight"].to(device=self.entry_gate.norm_weight.device, dtype=torch.float32))
                        loaded_counts["entry"] += 1
                    if (
                        self.entry_gate.pass_step_embeddings is not None
                        and "entry_gate.pass_step_embeddings" in et
                        and tuple(et["entry_gate.pass_step_embeddings"].shape) == tuple(self.entry_gate.pass_step_embeddings.shape)
                    ):
                        self.entry_gate.pass_step_embeddings.copy_(
                            et["entry_gate.pass_step_embeddings"].to(device=self.entry_gate.pass_step_embeddings.device, dtype=torch.float32)
                        )
                        loaded_counts["entry"] += 1

                def _load_lora_group(sub_dir: Path, mod_dict: nn.ModuleDict, counter_key: str) -> None:
                    if not sub_dir.exists():
                        return
                    tensors: Dict[str, torch.Tensor] = {}
                    for sf in sorted(sub_dir.glob("*.safetensors")):
                        tensors.update(st_load(str(sf), device="cpu"))
                    for key, lora_mod in mod_dict.items():
                        l_part, mod_part = key.split("__", 1)
                        layer_idx = int(l_part[1:])
                        mod_name = mod_part.replace("__", ".")
                        # Match both canonical PEFT keys (`model.layers.{L}.{mod}.lora_A.weight`)
                        # and upstream sushi-dsv41-loop-v1 keys (`blocks.{L}.attn.linears.{leaf}.lora_a`).
                        a_t = b_t = None
                        peft_prefixes = (
                            f"model.layers.{layer_idx}.{mod_name}",
                            f"layers.{layer_idx}.{mod_name}",
                        )
                        for pfx in peft_prefixes:
                            if f"{pfx}.lora_A.weight" in tensors and f"{pfx}.lora_B.weight" in tensors:
                                a_t = tensors[f"{pfx}.lora_A.weight"]
                                b_t = tensors[f"{pfx}.lora_B.weight"]
                                break
                        if a_t is None and mod_name.startswith("attn."):
                            alt_mod = "attn.linears." + mod_name[len("attn.") :]
                            for pfx in (f"blocks.{layer_idx}.{alt_mod}", f"blocks.{layer_idx}.{mod_name}"):
                                if f"{pfx}.lora_a" in tensors and f"{pfx}.lora_b" in tensors:
                                    # Upstream layout is A: [in, r], B: [r, out] -> transpose to PEFT [r, in], [out, r]
                                    a_t = tensors[f"{pfx}.lora_a"].t().contiguous()
                                    b_t = tensors[f"{pfx}.lora_b"].t().contiguous()
                                    break
                        elif a_t is None:
                            pfx = f"blocks.{layer_idx}.{mod_name}"
                            if f"{pfx}.lora_a" in tensors and f"{pfx}.lora_b" in tensors:
                                a_t = tensors[f"{pfx}.lora_a"].t().contiguous()
                                b_t = tensors[f"{pfx}.lora_b"].t().contiguous()

                        if (
                            a_t is not None
                            and b_t is not None
                            and tuple(a_t.shape) == tuple(lora_mod.lora_A.shape[1:])
                            and tuple(b_t.shape) == tuple(lora_mod.lora_B.shape[1:])
                        ):
                            for s in range(lora_mod.num_slots):
                                lora_mod.lora_A[s].copy_(a_t.to(device=lora_mod.lora_A.device, dtype=lora_mod.lora_A.dtype))
                                lora_mod.lora_B[s].copy_(b_t.to(device=lora_mod.lora_B.device, dtype=lora_mod.lora_B.dtype))
                            loaded_counts[counter_key] += 1

                _load_lora_group(adapter_dir / "core", self.core_loras, "core")
                _load_lora_group(adapter_dir / "coda", self.coda_loras, "coda")
            return loaded_counts

        def export_checkpoint(
            self,
            output_dir: Path,
            *,
            adapter_id: str,
            default_loop_depth: int = 2,
            loopcd_omega: float = 0.0,
            extra_metadata: Optional[Mapping[str, Any]] = None,
        ) -> Dict[str, Any]:
            """Export current trainable weights to canonical ``vllm_loop`` + ``flare/packager`` layout."""
            entry_t: Dict[str, Any] = {
                "entry_gate.gamma_gate": self.entry_gate.gamma_gate.detach().cpu().to(torch.bfloat16),
                "entry_gate.norm_weight": self.entry_gate.norm_weight.detach().cpu().to(torch.bfloat16),
            }
            if self.entry_gate.pass_step_embeddings is not None:
                entry_t["entry_gate.pass_step_embeddings"] = (
                    self.entry_gate.pass_step_embeddings.detach().cpu().to(torch.bfloat16)
                )

            core_t: Dict[str, Any] = {}
            for key, lora_mod in self.core_loras.items():
                l_part, mod_part = key.split("__", 1)
                layer_idx = int(l_part[1:])
                mod_name = mod_part.replace("__", ".")
                prefix = f"model.layers.{layer_idx}.{mod_name}"
                # Primary pass slot (pass 1 when pass-conditioned, slot 0 when shared) -> standard PEFT keys
                primary_slot = 1 if (self.pass_conditioned_core and lora_mod.num_slots > 1) else 0
                core_t[f"{prefix}.lora_A.weight"] = lora_mod.lora_A[primary_slot].detach().cpu().to(torch.bfloat16)
                core_t[f"{prefix}.lora_B.weight"] = lora_mod.lora_B[primary_slot].detach().cpu().to(torch.bfloat16)
                if self.pass_conditioned_core and lora_mod.num_slots > 1:
                    for p in range(lora_mod.num_slots):
                        core_t[f"{prefix}.pass_{p}.lora_A.weight"] = lora_mod.lora_A[p].detach().cpu().to(torch.bfloat16)
                        core_t[f"{prefix}.pass_{p}.lora_B.weight"] = lora_mod.lora_B[p].detach().cpu().to(torch.bfloat16)

            coda_t: Dict[str, Any] = {}
            for key, lora_mod in self.coda_loras.items():
                l_part, mod_part = key.split("__", 1)
                layer_idx = int(l_part[1:])
                mod_name = mod_part.replace("__", ".")
                prefix = f"model.layers.{layer_idx}.{mod_name}"
                coda_t[f"{prefix}.lora_A.weight"] = lora_mod.lora_A[0].detach().cpu().to(torch.bfloat16)
                coda_t[f"{prefix}.lora_B.weight"] = lora_mod.lora_B[0].detach().cpu().to(torch.bfloat16)

            router_t: Dict[str, Any] = {}
            for key, r_mod in self.router_adapters.items():
                layer_idx = int(key[1:])
                for p in range(int(r_mod.bias.shape[0])):
                    router_t[f"model.layers.{layer_idx}.mlp.gate.pass_{p}_bias"] = (
                        r_mod.bias[p].detach().cpu().to(torch.bfloat16)
                    )
                    if r_mod.lora_A is not None and r_mod.lora_B is not None:
                        router_t[f"model.layers.{layer_idx}.mlp.gate.pass_{p}.lora_A.weight"] = (
                            r_mod.lora_A[p].detach().cpu().to(torch.bfloat16)
                        )
                        router_t[f"model.layers.{layer_idx}.mlp.gate.pass_{p}.lora_B.weight"] = (
                            r_mod.lora_B[p].detach().cpu().to(torch.bfloat16)
                        )

            return export_loop_adapter_checkpoint(
                output_dir=output_dir,
                adapter_id=adapter_id,
                entry_tensors=entry_t,
                core_lora_tensors=core_t,
                coda_lora_tensors=coda_t,
                core_lora_rank=self.lora_rank,
                core_lora_alpha=self.lora_alpha,
                coda_lora_rank=self.lora_rank,
                coda_lora_alpha=self.lora_alpha,
                hidden_size=self.hidden_size,
                n_streams=self.n_streams,
                core_start_layer=self.core_start,
                core_end_layer=self.core_end,
                coda_start_layer=self.coda_start,
                coda_end_layer=self.coda_end,
                core_target_modules=self.core_target_names,
                coda_target_modules=self.coda_target_names,
                default_loop_depth=default_loop_depth,
                max_loop_depth=self.max_depth,
                loopcd_omega=loopcd_omega,
                router_tensors=router_t or None,
                router_lora_rank=self.router_lora_rank,
                router_lora_alpha=self.router_lora_alpha,
                pass_step_embeddings=self.pass_step_embeddings,
                extra_metadata=extra_metadata,
            )

    return TorchLoopedAdapterController()


def build_torch_tier2_adapter(cfg: Tier2AdapterConfig) -> Any:
    """Build native PyTorch ``nn.Module`` adapter suite when running inside GPU containers."""
    import torch
    import torch.nn as nn

    cfg.validate()

    class TorchPassConditionedRouterAdapter(nn.Module):
        def __init__(self, hidden_size: int, num_experts: int, rank: int, max_depth: int, alpha: float) -> None:
            super().__init__()
            self.scale = alpha / float(rank)
            self.bias = nn.Parameter(torch.zeros(max_depth, num_experts))
            self.lora_a = nn.Parameter(torch.randn(max_depth, hidden_size, rank) * (1.0 / math.sqrt(hidden_size)))
            self.lora_b = nn.Parameter(torch.zeros(max_depth, rank, num_experts))

        def forward(self, hidden: torch.Tensor, pass_idx: int) -> torch.Tensor:
            delta = (hidden @ self.lora_a[pass_idx]) @ self.lora_b[pass_idx]
            return self.bias[pass_idx] + self.scale * delta

    class TorchPerPassEntryGate(nn.Module):
        def __init__(self, stream_dim: int, bottleneck: int, max_depth: int) -> None:
            super().__init__()
            self.down = nn.ModuleList([nn.Linear(stream_dim, bottleneck, bias=False) for _ in range(max_depth - 1)])
            self.up = nn.ModuleList([nn.Linear(bottleneck, stream_dim, bias=False) for _ in range(max_depth - 1)])
            for layer in self.up:
                nn.init.zeros_(layer.weight)
            self.alpha = nn.Parameter(torch.zeros(max_depth - 1))
            self.step_embed = nn.Parameter(torch.zeros(max_depth, stream_dim))
            self.step_alpha = nn.Parameter(torch.zeros(max_depth))

        def forward(self, anchor: torch.Tensor, state: torch.Tensor, pass_idx: int) -> torch.Tensor:
            out = state
            if pass_idx > 0:
                t_idx = pass_idx - 1
                diff = (anchor - state).flatten(-2)
                gated = self.up[t_idx](torch.nn.functional.silu(self.down[t_idx](diff)))
                out = out + torch.tanh(self.alpha[t_idx]) * gated.view_as(state)
            step_vec = self.step_embed[pass_idx].view(*([1] * (state.ndim - 2)), *state.shape[-2:])
            return out + torch.tanh(self.step_alpha[pass_idx]) * step_vec

    return {
        "router_adapter_cls": TorchPassConditionedRouterAdapter,
        "entry_gate_cls": TorchPerPassEntryGate,
        "config": asdict(cfg),
    }
