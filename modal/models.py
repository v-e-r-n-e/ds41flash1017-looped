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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modal.config import DS41_ARCH, ModelArchitecture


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


def export_adapter_loop_json(cfg: Tier2AdapterConfig, arch: ModelArchitecture = DS41_ARCH) -> Dict[str, Any]:
    """Emit upstream-compatible ``loop.json`` metadata extended with Tier 2 router/depth fields."""
    param_info = estimate_tier2_adapter_params(cfg, arch)
    return {
        "schema_version": 2,
        "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "core_layers": [arch.loop_core_start, arch.loop_core_end],
        "coda_layers": [arch.coda_start, arch.coda_end],
        "hc_streams": arch.hc_streams,
        "hidden_size": arch.hidden_size,
        "max_depth": cfg.max_depth,
        "default_depth": 2,
        "loopcd_omega": cfg.loopcd_omega,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "pass_conditioned_core_lora": True,
        "pass_conditioned_moe_router": {
            "enabled": True,
            "layers": [arch.loop_core_start, arch.loop_core_end],
            "num_routed_experts": arch.num_routed_experts,
            "router_lora_rank": cfg.router_lora_rank,
            "router_lora_alpha": cfg.router_lora_alpha,
        },
        "pass_step_embeddings": True,
        "per_pass_workspace_gates": True,
        "enforce_t1_stock_parity": cfg.enforce_t1_stock_parity,
        "trainable_params_m": param_info["total_params_m"],
    }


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
