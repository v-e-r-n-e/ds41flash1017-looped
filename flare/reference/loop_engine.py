"""Exact numerical reference engine for Flare looped DeepSeek-V4.1-Flash-1017.

Provides:
1. `FlareLoopedEngine` — executes the static unrolled CUDA graph (`T=1`, `T=2`, `T=3`)
   using `SharedEncoderKVCache` (L0-L20 untouched across passes) and `IsolatedSwaKVPool`
   (128-token SWA ring per pass for L24-L35).
2. `VllmLoopReferenceEngine` — independent eager reference matching `jasontitus/mlx-stq-trainer`
   (`vllm_loop`) mathematical semantics for direct cross-verification.
3. Exact FP32 and IEEE-754 BF16 (round-to-nearest-even) arithmetic modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DS41ModelConfig, LoopAdapterConfig
from .cuda_graph import StaticCudaGraphSpec, compile_unrolled_graph
from .swa_kv import IsolatedSwaKVPool, SharedEncoderKVCache


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to IEEE-754 bfloat16 (round-to-nearest-even) and return as FP32."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def maybe_cast(x: np.ndarray, bf16: bool) -> np.ndarray:
    return to_bf16(x) if bf16 else np.asarray(x, dtype=np.float32)


def rms_norm(
    x: np.ndarray,
    weight: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    bf16: bool = False,
) -> np.ndarray:
    """RMSNorm computed in FP32 accumulation (matching FlashInfer/b12x/vLLM kernels)."""
    x32 = np.asarray(x, dtype=np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    y = x32 * (1.0 / np.sqrt(ms + eps))
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float32)
    return maybe_cast(y, bf16)


def silu(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return x32 / (1.0 + np.exp(-np.clip(x32, -30.0, 30.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    m = np.max(x32, axis=axis, keepdims=True)
    ex = np.exp(x32 - m)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def sinkhorn_doubly_stochastic(logits: np.ndarray, iters: int = 4) -> np.ndarray:
    """Manifold-Constrained HyperConnection (mHC) doubly-stochastic mixing matrix."""
    m = np.exp(logits - np.max(logits))
    for _ in range(iters):
        m = m / np.maximum(np.sum(m, axis=-1, keepdims=True), 1e-8)
        m = m / np.maximum(np.sum(m, axis=-2, keepdims=True), 1e-8)
    return m.astype(np.float32)


@dataclass
class LoRAPair:
    """Low-rank adapter delta: delta(x) = (scale) * (x @ A.T) @ B.T.

    Shapes:
      A: [rank, in_features]
      B: [out_features, rank]
    Equivalent merged weight delta:
      dW = scale * (B @ A)  of shape [out_features, in_features]
    """

    a: np.ndarray  # [rank, in_dim]
    b: np.ndarray  # [out_dim, rank]
    scale: float

    def apply(self, x: np.ndarray, bf16: bool = False) -> np.ndarray:
        x_in = maybe_cast(x, bf16)
        a_w = maybe_cast(self.a, bf16)
        b_w = maybe_cast(self.b, bf16)
        mid = maybe_cast(x_in @ a_w.T, bf16)
        out = maybe_cast(mid @ b_w.T, bf16)
        return maybe_cast(out * np.float32(self.scale), bf16)

    def merged_delta(self) -> np.ndarray:
        return (self.b.astype(np.float32) @ self.a.astype(np.float32)) * np.float32(self.scale)


@dataclass
class LayerBaseWeights:
    """Weights for one DeepSeek-V4.1-Flash transformer layer (4-stream mHC + Attn + MoE)."""

    # 4-stream Single-Pass mHC parameters
    mhc_mix: np.ndarray  # [4, 4] doubly-stochastic stream mixing matrix
    mhc_read: np.ndarray  # [4] stream read-in weights
    mhc_write: np.ndarray  # [4] stream write-out weights
    attn_norm: np.ndarray  # [D]
    q_proj: np.ndarray  # [D, D]
    k_proj: np.ndarray  # [D, D]
    v_proj: np.ndarray  # [D, D]
    o_proj: np.ndarray  # [D, D]
    ffn_norm: np.ndarray  # [D]
    # Shared expert SwiGLU
    shared_gate: np.ndarray  # [D, D]
    shared_up: np.ndarray  # [D, D]
    shared_down: np.ndarray  # [D, D]
    # Lightweight MoE router + routed experts (for verifying Tier 2 router bias)
    router_weight: np.ndarray  # [E, D]
    expert_weights: np.ndarray  # [E, D, D]


@dataclass
class DS41BaseWeights:
    """Complete synthetic or loaded DeepSeek-V4.1-Flash-1017 base weights."""

    config: DS41ModelConfig
    embed_tokens: np.ndarray  # [V, D]
    layers: Dict[int, LayerBaseWeights]
    final_norm: np.ndarray  # [D]
    lm_head: np.ndarray  # [V, D]
    dspark_mtp_proj: np.ndarray  # [D, D] (draft head projection)

    @classmethod
    def random_init(cls, cfg: DS41ModelConfig, seed: int = 42) -> "DS41BaseWeights":
        cfg.validate()
        rng = np.random.default_rng(seed)
        d = cfg.hidden_size
        v = cfg.vocab_size
        e = cfg.num_routed_experts
        scale = 1.0 / math.sqrt(d)

        embed_tokens = (rng.standard_normal((v, d)) * 0.25).astype(np.float32)
        layers: Dict[int, LayerBaseWeights] = {}
        for idx in range(cfg.num_hidden_layers):
            mix_logits = np.eye(cfg.n_streams, dtype=np.float32) * 2.5 + rng.standard_normal(
                (cfg.n_streams, cfg.n_streams)
            ).astype(np.float32) * 0.15
            mhc_mix = sinkhorn_doubly_stochastic(mix_logits)
            mhc_read = softmax(rng.standard_normal((cfg.n_streams,)).astype(np.float32) * 0.2)
            mhc_write = softmax(rng.standard_normal((cfg.n_streams,)).astype(np.float32) * 0.2)
            layers[idx] = LayerBaseWeights(
                mhc_mix=mhc_mix,
                mhc_read=mhc_read,
                mhc_write=mhc_write,
                attn_norm=np.ones((d,), dtype=np.float32),
                q_proj=(rng.standard_normal((d, d)) * scale).astype(np.float32),
                k_proj=(rng.standard_normal((d, d)) * scale).astype(np.float32),
                v_proj=(rng.standard_normal((d, d)) * scale).astype(np.float32),
                o_proj=(rng.standard_normal((d, d)) * scale * 0.5).astype(np.float32),
                ffn_norm=np.ones((d,), dtype=np.float32),
                shared_gate=(rng.standard_normal((d, d)) * scale).astype(np.float32),
                shared_up=(rng.standard_normal((d, d)) * scale).astype(np.float32),
                shared_down=(rng.standard_normal((d, d)) * scale * 0.5).astype(np.float32),
                router_weight=(rng.standard_normal((e, d)) * scale).astype(np.float32),
                expert_weights=(rng.standard_normal((e, d, d)) * scale * 0.25).astype(np.float32),
            )
        final_norm = np.ones((d,), dtype=np.float32)
        lm_head = (rng.standard_normal((v, d)) * scale).astype(np.float32)
        dspark_mtp_proj = (np.eye(d, dtype=np.float32) + rng.standard_normal((d, d)) * scale * 0.1).astype(
            np.float32
        )
        return cls(
            config=cfg,
            embed_tokens=embed_tokens,
            layers=layers,
            final_norm=final_norm,
            lm_head=lm_head,
            dspark_mtp_proj=dspark_mtp_proj,
        )

    def with_merged_coda(self, adapter: "LoopAdapterWeights") -> "DS41BaseWeights":
        """Return a new DS41BaseWeights with Coda LoRA (L36-L39) folded into base matrices."""
        new_layers: Dict[int, LayerBaseWeights] = {}
        for idx, lw in self.layers.items():
            if idx not in adapter.coda_loras:
                new_layers[idx] = lw
                continue
            loras = adapter.coda_loras[idx]

            def merge(mat: np.ndarray, key: str) -> np.ndarray:
                if key not in loras:
                    return mat
                return (mat.astype(np.float32) + loras[key].merged_delta()).astype(np.float32)

            new_layers[idx] = LayerBaseWeights(
                mhc_mix=lw.mhc_mix,
                mhc_read=lw.mhc_read,
                mhc_write=lw.mhc_write,
                attn_norm=lw.attn_norm,
                q_proj=merge(lw.q_proj, "self_attn.q_proj"),
                k_proj=merge(lw.k_proj, "self_attn.k_proj"),
                v_proj=merge(lw.v_proj, "self_attn.v_proj"),
                o_proj=merge(lw.o_proj, "self_attn.o_proj"),
                ffn_norm=lw.ffn_norm,
                shared_gate=merge(lw.shared_gate, "mlp.shared_experts.gate_proj"),
                shared_up=merge(lw.shared_up, "mlp.shared_experts.up_proj"),
                shared_down=merge(lw.shared_down, "mlp.shared_experts.down_proj"),
                router_weight=lw.router_weight,
                expert_weights=lw.expert_weights,
            )
        return DS41BaseWeights(
            config=self.config,
            embed_tokens=self.embed_tokens,
            layers=new_layers,
            final_norm=self.final_norm,
            lm_head=self.lm_head,
            dspark_mtp_proj=self.dspark_mtp_proj,
        )


@dataclass
class EntryGateWeights:
    """Zero-initialized workspace EntryGate (`entry.safetensors`).

    Formula for pass p >= 1:
        h_in^(p) = a + rms_norm(h_prev, weight=norm_weight, eps) * gamma_gate[stream] (+ step_embed[p-1])

    At initialization (`gamma_gate == 0`, `step_embed == 0`), `h_in^(p) == a` identically,
    preserving exact pretrained behavior at training step 0.
    """

    gamma_gate: np.ndarray  # [n_streams, hidden_size] (zero-init)
    norm_weight: np.ndarray  # [n_streams, hidden_size] (ones-init)
    pass_step_embeddings: Optional[np.ndarray] = None  # [max_depth - 1, n_streams, hidden_size]
    eps: float = 1e-6

    def apply(
        self,
        anchor: np.ndarray,
        h_prev: np.ndarray,
        pass_idx: int,
        bf16: bool = False,
    ) -> np.ndarray:
        if pass_idx < 1:
            raise ValueError(f"EntryGate is only invoked for pass_idx >= 1, got {pass_idx}")
        # anchor, h_prev shape: [S, 4, D]
        normed = rms_norm(h_prev, weight=self.norm_weight, eps=self.eps, bf16=bf16)
        gated = maybe_cast(normed * maybe_cast(self.gamma_gate, bf16), bf16)
        out = maybe_cast(maybe_cast(anchor, bf16) + gated, bf16)
        if self.pass_step_embeddings is not None:
            step_slot = min(pass_idx - 1, self.pass_step_embeddings.shape[0] - 1)
            out = maybe_cast(out + maybe_cast(self.pass_step_embeddings[step_slot], bf16), bf16)
        return out


@dataclass
class LoopAdapterWeights:
    """In-memory representation of a Looped-DeepSeek-V4.1-Flash adapter."""

    config: LoopAdapterConfig
    entry_gate: EntryGateWeights
    # layer_idx -> target_module_name -> LoRAPair
    core_loras: Dict[int, Dict[str, LoRAPair]]
    coda_loras: Dict[int, Dict[str, LoRAPair]]
    # Optional Tier 2 pass-conditioned MoE router biases: (layer_idx, pass_idx) -> [E]
    router_biases: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    # Optional distilled DSpark MTP draft projection
    distilled_dspark_proj: Optional[np.ndarray] = None

    @classmethod
    def zero_init(
        cls,
        model_cfg: DS41ModelConfig,
        adapter_cfg: LoopAdapterConfig,
        seed: int = 101,
    ) -> "LoopAdapterWeights":
        """Create an adapter at step-0 initialization (gamma_gate=0, B=0)."""
        rng = np.random.default_rng(seed)
        d = model_cfg.hidden_size
        entry = EntryGateWeights(
            gamma_gate=np.zeros((model_cfg.n_streams, d), dtype=np.float32),
            norm_weight=np.ones((model_cfg.n_streams, d), dtype=np.float32),
            pass_step_embeddings=(
                np.zeros((adapter_cfg.max_loop_depth - 1, model_cfg.n_streams, d), dtype=np.float32)
                if adapter_cfg.pass_step_embeddings
                else None
            ),
            eps=model_cfg.rms_norm_eps,
        )
        core_loras: Dict[int, Dict[str, LoRAPair]] = {}
        for layer in model_cfg.core_layers:
            core_loras[layer] = {}
            for mod in adapter_cfg.core_target_modules:
                a = (rng.standard_normal((adapter_cfg.core_lora_rank, d)) * 0.05).astype(np.float32)
                b = np.zeros((d, adapter_cfg.core_lora_rank), dtype=np.float32)
                core_loras[layer][mod] = LoRAPair(a=a, b=b, scale=adapter_cfg.core_lora_scale)

        coda_loras: Dict[int, Dict[str, LoRAPair]] = {}
        for layer in model_cfg.coda_layers:
            coda_loras[layer] = {}
            for mod in adapter_cfg.coda_target_modules:
                a = (rng.standard_normal((adapter_cfg.coda_lora_rank, d)) * 0.05).astype(np.float32)
                b = np.zeros((d, adapter_cfg.coda_lora_rank), dtype=np.float32)
                coda_loras[layer][mod] = LoRAPair(a=a, b=b, scale=adapter_cfg.coda_lora_scale)

        return cls(
            config=adapter_cfg,
            entry_gate=entry,
            core_loras=core_loras,
            coda_loras=coda_loras,
        )

    @classmethod
    def trained_synthetic(
        cls,
        model_cfg: DS41ModelConfig,
        adapter_cfg: LoopAdapterConfig,
        seed: int = 300,
    ) -> "LoopAdapterWeights":
        """Create a non-zero trained synthetic adapter mimicking R5-A@300 (or Tier 2)."""
        rng = np.random.default_rng(seed)
        d = model_cfg.hidden_size
        entry = EntryGateWeights(
            gamma_gate=(rng.standard_normal((model_cfg.n_streams, d)) * 0.25).astype(np.float32),
            norm_weight=(1.0 + rng.standard_normal((model_cfg.n_streams, d)) * 0.05).astype(
                np.float32
            ),
            pass_step_embeddings=(
                (rng.standard_normal((adapter_cfg.max_loop_depth - 1, model_cfg.n_streams, d)) * 0.08).astype(
                    np.float32
                )
                if adapter_cfg.pass_step_embeddings
                else None
            ),
            eps=model_cfg.rms_norm_eps,
        )
        core_loras: Dict[int, Dict[str, LoRAPair]] = {}
        for layer in model_cfg.core_layers:
            core_loras[layer] = {}
            for mod in adapter_cfg.core_target_modules:
                a = (rng.standard_normal((adapter_cfg.core_lora_rank, d)) * 0.08).astype(np.float32)
                b = (rng.standard_normal((d, adapter_cfg.core_lora_rank)) * 0.06).astype(np.float32)
                core_loras[layer][mod] = LoRAPair(a=a, b=b, scale=adapter_cfg.core_lora_scale)

        coda_loras: Dict[int, Dict[str, LoRAPair]] = {}
        for layer in model_cfg.coda_layers:
            coda_loras[layer] = {}
            for mod in adapter_cfg.coda_target_modules:
                a = (rng.standard_normal((adapter_cfg.coda_lora_rank, d)) * 0.08).astype(np.float32)
                b = (rng.standard_normal((d, adapter_cfg.coda_lora_rank)) * 0.06).astype(np.float32)
                coda_loras[layer][mod] = LoRAPair(a=a, b=b, scale=adapter_cfg.coda_lora_scale)

        router_biases: Dict[Tuple[int, int], np.ndarray] = {}
        if adapter_cfg.pass_conditioned_router:
            for layer in model_cfg.core_layers:
                for pass_idx in range(1, adapter_cfg.max_loop_depth):
                    router_biases[(layer, pass_idx)] = (
                        rng.standard_normal((model_cfg.num_routed_experts,)) * 0.35
                    ).astype(np.float32)

        distilled_mtp = None
        if adapter_cfg.dspark_mtp_distilled:
            distilled_mtp = (
                np.eye(d, dtype=np.float32) + rng.standard_normal((d, d)) * 0.05
            ).astype(np.float32)

        return cls(
            config=adapter_cfg,
            entry_gate=entry,
            core_loras=core_loras,
            coda_loras=coda_loras,
            router_biases=router_biases,
            distilled_dspark_proj=distilled_mtp,
        )


def apply_loopcd_hidden(
    h_first: np.ndarray,
    h_last: np.ndarray,
    omega: float,
    bf16: bool = False,
) -> np.ndarray:
    """LoopCD-Hidden (arXiv:2610.02185): h_cd = h_last + omega * (h_last - h_first)."""
    if omega == 0.0:
        return maybe_cast(h_last, bf16)
    h1 = maybe_cast(h_first, bf16)
    hr = maybe_cast(h_last, bf16)
    return maybe_cast(hr + np.float32(omega) * (hr - h1), bf16)


def _linear(
    x: np.ndarray,
    weight: np.ndarray,
    lora: Optional[LoRAPair],
    bf16: bool,
) -> np.ndarray:
    x_in = maybe_cast(x, bf16)
    w_in = maybe_cast(weight, bf16)
    out = maybe_cast(x_in @ w_in.T, bf16)
    if lora is not None:
        out = maybe_cast(out + lora.apply(x_in, bf16=bf16), bf16)
    return out


def _causal_attention(
    q: np.ndarray,  # [S, H, Dh]
    k_all: np.ndarray,  # [K, H, Dh]
    v_all: np.ndarray,  # [K, H, Dh]
    q_positions: np.ndarray,  # [S]
    k_positions: np.ndarray,  # [K]
    swa_window: Optional[int],
    bf16: bool,
) -> np.ndarray:
    """Exact causal multi-head attention with optional 128-token sliding window mask."""
    seq_len, n_heads, head_dim = q.shape
    scale = 1.0 / math.sqrt(float(head_dim))
    q32 = np.asarray(q, dtype=np.float32)
    k32 = np.asarray(k_all, dtype=np.float32)
    v32 = np.asarray(v_all, dtype=np.float32)

    # scores: [H, S, K]
    scores = np.einsum("shd,khd->hsk", q32, k32) * scale

    # Causal mask: k_pos <= q_pos
    rel = q_positions[:, None] - k_positions[None, :]  # [S, K]
    allowed = rel >= 0
    if swa_window is not None:
        allowed = allowed & (rel < int(swa_window))
    scores = np.where(allowed[None, :, :], scores, -1e9)
    probs = softmax(scores, axis=-1)
    out = np.einsum("hsk,khd->shd", probs, v32)
    return maybe_cast(out.reshape(seq_len, n_heads * head_dim), bf16)


def run_transformer_layer(
    h_streams: np.ndarray,  # [S, 4, D]
    layer_w: LayerBaseWeights,
    cfg: DS41ModelConfig,
    q_positions: np.ndarray,
    kv_append_fn,
    swa_window: Optional[int],
    loras: Optional[Dict[str, LoRAPair]] = None,
    router_bias: Optional[np.ndarray] = None,
    bf16: bool = False,
) -> np.ndarray:
    """Execute one 4-stream Single-Pass mHC transformer layer."""
    loras = loras or {}
    h = maybe_cast(h_streams, bf16)
    seq_len = h.shape[0]

    # 1. mHC read-in collapse across 4 streams -> [S, D]
    x_in = maybe_cast(np.einsum("c,scd->sd", layer_w.mhc_read, h), bf16)
    x_norm = rms_norm(x_in, weight=layer_w.attn_norm, eps=cfg.rms_norm_eps, bf16=bf16)

    q = _linear(x_norm, layer_w.q_proj, loras.get("self_attn.q_proj"), bf16).reshape(
        seq_len, cfg.num_heads, cfg.head_dim
    )
    k = _linear(x_norm, layer_w.k_proj, loras.get("self_attn.k_proj"), bf16).reshape(
        seq_len, cfg.num_heads, cfg.head_dim
    )
    v = _linear(x_norm, layer_w.v_proj, loras.get("self_attn.v_proj"), bf16).reshape(
        seq_len, cfg.num_heads, cfg.head_dim
    )

    k_all, v_all, k_positions = kv_append_fn(k, v)
    attn_ctx = _causal_attention(q, k_all, v_all, q_positions, k_positions, swa_window, bf16)
    attn_out = _linear(attn_ctx, layer_w.o_proj, loras.get("self_attn.o_proj"), bf16)

    # 2. mHC stream mixing + attention write-back
    h_mixed = maybe_cast(np.einsum("ij,sjd->sid", layer_w.mhc_mix, h), bf16)
    h = maybe_cast(h_mixed + np.einsum("c,sd->scd", layer_w.mhc_write, attn_out), bf16)

    # 3. FFN: shared expert SwiGLU + top-k routed MoE experts
    f_in = maybe_cast(np.einsum("c,scd->sd", layer_w.mhc_read, h), bf16)
    f_norm = rms_norm(f_in, weight=layer_w.ffn_norm, eps=cfg.rms_norm_eps, bf16=bf16)

    gate = _linear(f_norm, layer_w.shared_gate, loras.get("mlp.shared_experts.gate_proj"), bf16)
    up = _linear(f_norm, layer_w.shared_up, loras.get("mlp.shared_experts.up_proj"), bf16)
    shared_mid = maybe_cast(silu(gate) * up, bf16)
    shared_out = _linear(
        shared_mid, layer_w.shared_down, loras.get("mlp.shared_experts.down_proj"), bf16
    )

    # MoE router (with optional Tier 2 pass-conditioned bias)
    router_logits = maybe_cast(f_norm @ maybe_cast(layer_w.router_weight, bf16).T, bf16)
    if router_bias is not None:
        router_logits = maybe_cast(router_logits + maybe_cast(router_bias, bf16)[None, :], bf16)
    top_k = min(cfg.top_k_experts, cfg.num_routed_experts)
    # Deterministic top-k selection
    top_idx = np.argsort(-router_logits, axis=-1)[:, :top_k]
    top_logits = np.take_along_axis(router_logits, top_idx, axis=-1)
    top_probs = softmax(top_logits, axis=-1)

    routed_out = np.zeros_like(shared_out, dtype=np.float32)
    for t in range(seq_len):
        for k_i in range(top_k):
            e_id = int(top_idx[t, k_i])
            w_e = maybe_cast(layer_w.expert_weights[e_id], bf16)
            routed_out[t] += top_probs[t, k_i] * maybe_cast(f_norm[t] @ w_e.T, bf16)
    ffn_out = maybe_cast(shared_out + maybe_cast(routed_out, bf16), bf16)

    h_mixed2 = maybe_cast(np.einsum("ij,sjd->sid", layer_w.mhc_mix, h), bf16)
    h_out = maybe_cast(h_mixed2 + np.einsum("c,sd->scd", layer_w.mhc_write, ffn_out), bf16)
    return h_out


@dataclass
class ForwardResult:
    """Outputs and diagnostics from a single forward step (prefill or decode)."""

    logits: np.ndarray  # [S, V]
    final_hidden: np.ndarray  # [S, D]
    anchor: Optional[np.ndarray]  # [S, 4, D]
    mtp_draft_hidden: np.ndarray  # [S, D]
    encoder_kv_fingerprint: str
    graph_spec: Optional[StaticCudaGraphSpec] = None


class FlareLoopedEngine:
    """Native Flare static-unrolled recurrent-depth execution engine."""

    def __init__(
        self,
        base_weights: DS41BaseWeights,
        adapter: Optional[LoopAdapterWeights] = None,
        bf16: bool = False,
        disable_swa_isolation_for_ablation: bool = False,
    ) -> None:
        self.cfg = base_weights.config
        self.base = base_weights
        self.adapter = adapter
        self.bf16 = bool(bf16)
        self.max_depth = adapter.config.max_loop_depth if adapter is not None else 1
        self.encoder_kv = SharedEncoderKVCache(self.cfg, dtype=np.float32)
        self.swa_kv = IsolatedSwaKVPool(
            self.cfg,
            max_depth=max(self.max_depth, 1),
            dtype=np.float32,
            disable_isolation_for_ablation=disable_swa_isolation_for_ablation,
        )
        self.tokens_processed: int = 0

    def reset(self) -> None:
        self.encoder_kv = SharedEncoderKVCache(self.cfg, dtype=np.float32)
        self.swa_kv = IsolatedSwaKVPool(
            self.cfg,
            max_depth=max(self.max_depth, 1),
            dtype=np.float32,
            disable_isolation_for_ablation=self.swa_kv.disable_isolation_for_ablation,
        )
        self.tokens_processed = 0

    def forward(
        self,
        token_ids: Sequence[int],
        loop_depth: int = 1,
        loopcd_omega: Optional[float] = None,
    ) -> ForwardResult:
        if loop_depth > 1 and self.adapter is None:
            raise ValueError("Cannot run loop_depth > 1 without a loaded LoopAdapterWeights")
        if loop_depth == 1 and self.adapter is not None and self.adapter.config.coda_mode == "merge":
            raise ValueError("Cannot execute bit-exact T=1 on a merged-coda engine")

        adapter_cfg = (
            self.adapter.config
            if self.adapter is not None
            else LoopAdapterConfig(hidden_size=self.cfg.hidden_size, max_loop_depth=2)
        )
        omega = (
            0.0
            if loop_depth == 1
            else (adapter_cfg.loopcd_omega if loopcd_omega is None else float(loopcd_omega))
        )
        # Compile static unrolled graph plan for this depth
        effective_adapter_cfg = LoopAdapterConfig.from_dict(
            {**adapter_cfg.to_dict(), "loopcd_omega": omega}
        )
        graph = compile_unrolled_graph(self.cfg, effective_adapter_cfg, loop_depth=loop_depth)

        ids = np.asarray(token_ids, dtype=np.int64)
        seq_len = int(ids.shape[0])
        q_positions = np.arange(self.tokens_processed, self.tokens_processed + seq_len, dtype=np.int64)

        # Embed tokens and broadcast into 4-stream HyperConnection tensor [S, 4, D]
        emb = maybe_cast(self.base.embed_tokens[ids], self.bf16)  # [S, D]
        h = np.broadcast_to(emb[:, None, :], (seq_len, self.cfg.n_streams, self.cfg.hidden_size)).copy()

        anchor: Optional[np.ndarray] = None
        h_pass0_out: Optional[np.ndarray] = None
        encoder_fp_before_core: Optional[str] = None
        final_hidden: Optional[np.ndarray] = None
        logits: Optional[np.ndarray] = None
        mtp_hidden: Optional[np.ndarray] = None

        self.encoder_kv.unfreeze_writes()

        for op in graph.ops:
            if op.op_kind == "encoder_layer":
                layer_idx = int(op.layer_idx)

                def _enc_append(k: np.ndarray, v: np.ndarray, li: int = layer_idx):
                    k_all, v_all = self.encoder_kv.append(li, k, v)
                    k_pos = np.arange(k_all.shape[0], dtype=np.int64)
                    return k_all, v_all, k_pos

                h = run_transformer_layer(
                    h,
                    self.base.layers[layer_idx],
                    self.cfg,
                    q_positions,
                    _enc_append,
                    swa_window=None,
                    loras=None,
                    router_bias=None,
                    bf16=self.bf16,
                )
            elif op.op_kind == "prelude_layer":
                if encoder_fp_before_core is None:
                    # Freeze L0-L20 encoder KV as soon as encoder finishes!
                    self.encoder_kv.freeze_writes()
                    encoder_fp_before_core = self.encoder_kv.fingerprint()
                layer_idx = int(op.layer_idx)
                ring = self.swa_kv.ring(layer_idx, 0)
                h = run_transformer_layer(
                    h,
                    self.base.layers[layer_idx],
                    self.cfg,
                    q_positions,
                    ring.append_and_read,
                    swa_window=self.cfg.swa_window,
                    loras=None,
                    router_bias=None,
                    bf16=self.bf16,
                )
            elif op.op_kind == "anchor_capture":
                anchor = h.copy()
            elif op.op_kind == "entry_gate":
                assert self.adapter is not None and anchor is not None
                h = self.adapter.entry_gate.apply(anchor, h, pass_idx=op.pass_idx, bf16=self.bf16)
            elif op.op_kind == "core_layer":
                layer_idx = int(op.layer_idx)
                slot = int(op.swa_slot)
                ring = self.swa_kv.ring(layer_idx, slot)
                loras = (
                    self.adapter.core_loras.get(layer_idx)
                    if (op.apply_core_lora and self.adapter is not None)
                    else None
                )
                r_bias = (
                    self.adapter.router_biases.get((layer_idx, op.pass_idx))
                    if (op.apply_router_bias and self.adapter is not None)
                    else None
                )
                h = run_transformer_layer(
                    h,
                    self.base.layers[layer_idx],
                    self.cfg,
                    q_positions,
                    ring.append_and_read,
                    swa_window=self.cfg.swa_window,
                    loras=loras,
                    router_bias=r_bias,
                    bf16=self.bf16,
                )
                if op.pass_idx == 0 and layer_idx == self.cfg.core_end_layer:
                    h_pass0_out = h.copy()
            elif op.op_kind == "loopcd_hidden":
                assert h_pass0_out is not None
                h = apply_loopcd_hidden(h_pass0_out, h, omega=op.loopcd_omega, bf16=self.bf16)
            elif op.op_kind == "coda_layer":
                layer_idx = int(op.layer_idx)
                ring = self.swa_kv.ring(layer_idx, 0)
                loras = (
                    self.adapter.coda_loras.get(layer_idx)
                    if (op.apply_coda_lora and self.adapter is not None)
                    else None
                )
                h = run_transformer_layer(
                    h,
                    self.base.layers[layer_idx],
                    self.cfg,
                    q_positions,
                    ring.append_and_read,
                    swa_window=self.cfg.swa_window,
                    loras=loras,
                    router_bias=None,
                    bf16=self.bf16,
                )
            elif op.op_kind == "lm_head":
                # Collapse 4 streams by mean -> final RMSNorm -> frozen LM head
                collapsed = maybe_cast(np.mean(h, axis=1), self.bf16)
                final_hidden = rms_norm(
                    collapsed, weight=self.base.final_norm, eps=self.cfg.rms_norm_eps, bf16=self.bf16
                )
                logits = maybe_cast(final_hidden @ maybe_cast(self.base.lm_head, self.bf16).T, self.bf16)
            elif op.op_kind == "dspark_mtp_draft":
                assert final_hidden is not None
                mtp_w = (
                    self.adapter.distilled_dspark_proj
                    if (
                        loop_depth > 1
                        and self.adapter is not None
                        and self.adapter.distilled_dspark_proj is not None
                    )
                    else self.base.dspark_mtp_proj
                )
                mtp_hidden = maybe_cast(final_hidden @ maybe_cast(mtp_w, self.bf16).T, self.bf16)
            else:
                raise ValueError(f"Unknown graph op kind: {op.op_kind}")

        # Verify L0-L20 shared encoder KV stayed 100% untouched throughout core/coda
        encoder_fp_after = self.encoder_kv.fingerprint()
        if encoder_fp_before_core is not None and encoder_fp_after != encoder_fp_before_core:
            raise RuntimeError("Invariant violation: L0-L20 shared encoder KV changed during core passes")
        self.encoder_kv.unfreeze_writes()
        self.tokens_processed += seq_len

        assert logits is not None and final_hidden is not None and mtp_hidden is not None
        return ForwardResult(
            logits=logits,
            final_hidden=final_hidden,
            anchor=anchor,
            mtp_draft_hidden=mtp_hidden,
            encoder_kv_fingerprint=encoder_fp_after,
            graph_spec=graph,
        )


class VllmLoopReferenceEngine:
    """Independent eager implementation mirroring `jasontitus/mlx-stq-trainer/vllm_loop`.

    Does NOT use Flare's `StaticCudaGraphSpec` or `IsolatedSwaKVPool`; instead maintains
    plain per-pass Python lists of KV tensors truncated to the 128-token SWA window
    (exactly as `--enforce-eager --no-swa-bounded-replay` does in `vllm_loop`).
    """

    def __init__(
        self,
        base_weights: DS41BaseWeights,
        adapter: LoopAdapterWeights,
        bf16: bool = False,
    ) -> None:
        self.cfg = base_weights.config
        self.base = base_weights
        self.adapter = adapter
        self.bf16 = bool(bf16)
        self.tokens_processed: int = 0
        # Simple eager KV stores: (layer_idx, pass_idx) -> (k_list, v_list)
        self._kv: Dict[Tuple[int, int], Tuple[List[np.ndarray], List[np.ndarray]]] = {}

    def _append_eager_kv(
        self,
        layer_idx: int,
        pass_idx: int,
        k: np.ndarray,
        v: np.ndarray,
        swa_window: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (layer_idx, pass_idx)
        if key not in self._kv:
            self._kv[key] = ([], [])
        ks, vs = self._kv[key]
        ks.append(np.array(k, dtype=np.float32, copy=True))
        vs.append(np.array(v, dtype=np.float32, copy=True))
        k_cat = np.concatenate(ks, axis=0)
        v_cat = np.concatenate(vs, axis=0)
        total = k_cat.shape[0]
        all_pos = np.arange(total, dtype=np.int64)
        if swa_window is not None:
            start_pos = total - int(k.shape[0])
            min_needed = max(0, start_pos - swa_window + 1)
            return k_cat[min_needed:], v_cat[min_needed:], all_pos[min_needed:]
        return k_cat, v_cat, all_pos

    def forward(
        self,
        token_ids: Sequence[int],
        loop_depth: int = 2,
        loopcd_omega: Optional[float] = None,
    ) -> ForwardResult:
        ids = np.asarray(token_ids, dtype=np.int64)
        seq_len = int(ids.shape[0])
        q_positions = np.arange(self.tokens_processed, self.tokens_processed + seq_len, dtype=np.int64)
        omega = (
            0.0
            if loop_depth == 1
            else (self.adapter.config.loopcd_omega if loopcd_omega is None else float(loopcd_omega))
        )

        emb = maybe_cast(self.base.embed_tokens[ids], self.bf16)
        h = np.broadcast_to(emb[:, None, :], (seq_len, self.cfg.n_streams, self.cfg.hidden_size)).copy()

        # L0-L20 shared encoder
        for layer_idx in self.cfg.encoder_layers:
            h = run_transformer_layer(
                h,
                self.base.layers[layer_idx],
                self.cfg,
                q_positions,
                lambda k, v, li=layer_idx: self._append_eager_kv(li, 0, k, v, None),
                swa_window=None,
                loras=None,
                router_bias=None,
                bf16=self.bf16,
            )

        # L21-L23 prelude
        for layer_idx in self.cfg.prelude_layers:
            h = run_transformer_layer(
                h,
                self.base.layers[layer_idx],
                self.cfg,
                q_positions,
                lambda k, v, li=layer_idx: self._append_eager_kv(li, 0, k, v, self.cfg.swa_window),
                swa_window=self.cfg.swa_window,
                loras=None,
                router_bias=None,
                bf16=self.bf16,
            )

        anchor = h.copy()
        h_pass0_out: Optional[np.ndarray] = None

        # L24-L35 recurrent core (T passes)
        for p in range(loop_depth):
            if p >= 1:
                h = self.adapter.entry_gate.apply(anchor, h, pass_idx=p, bf16=self.bf16)
            for layer_idx in self.cfg.core_layers:
                loras = self.adapter.core_loras.get(layer_idx) if p >= 1 else None
                r_bias = (
                    self.adapter.router_biases.get((layer_idx, p))
                    if (p >= 1 and self.adapter.config.pass_conditioned_router)
                    else None
                )
                h = run_transformer_layer(
                    h,
                    self.base.layers[layer_idx],
                    self.cfg,
                    q_positions,
                    lambda k, v, li=layer_idx, pi=p: self._append_eager_kv(
                        li, pi, k, v, self.cfg.swa_window
                    ),
                    swa_window=self.cfg.swa_window,
                    loras=loras,
                    router_bias=r_bias,
                    bf16=self.bf16,
                )
            if p == 0:
                h_pass0_out = h.copy()

        if loop_depth > 1:
            assert h_pass0_out is not None
            h = apply_loopcd_hidden(h_pass0_out, h, omega=omega, bf16=self.bf16)

        # L36-L39 coda
        use_coda_lora = loop_depth > 1 and self.adapter.config.coda_mode == "dual"
        for layer_idx in self.cfg.coda_layers:
            loras = self.adapter.coda_loras.get(layer_idx) if use_coda_lora else None
            h = run_transformer_layer(
                h,
                self.base.layers[layer_idx],
                self.cfg,
                q_positions,
                lambda k, v, li=layer_idx: self._append_eager_kv(li, 0, k, v, self.cfg.swa_window),
                swa_window=self.cfg.swa_window,
                loras=loras,
                router_bias=None,
                bf16=self.bf16,
            )

        collapsed = maybe_cast(np.mean(h, axis=1), self.bf16)
        final_hidden = rms_norm(
            collapsed, weight=self.base.final_norm, eps=self.cfg.rms_norm_eps, bf16=self.bf16
        )
        logits = maybe_cast(final_hidden @ maybe_cast(self.base.lm_head, self.bf16).T, self.bf16)
        mtp_w = (
            self.adapter.distilled_dspark_proj
            if (loop_depth > 1 and self.adapter.distilled_dspark_proj is not None)
            else self.base.dspark_mtp_proj
        )
        mtp_hidden = maybe_cast(final_hidden @ maybe_cast(mtp_w, self.bf16).T, self.bf16)

        self.tokens_processed += seq_len
        return ForwardResult(
            logits=logits,
            final_hidden=final_hidden,
            anchor=anchor,
            mtp_draft_hidden=mtp_hidden,
            encoder_kv_fingerprint="",
            graph_spec=None,
        )
