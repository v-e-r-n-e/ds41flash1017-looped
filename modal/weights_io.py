"""Shared DeepSeek-V4.1-Flash-1017 quantized weight loader, Engram CPU offload,
and canonical ``vllm_loop`` + ``flare/packager`` adapter checkpoint exporter.

Handles the real-world mixed-precision checkpoint structure of
``deepseek-ai/DeepSeek-V4.1-Flash-1017``:
  - Blockwise FP8 dense/attention/shared-expert weights (``float8_e4m3fn`` + ``weight_scale_inv``)
  - OCP MXFP4 MoE routed experts & Engram tables (packed E2M1 uint8 nibbles + UE8M0 per-32 scales)
  - 196B Engram lookup tables (``layers.1.engram.*``, ``layers.14.engram.*``) pinned on host CPU RAM
    with on-demand gather transfer to GPU so single-GPU L0-L20 precompute never OOMs.
  - On-the-fly dequantizing ``QuantizedFrozenLinear`` (with custom ``autograd.Function``) so
    frozen L21-L39 consumer weights stay compressed (FP8/MXFP4) in H200 VRAM during training
    while passing exact BF16 activations and exact gradients into trainable LoRA/EntryGate/Router adapters.
  - Exact ``vllm_loop`` (``dsv41_loop``) + ``flare/packager/package_loop.py`` checkpoint export:
    ``loop.json``, ``entry.safetensors``, ``core/adapter_config.json`` + ``core/adapter_model.safetensors``,
    ``coda/adapter_config.json`` + ``coda/adapter_model.safetensors``, plus optional ``router/``.

Zero hard top-level dependency on ``numpy`` or ``torch`` so standalone ``modal run --help``
succeeds cleanly in lightweight local CLI virtual environments.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # optional at parse time for standalone `modal run`
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from .config import (
    BASE_MODEL_REPO,
    DS41_ARCH,
    FLARE_REPO,
    FLARE_REVISION,
    assert_no_secrets,
)

# Exact OCP MXFP4 (E2M1) 4-bit floating-point lookup table (16 entries: 0..7 positive, 8..15 negative)
MXFP4_E2M1_LUT: Tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Native DeepSeek-V4.1-Flash-1017 linear projection paths matching official
# model.safetensors.index.json and jasontitus/mlx-stq-trainer/vllm_loop.
DSV41_NATIVE_TARGET_MODULES: Tuple[str, ...] = (
    "attn.wq_a",
    "attn.wq_b",
    "attn.wkv",
    "attn.wo_a.g0",
    "attn.wo_a.g1",
    "attn.wo_a.g2",
    "attn.wo_a.g3",
    "attn.wo_a.g4",
    "attn.wo_a.g5",
    "attn.wo_a.g6",
    "attn.wo_a.g7",
    "attn.wo_b",
    "ffn.shared_experts.w1",
    "ffn.shared_experts.w3",
    "ffn.shared_experts.w2",
)

# Default canonical target modules matching flare/reference/config.py and R5-A@300
DEFAULT_CORE_TARGET_MODULES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "mlp.shared_experts.down_proj",
)

# Fallback DeepSeek MLA / V4.1 linear projection names when base checkpoint uses compressed MLA projections
MLA_FALLBACK_TARGET_MODULES: Tuple[str, ...] = (
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "mlp.shared_experts.down_proj",
)

_ENGRAM_LARGE_TABLE_TOKENS: Tuple[str, ...] = (
    "embed",
    "table",
    "ngram",
    "hash_table",
    "engram_weight",
)


def is_engram_weight_key(key: str) -> bool:
    """Return True if ``key`` belongs to a large Engram lookup table that must stay on CPU RAM.

    Matches large lookup tables (e.g. ``layers.1.engram.embed.weight``, ``layers.14.engram.embed.scale``,
    ``model.layers.14.engram.hash_table.scales``) while excluding the tiny GPU projection weights
    (``layers.1.engram.wkv.{weight,scale}``, ``q_weight``, ``k_weight``).
    """
    low = key.lower()
    idx = low.find("engram")
    if idx < 0:
        return False
    after_engram = low[idx + len("engram") :]
    return any(tok in after_engram for tok in ("embed", "table", "ngram", "hash_table")) or "engram_weight" in low


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def _build_fp8_e4m3_lut() -> Tuple[float, ...]:
    """Build exact 256-entry IEEE FP8 E4M3FN (1-4-3, bias 7, no inf, S.1111.111=NaN->0) LUT."""
    lut: List[float] = []
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0x0F and man == 7:
            val = 0.0
        elif exp > 0:
            val = (1.0 + man / 8.0) * math.ldexp(1.0, exp - 7)
        else:
            val = (man / 8.0) * math.ldexp(1.0, -6)
        lut.append(sign * val)
    return tuple(lut)


FP8_E4M3_LUT: Tuple[float, ...] = _build_fp8_e4m3_lut()


def dequantize_mxfp8_block_numpy(
    weight_u8: Any,
    scale_e8m0_u8: Any,
    block_size: Tuple[int, int] = (32, 32),
) -> Any:
    """Dequantize official DeepSeek-V4.1 block-[32,32] F8_E4M3 weight + F8_E8M0 scale to float32.

    Matches ``deepseek-ai/DeepSeek-V4.1-Flash-1017`` trunk linears (``*.weight`` ``F8_E4M3`` +
    ``*.scale`` ``F8_E8M0`` with ``weight_block_size: [32, 32]``).
    """
    if np is None:
        raise RuntimeError("numpy is required for dequantize_mxfp8_block_numpy")
    w_codes = np.asarray(weight_u8, dtype=np.uint8)
    scales = np.asarray(scale_e8m0_u8, dtype=np.uint8)
    lut = np.asarray(FP8_E4M3_LUT, dtype=np.float32)
    w_f32 = lut[w_codes]
    exp_i32 = scales.astype(np.int32) - 127
    s_f32 = np.where(scales == 255, 0.0, np.ldexp(np.ones_like(exp_i32, dtype=np.float32), exp_i32))
    if w_f32.ndim == 2 and s_f32.ndim == 2:
        m, n = w_f32.shape
        sm, sn = s_f32.shape
        bm = block_size[0] if sm * block_size[0] >= m else max(1, math.ceil(m / sm))
        bn = block_size[1] if sn * block_size[1] >= n else max(1, math.ceil(n / sn))
        expanded = np.repeat(np.repeat(s_f32, bm, axis=0), bn, axis=1)[:m, :n]
        return w_f32 * expanded
    return w_f32 * s_f32


def dequantize_engram_records_numpy(
    codes_u8: Any,
    scales_e8m0_u8: Any,
    group_size: int = 32,
) -> Any:
    """Dequantize DeepSeek-V4.1 Engram MXFP8 rows (``[R, 256]`` F8_E4M3 + ``[R, 8]`` F8_E8M0) to float32."""
    if np is None:
        raise RuntimeError("numpy is required for dequantize_engram_records_numpy")
    codes = np.asarray(codes_u8, dtype=np.uint8)
    scales = np.asarray(scales_e8m0_u8, dtype=np.uint8)
    lut = np.asarray(FP8_E4M3_LUT, dtype=np.float32)
    vals = lut[codes]
    exp_i32 = scales.astype(np.int32) - 127
    s_f32 = np.where(scales == 255, 0.0, np.ldexp(np.ones_like(exp_i32, dtype=np.float32), exp_i32))
    d_dim = vals.shape[-1]
    s_exp = np.repeat(s_f32, group_size, axis=-1)[..., :d_dim]
    return vals * s_exp


_FP8_LUT_TORCH_CACHE: Dict[str, Any] = {}
_MXFP4_LUT_TORCH_CACHE: Dict[str, Any] = {}


def dequantize_mxfp8_block_torch(
    weight_u8: Any,
    scale_e8m0_u8: Any,
    *,
    block_size: Tuple[int, int] = (32, 32),
    dtype: Any = None,
) -> Any:
    """Dequantize DeepSeek-V4.1 block-[32,32] F8_E4M3 (uint8 or float8_e4m3fn) + F8_E8M0 scale."""
    import torch

    out_dtype = dtype or torch.bfloat16
    fp8_e4m3 = getattr(torch, "float8_e4m3fn", None)
    if fp8_e4m3 is not None and weight_u8.dtype == fp8_e4m3:
        w_f32 = weight_u8.to(dtype=torch.float32)
    elif weight_u8.dtype == torch.uint8:
        if fp8_e4m3 is not None:
            w_f32 = weight_u8.view(fp8_e4m3).to(dtype=torch.float32)
        else:
            dev_key = str(weight_u8.device)
            lut = _FP8_LUT_TORCH_CACHE.get(dev_key)
            if lut is None:
                lut = torch.tensor(FP8_E4M3_LUT, device=weight_u8.device, dtype=torch.float32)
                _FP8_LUT_TORCH_CACHE[dev_key] = lut
            w_f32 = lut[weight_u8.to(dtype=torch.long)]
    else:
        w_f32 = weight_u8.to(dtype=torch.float32)

    if scale_e8m0_u8 is None:
        return w_f32.to(dtype=out_dtype)

    s_raw = scale_e8m0_u8.to(device=weight_u8.device)
    if s_raw.dtype == torch.uint8:
        exp_f = s_raw.to(dtype=torch.float32) - 127.0
        s_f32 = torch.where(s_raw == 255, torch.zeros_like(exp_f), torch.exp2(exp_f))
    else:
        s_f32 = s_raw.to(dtype=torch.float32)

    if w_f32.ndim == 2 and s_f32.ndim == 2:
        m, n = int(w_f32.shape[0]), int(w_f32.shape[1])
        sm, sn = int(s_f32.shape[0]), int(s_f32.shape[1])
        bm = block_size[0] if sm * block_size[0] >= m else max(1, math.ceil(m / sm))
        bn = block_size[1] if sn * block_size[1] >= n else max(1, math.ceil(n / sn))
        expanded = s_f32.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:m, :n]
        return (w_f32 * expanded).to(dtype=out_dtype)
    return (w_f32 * s_f32).to(dtype=out_dtype)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Quantization Decoders (Local Unit-Testable Without Torch)
# ---------------------------------------------------------------------------
def dequantize_fp8_blockwise_numpy(
    weight_fp32_or_raw: Any,
    scale_inv: Any,
    block_size: Tuple[int, int] = (128, 128),
) -> Any:
    """Dequantize a 2D block-scaled FP8 tensor using its ``weight_scale_inv`` block scales."""
    if np is None:
        raise RuntimeError("numpy is required for dequantize_fp8_blockwise_numpy")
    w = np.asarray(weight_fp32_or_raw, dtype=np.float32)
    s = np.asarray(scale_inv, dtype=np.float32)
    if s.ndim == 0 or s.size == 1:
        return w * float(s.reshape(-1)[0])
    if w.ndim == 2 and s.ndim == 1 and s.shape[0] == w.shape[0]:
        return w * s[:, None]
    if w.ndim == 2 and s.ndim == 2:
        m, n = w.shape
        sm, sn = s.shape
        bm = max(1, math.ceil(m / sm)) if sm > 1 else m
        bn = max(1, math.ceil(n / sn)) if sn > 1 else n
        if block_size != (128, 128):
            bm = max(1, min(bm, block_size[0])) if sm * block_size[0] >= m else bm
            bn = max(1, min(bn, block_size[1])) if sn * block_size[1] >= n else bn
        expanded = np.repeat(np.repeat(s, bm, axis=0), bn, axis=1)[:m, :n]
        return w * expanded
    return w * s


def dequantize_mxfp4_numpy(
    packed_u8: Any,
    scales_u8: Any,
    block_size: int = 32,
) -> Any:
    """Dequantize OCP MXFP4 (packed E2M1 uint8 nibbles + UE8M0 per-32 exponent scales) to float32."""
    if np is None:
        raise RuntimeError("numpy is required for dequantize_mxfp4_numpy")
    packed = np.asarray(packed_u8, dtype=np.uint8)
    scales = np.asarray(scales_u8, dtype=np.uint8)
    lut = np.asarray(MXFP4_E2M1_LUT, dtype=np.float32)

    low = packed & np.uint8(0x0F)
    high = (packed >> np.uint8(4)) & np.uint8(0x0F)
    unpacked_idx = np.stack([low, high], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    vals = lut[unpacked_idx]

    # UE8M0 shared exponent: 2^(e - 127), clamping 255 (NaN sentinel) to 0.0
    exp_i32 = scales.astype(np.int32) - 127
    scale_f32 = np.where(scales == 255, 0.0, np.ldexp(np.ones_like(exp_i32, dtype=np.float32), exp_i32))
    k_dim = vals.shape[-1]
    scale_exp = np.repeat(scale_f32, block_size, axis=-1)[..., :k_dim]
    return vals * scale_exp


# ---------------------------------------------------------------------------
# Native PyTorch FP8 / MXFP4 Dequantizers & On-the-Fly QuantizedFrozenLinear
# ---------------------------------------------------------------------------
def dequantize_fp8_blockwise_torch(
    weight: Any,
    scale_inv: Optional[Any],
    *,
    dtype: Any = None,
) -> Any:
    """Dequantize FP8 (``float8_e4m3fn``/``float8_e5m2``) tensor with blockwise ``weight_scale_inv``."""
    import torch

    out_dtype = dtype or torch.bfloat16
    w_f32 = weight.to(dtype=torch.float32)
    if scale_inv is None:
        return w_f32.to(dtype=out_dtype)

    s = scale_inv.to(device=weight.device, dtype=torch.float32)
    if s.ndim == 0 or s.numel() == 1:
        return (w_f32 * s.reshape(())).to(dtype=out_dtype)
    if w_f32.ndim == 2 and s.ndim == 1 and s.shape[0] == w_f32.shape[0]:
        return (w_f32 * s.unsqueeze(1)).to(dtype=out_dtype)
    if w_f32.ndim == 2 and s.ndim == 2:
        m, n = w_f32.shape
        sm, sn = s.shape
        bm = max(1, math.ceil(m / sm)) if sm > 1 else m
        bn = max(1, math.ceil(n / sn)) if sn > 1 else n
        expanded = s.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:m, :n]
        return (w_f32 * expanded).to(dtype=out_dtype)
    return (w_f32 * s).to(dtype=out_dtype)


def dequantize_mxfp4_torch(
    packed_u8: Any,
    scales_u8: Any,
    *,
    block_size: int = 32,
    dtype: Any = None,
) -> Any:
    """Dequantize OCP MXFP4 (packed E2M1 uint8 + UE8M0 per-32 exponent scales) to BF16/FP32.

    Uses exact register-level IEEE-754 ``int32`` bit-math (zero ``int64`` temporaries,
    zero global LUT gather, zero ``torch.exp2``) for ~5x faster PyTorch execution.
    """
    import torch

    out_dtype = dtype or torch.bfloat16
    dev = packed_u8.device
    p_i32 = packed_u8.to(dtype=torch.int32)
    low = p_i32 & 0x0F
    high = (p_i32 >> 4) & 0x0F
    # Interleave even (low) and odd (high) nibbles in int32
    nibbles = torch.stack((low, high), dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)

    # Exact OCP E2M1 -> IEEE-754 float32 bit-math:
    #   mag == 0 -> 0x00000000 (0.0)
    #   mag == 1 -> 0x3F000000 (0.5)
    #   mag >= 2 -> (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)  (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    mag = nibbles & 7
    normal_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
    mag_bits = torch.where(mag > 1, normal_bits, torch.where(mag == 1, 0x3F000000, 0))
    vals = mag_bits.view(torch.float32)
    vals = torch.where((nibbles & 8) != 0, -vals, vals)

    scales = scales_u8 if scales_u8.device == dev else scales_u8.to(device=dev)
    if scales.dtype == torch.uint8:
        # Exact UE8M0 -> IEEE-754 float32: 255 -> 0.0, 0 -> 2^-127 (0x00400000), s -> (s << 23)
        s_i32 = scales.to(dtype=torch.int32)
        s_bits = torch.where(s_i32 == 255, 0, torch.where(s_i32 == 0, 0x00400000, s_i32 << 23))
        scale_f32 = s_bits.view(torch.float32)
    else:
        scale_f32 = scales.to(dtype=torch.float32)

    k_dim = vals.shape[-1]
    if k_dim == scale_f32.shape[-1] * block_size:
        # Zero-copy broadcast multiply over [..., n_blocks, block_size] (avoids repeat_interleave alloc)
        out = (vals.reshape(*vals.shape[:-1], scale_f32.shape[-1], block_size) * scale_f32.unsqueeze(-1)).reshape_as(
            vals
        )
    else:
        scale_exp = scale_f32.repeat_interleave(block_size, dim=-1)[..., :k_dim]
        out = vals * scale_exp
    return out.to(dtype=out_dtype)


def build_quantized_frozen_linear(
    *,
    quant_mode: str,
    weight_data: Any,
    scale_data: Optional[Any],
    bias: Optional[Any] = None,
    compute_dtype: Any = None,
) -> Any:
    """Create a frozen linear module that keeps FP8/MXFP4 weights compressed in VRAM.

    Dequantizes weights on the fly during forward AND backward via a custom
    ``torch.autograd.Function`` so frozen base layers never materialize permanent
    BF16 copies (avoiding 2x-4x VRAM blowup on H200) while preserving exact
    BF16 activations and exact input gradients for downstream LoRA/EntryGate/Router training.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dtype_eff = compute_dtype or torch.bfloat16

    class _QuantizedLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            w_q: torch.Tensor,
            s_q: Optional[torch.Tensor],
            b: Optional[torch.Tensor],
            mode: str,
            out_dtype: Any,
        ) -> torch.Tensor:
            ctx.mode = mode
            ctx.out_dtype = out_dtype
            ctx.save_for_backward(w_q, s_q if s_q is not None else torch.empty(0, device=w_q.device))
            ctx.has_scale = s_q is not None
            if mode == "fp8":
                w_mat = dequantize_fp8_blockwise_torch(w_q, s_q, dtype=out_dtype)
            elif mode == "mxfp8_block":
                w_mat = dequantize_mxfp8_block_torch(w_q, s_q, dtype=out_dtype)
            elif mode == "mxfp4":
                w_mat = dequantize_mxfp4_torch(w_q, s_q, dtype=out_dtype)
            else:
                w_mat = w_q.to(dtype=out_dtype)
            b_mat = b.to(dtype=out_dtype) if b is not None else None
            return F.linear(x.to(dtype=out_dtype), w_mat, b_mat)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
            w_q, s_saved = ctx.saved_tensors
            s_q = s_saved if ctx.has_scale else None
            if ctx.mode == "fp8":
                w_mat = dequantize_fp8_blockwise_torch(w_q, s_q, dtype=ctx.out_dtype)
            elif ctx.mode == "mxfp8_block":
                w_mat = dequantize_mxfp8_block_torch(w_q, s_q, dtype=ctx.out_dtype)
            elif ctx.mode == "mxfp4":
                w_mat = dequantize_mxfp4_torch(w_q, s_q, dtype=ctx.out_dtype)
            else:
                w_mat = w_q.to(dtype=ctx.out_dtype)
            grad_x = torch.matmul(grad_out.to(dtype=ctx.out_dtype), w_mat)
            return grad_x, None, None, None, None, None

    class QuantizedFrozenLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_mode = quant_mode
            self.compute_dtype = dtype_eff
            self.register_buffer("qweight", weight_data, persistent=True)
            if scale_data is not None:
                self.register_buffer("qscale", scale_data, persistent=True)
            else:
                self.qscale = None
            if bias is not None:
                self.register_buffer("bias", bias.to(dtype=dtype_eff), persistent=True)
            else:
                self.bias = None
            if quant_mode == "mxfp4":
                self.out_features = int(weight_data.shape[0])
                self.in_features = int(weight_data.shape[1] * 2)
            else:
                self.out_features = int(weight_data.shape[0])
                self.in_features = int(weight_data.shape[1])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _QuantizedLinearFn.apply(
                x,
                self.qweight,
                self.qscale,
                self.bias,
                self.quant_mode,
                self.compute_dtype,
            )

    return QuantizedFrozenLinear()


def _set_submodule_by_path(root: Any, rel_path: str, new_module: Any) -> bool:
    """Replace nested attribute ``rel_path`` (e.g. ``self_attn.q_proj``) on ``root``."""
    parts = [p for p in rel_path.split(".") if p]
    if not parts:
        return False
    parent = root
    for p in parts[:-1]:
        if not hasattr(parent, p):
            return False
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)
    return True


def _get_submodule_by_path(root: Any, rel_path: str) -> Optional[Any]:
    cur = root
    for p in rel_path.split("."):
        if not p:
            continue
        if hasattr(cur, p):
            cur = getattr(cur, p)
        elif hasattr(cur, "__contains__") and hasattr(cur, "__getitem__") and p in cur:
            cur = cur[p]
        else:
            return None
    return cur


# ---------------------------------------------------------------------------
# Raw Binary Safetensors Reader (Handles F8_E4M3, F8_E8M0, I8, BF16, F32 Safely)
# ---------------------------------------------------------------------------
_SAFETENSORS_RAW_NP_DTYPE_NAMES: Dict[str, str] = {
    "F8_E4M3": "uint8",
    "F8_E5M2": "uint8",
    "F8_E8M0": "uint8",
    "I8": "uint8",
    "U8": "uint8",
    "BF16": "uint16",
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
}


def read_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    """Read ``(data_base_offset, header_dict)`` from a ``.safetensors`` file without loading tensor bytes."""
    with Path(path).open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hlen = struct.unpack("<Q", raw_len)[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
    return 8 + int(hlen), header


class RawSafetensorsIndex:
    """Fast, dtype-safe binary safetensors reader for official ``DeepSeek-V4.1-Flash-1017`` checkpoints.

    Mirrors ``jasontitus/mlx-stq-trainer/src/exl3_mlx/qmm_moe.py:_SafetensorIndex``:
      - Handles ``F8_E4M3``, ``F8_E8M0``, ``I8`` (packed MXFP4), ``BF16``, ``F16``, ``F32`` without
        failing on exotic ``safetensors``/``torch`` dtype mappings (notably ``F8_E8M0``).
      - Reads each shard sequentially in 64 MiB chunks into a bounded LRU ``bytearray`` (default 2 shards)
        and issues ``POSIX_FADV_DONTNEED`` so 139+ GB of shards never bloat container cgroup RAM.
      - Supports direct threaded ``os.pread`` row slicing (``pread_rows``) for 196B Engram shards
        (``model-00047`` / ``model-00048``) using <50 MB host RAM instead of loading 101 GB shards.
    """

    def __init__(self, base_dir: Path, *, max_cached_shards: int = 2) -> None:
        self.base_dir = Path(base_dir)
        self.weight_map: Dict[str, Path] = load_safetensors_weight_map(self.base_dir)
        self._headers_only: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
        self._shard_buffers: Dict[Path, Tuple[int, Dict[str, Any], memoryview]] = {}
        self._lru_order: List[Path] = []
        self._max_cached = max(1, int(max_cached_shards))

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self) -> List[str]:
        return list(self.weight_map.keys())

    def tensor_meta(self, key: str) -> Tuple[Path, int, Dict[str, Any]]:
        """Return ``(shard_path, data_base_offset, tensor_meta_dict)`` without loading shard bytes."""
        fpath = self.weight_map[key]
        cached = self._headers_only.get(fpath)
        if cached is None:
            cached = read_safetensors_header(fpath)
            self._headers_only[fpath] = cached
        base, hdr = cached
        if key not in hdr:
            raise KeyError(f"Tensor {key!r} not found in safetensors header of {fpath}")
        return fpath, base, hdr[key]

    def _load_shard(self, fpath: Path) -> Tuple[int, Dict[str, Any], memoryview]:
        entry = self._shard_buffers.get(fpath)
        if entry is not None:
            if fpath in self._lru_order:
                self._lru_order.remove(fpath)
                self._lru_order.append(fpath)
            return entry
        while len(self._lru_order) >= self._max_cached:
            evict = self._lru_order.pop(0)
            old = self._shard_buffers.pop(evict, None)
            if old is not None:
                old[2].release()

        fd = os.open(str(fpath), os.O_RDONLY)
        try:
            st_size = os.fstat(fd).st_size
            buf = bytearray(st_size)
            view = memoryview(buf)
            pos = 0
            chunk_bytes = 64 << 20
            while pos < st_size:
                chunk = os.pread(fd, min(chunk_bytes, st_size - pos), pos)
                if not chunk:
                    break
                n = len(chunk)
                view[pos : pos + n] = chunk
                pos += n
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        finally:
            os.close(fd)

        hlen = struct.unpack("<Q", view[:8])[0]
        hdr = json.loads(bytes(view[8 : 8 + hlen]).decode("utf-8"))
        base = 8 + int(hlen)
        self._headers_only[fpath] = (base, hdr)
        entry = (base, hdr, view)
        self._shard_buffers[fpath] = entry
        self._lru_order.append(fpath)
        return entry

    def close(self) -> None:
        while self._lru_order:
            evict = self._lru_order.pop(0)
            old = self._shard_buffers.pop(evict, None)
            if old is not None:
                old[2].release()

    def read_raw_numpy(self, key: str) -> Tuple[Any, str]:
        """Read ``(numpy_array_copy, safetensors_dtype_str)`` for ``key``."""
        if np is None:
            raise RuntimeError("numpy is required for RawSafetensorsIndex.read_raw_numpy")
        fpath = self.weight_map[key]
        base, hdr, view = self._load_shard(fpath)
        meta = hdr[key]
        dt_str = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        np_dt_name = _SAFETENSORS_RAW_NP_DTYPE_NAMES.get(dt_str)
        if np_dt_name is None:
            raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for key {key!r}")
        arr = np.frombuffer(view[base + off0 : base + off1], dtype=np.dtype(np_dt_name)).reshape(shape).copy()
        return arr, dt_str

    def read_raw_into_u8(self, key: str, dst: Any) -> str:
        """Copy raw uint8/int8/fp8 tensor bytes directly from cached shard memoryview into ``dst``."""
        if np is None:
            raise RuntimeError("numpy is required for RawSafetensorsIndex.read_raw_into_u8")
        fpath = self.weight_map[key]
        base, hdr, view = self._load_shard(fpath)
        meta = hdr[key]
        dt_str = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        src = np.frombuffer(view[base + off0 : base + off1], dtype=np.uint8).reshape(shape)
        np.copyto(dst, src)
        return dt_str

    def read_f32_numpy(self, key: str) -> Any:
        """Read tensor as float32 numpy array (exact BF16/F16/F32 conversion)."""
        arr, dt_str = self.read_raw_numpy(key)
        if dt_str == "BF16":
            return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return arr.astype(np.float32)

    def read_tensor_torch(self, key: str, *, device: str = "cpu", dtype: Any = None) -> Any:
        """Read a standard floating/integer tensor into PyTorch (handles BF16/F16/F32/U8/I8)."""
        import torch

        arr, dt_str = self.read_raw_numpy(key)
        if dt_str == "BF16":
            t = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        elif dt_str in ("F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8"):
            t = torch.from_numpy(arr.view(np.uint8))
        else:
            t = torch.from_numpy(arr)
        if dtype is not None and dt_str not in ("F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8"):
            t = t.to(dtype=dtype)
        return t.to(device=device, non_blocking=(device != "cpu"))

    def read_linear_dequant_torch(
        self,
        base_name: str,
        *,
        device: str = "cpu",
        dtype: Any = None,
        block_size: Tuple[int, int] = (32, 32),
    ) -> Any:
        """Read a linear weight ``<base_name>.weight`` (dequantizing ``.scale`` F8_E8M0 or ``.weight_scale_inv``)."""
        import torch

        out_dtype = dtype or torch.bfloat16
        w_key = f"{base_name}.weight"
        s_key = f"{base_name}.scale"
        s_inv_key = f"{base_name}.weight_scale_inv"
        w_raw, dt_str = self.read_raw_numpy(w_key)

        if self.has(s_key):
            s_raw, s_dt = self.read_raw_numpy(s_key)
            w_t = torch.from_numpy(w_raw.view(np.uint8)).to(device=device, non_blocking=(device != "cpu"))
            s_t = (
                torch.from_numpy(s_raw.view(np.uint8)).to(device=device, non_blocking=(device != "cpu"))
                if s_dt in ("F8_E8M0", "U8", "I8")
                else torch.from_numpy(s_raw.astype(np.float32)).to(device=device, non_blocking=(device != "cpu"))
            )
            if dt_str == "F8_E4M3":
                return dequantize_mxfp8_block_torch(w_t, s_t, block_size=block_size, dtype=out_dtype)
            if dt_str in ("I8", "U8"):
                return dequantize_mxfp4_torch(w_t, s_t, block_size=32, dtype=out_dtype)
            raise ValueError(f"Unsupported quantized linear dtype {dt_str!r} for {w_key}")

        if self.has(s_inv_key):
            s_inv = self.read_tensor_torch(s_inv_key, device=device, dtype=torch.float32)
            w_t = torch.from_numpy(w_raw.view(np.uint8)).to(device=device, non_blocking=(device != "cpu"))
            fp8_dt = getattr(torch, "float8_e4m3fn", None)
            if dt_str == "F8_E4M3" and fp8_dt is not None:
                w_t = w_t.view(fp8_dt)
            return dequantize_fp8_blockwise_torch(w_t, s_inv, dtype=out_dtype)

        if dt_str == "BF16":
            t = torch.from_numpy(w_raw.view(np.int16)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(w_raw)
        return t.to(device=device, dtype=out_dtype, non_blocking=(device != "cpu"))

    def pread_rows_u8(
        self,
        key: str,
        row_indices: Sequence[int],
        *,
        workers: int = 8,
    ) -> Tuple[Any, int]:
        """Read specific row slices of a 2D uint8/F8_E4M3/F8_E8M0 tensor via ``os.pread`` (zero full-shard RAM)."""
        if np is None:
            raise RuntimeError("numpy is required for RawSafetensorsIndex.pread_rows_u8")
        fpath, base, meta = self.tensor_meta(key)
        shape = [int(d) for d in meta["shape"]]
        if len(shape) != 2:
            raise ValueError(f"pread_rows_u8 requires 2D tensor, got shape {shape} for {key}")
        n_rows, width = shape[0], shape[1]
        data_start = base + int(meta["data_offsets"][0])
        indices = [int(r) for r in row_indices]
        out = np.empty((len(indices), width), dtype=np.uint8)
        if not indices:
            return out, width

        fd = os.open(str(fpath), os.O_RDONLY)
        try:
            def _read_slice(positions: Sequence[int]) -> None:
                for pos in positions:
                    rid = indices[pos]
                    if rid < 0 or rid >= n_rows:
                        raise IndexError(f"Row {rid} out of range [0, {n_rows}) for {key}")
                    raw = os.pread(fd, width, data_start + rid * width)
                    if len(raw) != width:
                        raise ValueError(f"Truncated pread ({len(raw)}/{width} bytes) for {key} row {rid}")
                    out[pos] = np.frombuffer(raw, dtype=np.uint8)

            eff_workers = min(max(1, int(workers)), len(indices))
            if eff_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    list(pool.map(_read_slice, [range(w, len(indices), eff_workers) for w in range(eff_workers)]))
            else:
                _read_slice(range(len(indices)))
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        finally:
            os.close(fd)
        return out, width


def _wrap_engram_cpu_offload_module(mod: Any) -> None:
    """Wrap an Engram CPU-resident submodule so CUDA callers gather on CPU and receive CUDA BF16."""
    import torch

    if getattr(mod, "_ds41_cpu_offload_wrapped", False):
        return
    orig_forward = mod.forward

    def _cpu_offload_forward(*args: Any, **kwargs: Any) -> Any:
        target_dev = None
        cpu_args = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if target_dev is None and a.device.type != "cpu":
                    target_dev = a.device
                cpu_args.append(a.to(device="cpu"))
            else:
                cpu_args.append(a)
        cpu_kwargs = {}
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                if target_dev is None and v.device.type != "cpu":
                    target_dev = v.device
                cpu_kwargs[k] = v.to(device="cpu")
            else:
                cpu_kwargs[k] = v
        out = orig_forward(*cpu_args, **cpu_kwargs)
        if target_dev is not None:
            if isinstance(out, torch.Tensor):
                return out.to(device=target_dev, non_blocking=True)
            if isinstance(out, tuple):
                return tuple(
                    t.to(device=target_dev, non_blocking=True) if isinstance(t, torch.Tensor) else t
                    for t in out
                )
        return out

    mod.forward = _cpu_offload_forward
    mod._ds41_cpu_offload_wrapped = True


def load_safetensors_weight_map(base_dir: Path) -> Dict[str, Path]:
    """Resolve parameter-name -> safetensors file path from a staged HF checkpoint directory."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        raw_map = index_data.get("weight_map", {})
        return {k: base_dir / v for k, v in raw_map.items()}
    single_file = base_dir / "model.safetensors"
    if single_file.exists():
        _, hdr = read_safetensors_header(single_file)
        return {k: single_file for k in hdr.keys() if k != "__metadata__"}
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors weight files found under {base_dir}")
    wmap: Dict[str, Path] = {}
    for spath in shards:
        _, hdr = read_safetensors_header(spath)
        for k in hdr.keys():
            if k != "__metadata__":
                wmap[k] = spath
    return wmap


def materialize_module_from_safetensors(
    module: Any,
    prefix: str,
    weight_map: Mapping[str, Path],
    *,
    device: str,
    dtype: Any,
    keep_quantized_frozen: bool = True,
    engram_cpu_offload: bool = True,
) -> Dict[str, int]:
    """Stream safetensors weights for ``prefix`` into ``module`` with FP8/MXFP4 & Engram handling.

    - FP8 weights (``float8_e4m3fn``/``float8_e5m2`` + sibling ``weight_scale_inv``):
      either wrapped in ``QuantizedFrozenLinear`` (``keep_quantized_frozen=True``) or
      dequantized blockwise directly to ``dtype`` on ``device``.
    - MXFP4 weights (``weight_packed``/``blocks`` + sibling ``scales``/``weight_scale``):
      either wrapped in ``QuantizedFrozenLinear`` or dequantized via OCP E2M1 + UE8M0.
    - Engram lookup tables (``*engram*embed*`` / ``*engram*table*``):
      kept on ``cpu`` when ``engram_cpu_offload=True`` and wrapped for transparent CUDA gather.
    """
    import torch
    from safetensors import safe_open

    fp8_dtypes = tuple(
        d for d in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if d is not None
    )

    by_file: Dict[Path, List[Tuple[str, str]]] = {}
    for full_key, fpath in weight_map.items():
        if full_key.startswith(prefix):
            rel_key = full_key[len(prefix) :]
            by_file.setdefault(fpath, []).append((full_key, rel_key))

    raw_tensors: Dict[str, Any] = {}
    for fpath, pairs in by_file.items():
        with safe_open(str(fpath), framework="pt", device="cpu") as sf:
            for full_key, rel_key in pairs:
                raw_tensors[rel_key] = sf.get_tensor(full_key)

    stats = {
        "tensors_loaded": 0,
        "fp8_modules": 0,
        "mxfp4_modules": 0,
        "engram_cpu_tensors": 0,
    }
    consumed_keys = set()
    state_dict: Dict[str, Any] = {}
    engram_submodules_to_wrap = set()

    # Pass 1: Detect & process quantized linear modules (FP8 and MXFP4)
    for rel_key in sorted(raw_tensors.keys()):
        if rel_key in consumed_keys:
            continue
        full_key = prefix + rel_key
        tensor = raw_tensors[rel_key]

        # Engram lookup tables stay strictly on host CPU RAM
        if engram_cpu_offload and is_engram_weight_key(full_key):
            if tensor.dtype in fp8_dtypes:
                scale_key = rel_key + "_scale_inv" if (rel_key + "_scale_inv") in raw_tensors else None
                if scale_key is None and rel_key.endswith(".weight"):
                    cand = rel_key[: -len(".weight")] + ".weight_scale_inv"
                    if cand in raw_tensors:
                        scale_key = cand
                s_t = raw_tensors[scale_key] if scale_key else None
                if scale_key:
                    consumed_keys.add(scale_key)
                tensor = dequantize_fp8_blockwise_torch(tensor, s_t, dtype=dtype)
            elif tensor.dtype == torch.uint8:
                # MXFP4 Engram table
                base_stem = rel_key.rsplit(".", 1)[0]
                s_key = next(
                    (
                        c
                        for c in (
                            f"{base_stem}.scales",
                            f"{base_stem}.weight_scale",
                            rel_key.replace("weight_packed", "scales"),
                            rel_key.replace("blocks", "scales"),
                        )
                        if c in raw_tensors and c != rel_key
                    ),
                    None,
                )
                if s_key is not None:
                    consumed_keys.add(s_key)
                    tensor = dequantize_mxfp4_torch(tensor, raw_tensors[s_key], dtype=dtype)
            elif tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype)
            state_dict[rel_key] = tensor.to(device="cpu")
            consumed_keys.add(rel_key)
            stats["engram_cpu_tensors"] += 1
            stats["tensors_loaded"] += 1
            mod_path = rel_key.rsplit(".", 1)[0] if "." in rel_key else ""
            if mod_path:
                engram_submodules_to_wrap.add(mod_path)
            continue

        # Blockwise FP8 linear weight
        if rel_key.endswith(".weight") and tensor.dtype in fp8_dtypes:
            mod_path = rel_key[: -len(".weight")]
            scale_key = f"{mod_path}.weight_scale_inv"
            scale_t = raw_tensors.get(scale_key)
            bias_key = f"{mod_path}.bias"
            bias_t = raw_tensors.get(bias_key)
            consumed_keys.add(rel_key)
            if scale_key in raw_tensors:
                consumed_keys.add(scale_key)
            target_sub = _get_submodule_by_path(module, mod_path)
            if keep_quantized_frozen and target_sub is not None and tensor.ndim == 2:
                if bias_key in raw_tensors:
                    consumed_keys.add(bias_key)
                q_mod = build_quantized_frozen_linear(
                    quant_mode="fp8",
                    weight_data=tensor.to(device=device, non_blocking=True),
                    scale_data=scale_t.to(device=device, non_blocking=True) if scale_t is not None else None,
                    bias=bias_t.to(device=device, non_blocking=True) if bias_t is not None else None,
                    compute_dtype=dtype,
                )
                _set_submodule_by_path(module, mod_path, q_mod)
            else:
                w_deq = dequantize_fp8_blockwise_torch(
                    tensor.to(device=device, non_blocking=True),
                    scale_t.to(device=device, non_blocking=True) if scale_t is not None else None,
                    dtype=dtype,
                )
                state_dict[rel_key] = w_deq
            stats["fp8_modules"] += 1
            stats["tensors_loaded"] += 1
            continue

        # MXFP4 packed weight
        if tensor.dtype == torch.uint8 and (
            rel_key.endswith(".weight_packed") or rel_key.endswith(".blocks") or rel_key.endswith(".qweight")
        ):
            mod_path = rel_key.rsplit(".", 1)[0]
            scale_key = next(
                (
                    c
                    for c in (f"{mod_path}.scales", f"{mod_path}.weight_scale", f"{mod_path}.weight_scales")
                    if c in raw_tensors
                ),
                None,
            )
            if scale_key is not None:
                scale_t = raw_tensors[scale_key]
                bias_key = f"{mod_path}.bias"
                bias_t = raw_tensors.get(bias_key)
                consumed_keys.add(rel_key)
                consumed_keys.add(scale_key)
                target_sub = _get_submodule_by_path(module, mod_path)
                if keep_quantized_frozen and target_sub is not None and tensor.ndim == 2:
                    if bias_key in raw_tensors:
                        consumed_keys.add(bias_key)
                    q_mod = build_quantized_frozen_linear(
                        quant_mode="mxfp4",
                        weight_data=tensor.to(device=device, non_blocking=True),
                        scale_data=scale_t.to(device=device, non_blocking=True),
                        bias=bias_t.to(device=device, non_blocking=True) if bias_t is not None else None,
                        compute_dtype=dtype,
                    )
                    _set_submodule_by_path(module, mod_path, q_mod)
                else:
                    w_deq = dequantize_mxfp4_torch(
                        tensor.to(device=device, non_blocking=True),
                        scale_t.to(device=device, non_blocking=True),
                        dtype=dtype,
                    )
                    state_dict[f"{mod_path}.weight"] = w_deq
                stats["mxfp4_modules"] += 1
                stats["tensors_loaded"] += 1
                continue

    # Pass 2: Load remaining standard floating-point / integer tensors
    for rel_key, tensor in raw_tensors.items():
        if rel_key in consumed_keys:
            continue
        if rel_key.endswith(".weight_scale_inv") or rel_key.endswith(".scales"):
            continue
        if tensor.is_floating_point() and tensor.dtype not in fp8_dtypes:
            tensor = tensor.to(dtype=dtype)
        state_dict[rel_key] = tensor.to(device=device, non_blocking=True)
        stats["tensors_loaded"] += 1

    if state_dict:
        module.load_state_dict(state_dict, strict=False, assign=True)

    # Move only non-Engram buffers/params that might still be on meta/cpu
    for name, sub in module.named_modules():
        if name in engram_submodules_to_wrap:
            _wrap_engram_cpu_offload_module(sub)
            continue
        if any(name == ep or name.startswith(ep + ".") for ep in engram_submodules_to_wrap):
            continue
        for p_name, p in list(sub._parameters.items()):
            if p is not None and p.device.type == "cpu" and device != "cpu":
                sub._parameters[p_name] = torch.nn.Parameter(
                    p.data.to(device=device, non_blocking=True), requires_grad=False
                )
        for b_name, b in list(sub._buffers.items()):
            if b is not None and b.device.type == "cpu" and device != "cpu":
                sub._buffers[b_name] = b.to(device=device, non_blocking=True)

    module.eval()
    return stats


def discover_layer_lora_targets(
    layer_module: Any,
    preferred_targets: Sequence[str] = DEFAULT_CORE_TARGET_MODULES,
) -> List[Tuple[str, Any, int, int]]:
    """Discover existing linear-like submodules inside ``layer_module`` for LoRA attachment.

    Tries ``preferred_targets`` first (canonical R5-A / Flare names), then falls back to
    DeepSeek MLA projection names (``q_a_proj``, ``q_b_proj``, ``kv_a_proj_with_mqa``, ``kv_b_proj``)
    if the loaded checkpoint uses MLA compressed projections.
    Returns list of ``(mod_path, submodule, in_features, out_features)``.
    """
    candidates = list(preferred_targets)
    found: List[Tuple[str, Any, int, int]] = []
    seen = set()

    def _probe(paths: Sequence[str]) -> None:
        for path in paths:
            if path in seen:
                continue
            sub = _get_submodule_by_path(layer_module, path)
            if sub is None:
                continue
            in_f = getattr(sub, "in_features", None)
            out_f = getattr(sub, "out_features", None)
            if in_f is None or out_f is None:
                w = getattr(sub, "weight", None)
                if w is not None and getattr(w, "ndim", 0) == 2:
                    out_f, in_f = int(w.shape[0]), int(w.shape[1])
            if in_f and out_f:
                found.append((path, sub, int(in_f), int(out_f)))
                seen.add(path)

    _probe(candidates)
    if len(found) < 4:
        _probe(DSV41_NATIVE_TARGET_MODULES)
    if len(found) < 4:
        _probe(MLA_FALLBACK_TARGET_MODULES)
    return found


def apply_workspace_entry_gate_torch(
    anchor: Any,
    h_prev: Any,
    entry_tensors: Mapping[str, Any],
    *,
    pass_idx: int = 1,
    eps: float = 1e-6,
    delta_rms_match: bool = False,
) -> Any:
    """Apply WorkspaceEntry / EntryGate supporting BOTH upstream ``R5-A`` and Flare canonical formats.

    Supported checkpoint layouts:
      1. Upstream ``sliderforthewin/Looped-DeepSeek-V4.1-Flash`` (``sushi-dsv41-loop-v1`` / ``vllm_loop``):
         ``entry.p{slot}.{gs,gm,a,b}`` or ``loop.entry.p{slot}.{gs,gm,a,b}``:
         ``af + tanh(gs) * (s_hat - af) + gm * (cat([ns, na]) @ a @ b)`` per 4-stream HC highway.
      2. Canonical Flare RMSNorm EntryGate:
         ``entry_gate.gamma_gate``, ``entry_gate.norm_weight``, optional ``entry_gate.pass_step_embeddings``.
      3. Bottleneck ``down``/``up``/``alpha`` fallback.
    Works seamlessly on both 4-stream ``[B, S, 4, D]`` and collapsed ``[B, S, D]`` tensors.
    """
    import torch

    if not entry_tensors:
        return h_prev

    # 1. Upstream sushi-dsv41-loop-v1 / vllm_loop WorkspaceEntry (`entry.p{q}.{gs,gm,a,b}`)
    slot_indices: List[int] = []
    prefix_match = ""
    for pfx in ("entry.p", "loop.entry.p"):
        found_slots = sorted(
            {
                int(k[len(pfx) :].split(".", 1)[0])
                for k in entry_tensors.keys()
                if k.startswith(pfx) and k.endswith(".gs")
            }
        )
        if found_slots:
            slot_indices = found_slots
            prefix_match = pfx
            break

    if slot_indices:
        slot = min(max(1, int(pass_idx)), max(slot_indices))
        if slot not in slot_indices:
            slot = slot_indices[-1]
        base_k = f"{prefix_match}{slot}"
        gs = entry_tensors[f"{base_k}.gs"].to(device=h_prev.device, dtype=torch.float32)
        gm = entry_tensors[f"{base_k}.gm"].to(device=h_prev.device, dtype=torch.float32)
        a_mat = entry_tensors[f"{base_k}.a"].to(device=h_prev.device, dtype=torch.float32)
        b_mat = entry_tensors[f"{base_k}.b"].to(device=h_prev.device, dtype=torch.float32)

        af = anchor.to(device=h_prev.device, dtype=torch.float32)
        sf = h_prev.to(dtype=torch.float32)
        rms_af = torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + eps)
        rms_sf = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
        ns = sf / rms_sf
        na = af / rms_af
        rms_ns = torch.sqrt(torch.mean(ns * ns, dim=-1, keepdim=True) + eps)
        s_hat = ns * (rms_af / rms_ns)
        pair = torch.cat((ns, na), dim=-1)
        delta = torch.matmul(torch.matmul(pair, a_mat), b_mat)

        if h_prev.ndim == 4 and gs.ndim == 2:
            gs_v = gs.unsqueeze(0).unsqueeze(0)
            gm_v = gm.unsqueeze(0).unsqueeze(0)
        elif h_prev.ndim == 3 and gs.ndim == 2:
            gs_v = gs.mean(dim=0, keepdim=True).unsqueeze(0)
            gm_v = gm.mean(dim=0, keepdim=True).unsqueeze(0)
        else:
            gs_v = gs
            gm_v = gm

        if delta_rms_match:
            rms_d = torch.sqrt(torch.mean(delta * delta, dim=-1, keepdim=True) + eps)
            gm_term = torch.tanh(gm_v) * (delta * (rms_af / rms_d))
        else:
            gm_term = gm_v * delta
        out = af + torch.tanh(gs_v) * (s_hat - af) + gm_term
        return out.to(dtype=h_prev.dtype)

    if "entry_gate.gamma_gate" in entry_tensors:
        gamma = entry_tensors["entry_gate.gamma_gate"].to(device=h_prev.device, dtype=h_prev.dtype)
        norm_w = entry_tensors.get("entry_gate.norm_weight")
        if norm_w is not None:
            norm_w = norm_w.to(device=h_prev.device, dtype=h_prev.dtype)

        h_f32 = h_prev.float()
        rms = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (h_f32 * rms).to(dtype=h_prev.dtype)

        if h_prev.ndim == 4 and gamma.ndim == 2:
            # [B, S, 4, D] with gamma [4, D]
            g_view = gamma.unsqueeze(0).unsqueeze(0)
            nw_view = norm_w.unsqueeze(0).unsqueeze(0) if norm_w is not None else None
        elif h_prev.ndim == 3 and gamma.ndim == 2:
            # Collapsed [B, S, D] with gamma [4, D] -> mean across streams
            g_view = gamma.mean(dim=0, keepdim=True).unsqueeze(0)
            nw_view = norm_w.mean(dim=0, keepdim=True).unsqueeze(0) if norm_w is not None else None
        else:
            g_view = gamma
            nw_view = norm_w

        if nw_view is not None:
            normed = normed * nw_view
        out = anchor.to(device=h_prev.device, dtype=h_prev.dtype) + normed * g_view

        step_emb = entry_tensors.get("entry_gate.pass_step_embeddings")
        if step_emb is not None and pass_idx >= 1:
            slot = min(pass_idx - 1, int(step_emb.shape[0]) - 1)
            sv = step_emb[slot].to(device=h_prev.device, dtype=h_prev.dtype)
            if h_prev.ndim == 4 and sv.ndim == 2:
                out = out + sv.unsqueeze(0).unsqueeze(0)
            elif h_prev.ndim == 3 and sv.ndim == 2:
                out = out + sv.mean(dim=0, keepdim=True).unsqueeze(0)
        return out

    # Fallback: bottleneck down/up entry gate
    down_w = next((v for k, v in entry_tensors.items() if "down" in k or "w1" in k or "proj_in" in k), None)
    up_w = next((v for k, v in entry_tensors.items() if "up" in k or "w2" in k or "proj_out" in k), None)
    alpha = next((v for k, v in entry_tensors.items() if "alpha" in k or "gate" in k), None)
    if down_w is None or up_w is None:
        return h_prev
    diff = (anchor.to(device=h_prev.device, dtype=h_prev.dtype) - h_prev).reshape(h_prev.shape[0], h_prev.shape[1], -1)
    dw = down_w.to(device=diff.device, dtype=diff.dtype)
    uw = up_w.to(device=diff.device, dtype=diff.dtype)
    if dw.shape[1] == diff.shape[-1]:
        mid = torch.nn.functional.silu(torch.nn.functional.linear(diff, dw))
        gated = torch.nn.functional.linear(mid, uw)
    else:
        mid = torch.nn.functional.silu(diff @ dw)
        gated = mid @ uw
    scale = torch.tanh(alpha.to(device=diff.device, dtype=diff.dtype)).reshape(-1)[0] if alpha is not None else 1.0
    return h_prev + scale * gated.view_as(h_prev)


# ---------------------------------------------------------------------------
# Safetensors Atomic Writer (Uses safetensors.torch if installed, else pure-Python)
# ---------------------------------------------------------------------------
_NP_TO_ST_DTYPE: Dict[str, str] = {
    "float32": "F32",
    "float16": "F16",
    "float64": "F64",
    "int64": "I64",
    "int32": "I32",
    "uint8": "U8",
}


def write_safetensors_atomic(
    path: Path,
    tensors: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    """Atomically write a safetensors file from either ``torch.Tensor`` or ``np.ndarray`` mappings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"

    # Prefer safetensors.torch when tensors are torch.Tensors and library is present
    first_val = next(iter(tensors.values()), None)
    is_torch_tensor = first_val is not None and type(first_val).__module__.startswith("torch")
    if is_torch_tensor:
        from safetensors.torch import save_file as st_save_torch

        clean_t = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()} or None
        st_save_torch(clean_t, str(tmp_path), metadata=clean_meta)
        tmp_path.replace(path)
        return path

    # Pure-Python + NumPy safetensors writer (wire-identical to HuggingFace safetensors)
    if np is None:
        raise RuntimeError("Either torch+safetensors or numpy is required to write safetensors files")
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: List[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key])
        st_dtype = _NP_TO_ST_DTYPE.get(str(arr.dtype))
        if st_dtype is None:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            st_dtype = "F32"
        raw = arr.tobytes()
        end = offset + len(raw)
        header[key] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    tmp_path.replace(path)
    return path


# ---------------------------------------------------------------------------
# Canonical vllm_loop + flare/packager Adapter Directory Exporter
# ---------------------------------------------------------------------------
def build_canonical_loop_json(
    *,
    adapter_id: str,
    hidden_size: int = DS41_ARCH.hidden_size,
    n_streams: int = DS41_ARCH.hc_streams,
    core_start_layer: int = DS41_ARCH.loop_core_start,
    core_end_layer: int = DS41_ARCH.loop_core_end,
    coda_start_layer: int = DS41_ARCH.coda_start,
    coda_end_layer: int = DS41_ARCH.coda_end,
    core_lora_rank: int = 16,
    core_lora_alpha: float = 16.0,
    coda_lora_rank: int = 16,
    coda_lora_alpha: float = 16.0,
    core_target_modules: Sequence[str] = DEFAULT_CORE_TARGET_MODULES,
    coda_target_modules: Sequence[str] = DEFAULT_CORE_TARGET_MODULES,
    default_loop_depth: int = 2,
    max_loop_depth: int = 3,
    loopcd_omega: float = 0.0,
    coda_mode: str = "dual",
    pass_conditioned_router: bool = False,
    pass_step_embeddings: bool = False,
    router_lora_rank: int = 0,
    router_lora_alpha: float = 0.0,
    dspark_mtp_distilled: bool = False,
    dspark_mtp_weights_file: Optional[str] = None,
    base_model_repo: str = BASE_MODEL_REPO,
) -> Dict[str, Any]:
    """Build ``loop.json`` compatible with BOTH ``flare/packager/package_loop.py`` AND ``vllm_loop``.

    Includes every canonical ``flare/reference/config.py`` field plus upstream
    ``sliderforthewin/Looped-DeepSeek-V4.1-Flash`` alias keys (``loop_start``,
    ``loop_end``, ``coda_start``, ``coda_end``, ``loop_depth``, ``omega``,
    ``workspace_entry``, ``core_layers``, ``coda_layers``).
    """
    payload: Dict[str, Any] = {
        # Canonical Flare LoopAdapterConfig fields
        "adapter_id": adapter_id,
        "architecture": "dsv41_recurrent_depth",
        "base_model_repo": base_model_repo,
        "base_flare_repo": FLARE_REPO,
        "base_flare_revision": FLARE_REVISION,
        "core_start_layer": int(core_start_layer),
        "core_end_layer": int(core_end_layer),
        "coda_start_layer": int(coda_start_layer),
        "coda_end_layer": int(coda_end_layer),
        "n_streams": int(n_streams),
        "hidden_size": int(hidden_size),
        "swa_window": int(DS41_ARCH.swa_window_size),
        "default_loop_depth": int(default_loop_depth),
        "max_loop_depth": int(max_loop_depth),
        "core_lora_rank": int(core_lora_rank),
        "core_lora_alpha": float(core_lora_alpha),
        "coda_lora_rank": int(coda_lora_rank),
        "coda_lora_alpha": float(coda_lora_alpha),
        "core_target_modules": list(core_target_modules),
        "coda_target_modules": list(coda_target_modules),
        "entry_file": "entry.safetensors",
        "core_dir": "core",
        "coda_dir": "coda",
        "loopcd_omega": float(loopcd_omega),
        "coda_mode": str(coda_mode),
        "entry_gate_mode": "gated_rmsnorm",
        "pass_conditioned_router": bool(pass_conditioned_router),
        "pass_step_embeddings": bool(pass_step_embeddings),
        "dspark_mtp_distilled": bool(dspark_mtp_distilled),
        "dspark_mtp_weights_file": dspark_mtp_weights_file,
        # Upstream sliderforthewin / vllm_loop alias fields
        "loop_start": int(core_start_layer),
        "loop_end": int(core_end_layer),
        "coda_start": int(coda_start_layer),
        "coda_end": int(coda_end_layer),
        "core_layers": [int(core_start_layer), int(core_end_layer)],
        "coda_layers": [int(coda_start_layer), int(coda_end_layer)],
        "loop_depth": int(default_loop_depth),
        "max_depth": int(max_loop_depth),
        "omega": float(loopcd_omega),
        "workspace_entry": "entry.safetensors",
        "lora_rank": int(core_lora_rank),
        "lora_alpha": float(core_lora_alpha),
    }
    if pass_conditioned_router:
        payload["router_dir"] = "router"
        payload["pass_conditioned_moe_router"] = {
            "enabled": True,
            "layers": [int(core_start_layer), int(core_end_layer)],
            "num_routed_experts": int(DS41_ARCH.num_routed_experts),
            "router_lora_rank": int(router_lora_rank),
            "router_lora_alpha": float(router_lora_alpha),
        }
    return payload


def build_peft_adapter_config(
    *,
    r: int,
    lora_alpha: float,
    target_modules: Sequence[str],
    layers_to_transform: Sequence[int],
    base_model_repo: str = BASE_MODEL_REPO,
) -> Dict[str, Any]:
    """Build standard PEFT ``adapter_config.json`` consumed by ``vllm_loop`` / ``peft``."""
    # Emit leaf projection names (e.g. q_proj, o_proj, gate_proj) for PEFT compatibility
    leaf_targets = sorted({m.split(".")[-1] for m in target_modules})
    return {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_repo,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": int(r),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "target_modules": leaf_targets,
        "full_target_modules": list(target_modules),
        "layers_to_transform": [int(i) for i in layers_to_transform],
        "layers_pattern": "layers",
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
    }


def export_loop_adapter_checkpoint(
    output_dir: Path,
    *,
    adapter_id: str,
    entry_tensors: Mapping[str, Any],
    core_lora_tensors: Mapping[str, Any],
    coda_lora_tensors: Mapping[str, Any],
    core_lora_rank: int,
    core_lora_alpha: float,
    coda_lora_rank: Optional[int] = None,
    coda_lora_alpha: Optional[float] = None,
    hidden_size: int = DS41_ARCH.hidden_size,
    n_streams: int = DS41_ARCH.hc_streams,
    core_start_layer: int = DS41_ARCH.loop_core_start,
    core_end_layer: int = DS41_ARCH.loop_core_end,
    coda_start_layer: int = DS41_ARCH.coda_start,
    coda_end_layer: int = DS41_ARCH.coda_end,
    core_target_modules: Sequence[str] = DEFAULT_CORE_TARGET_MODULES,
    coda_target_modules: Sequence[str] = DEFAULT_CORE_TARGET_MODULES,
    default_loop_depth: int = 2,
    max_loop_depth: int = 3,
    loopcd_omega: float = 0.0,
    router_tensors: Optional[Mapping[str, Any]] = None,
    router_lora_rank: int = 0,
    router_lora_alpha: float = 0.0,
    pass_step_embeddings: bool = False,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export a trained adapter to the exact ``vllm_loop`` + ``flare/packager`` layout.

    Writes atomically:
      - ``<output_dir>/loop.json``
      - ``<output_dir>/entry.safetensors`` (requires ``entry_gate.gamma_gate``)
      - ``<output_dir>/core/adapter_config.json`` + ``core/adapter_model.safetensors``
      - ``<output_dir>/coda/adapter_config.json`` + ``coda/adapter_model.safetensors``
      - Optional ``<output_dir>/router/router_config.json`` + ``router/router_adapter.safetensors``
        (and mirrors ``model.layers.<l>.mlp.gate.pass_<p>_bias`` into ``core/adapter_model.safetensors``
        so ``flare/packager/package_loop.py`` ingests Tier 2 router biases seamlessly).
    """
    output_dir = Path(output_dir)
    core_dir = output_dir / "core"
    coda_dir = output_dir / "coda"
    core_dir.mkdir(parents=True, exist_ok=True)
    coda_dir.mkdir(parents=True, exist_ok=True)

    if "entry_gate.gamma_gate" not in entry_tensors:
        raise ValueError("entry_tensors must contain 'entry_gate.gamma_gate' for Flare/vllm_loop parity.")

    coda_r = coda_lora_rank if coda_lora_rank is not None else core_lora_rank
    coda_a = coda_lora_alpha if coda_lora_alpha is not None else core_lora_alpha
    has_router = bool(router_tensors)
    has_steps = pass_step_embeddings or ("entry_gate.pass_step_embeddings" in entry_tensors)

    loop_json = build_canonical_loop_json(
        adapter_id=adapter_id,
        hidden_size=hidden_size,
        n_streams=n_streams,
        core_start_layer=core_start_layer,
        core_end_layer=core_end_layer,
        coda_start_layer=coda_start_layer,
        coda_end_layer=coda_end_layer,
        core_lora_rank=core_lora_rank,
        core_lora_alpha=core_lora_alpha,
        coda_lora_rank=coda_r,
        coda_lora_alpha=coda_a,
        core_target_modules=core_target_modules,
        coda_target_modules=coda_target_modules,
        default_loop_depth=default_loop_depth,
        max_loop_depth=max_loop_depth,
        loopcd_omega=loopcd_omega,
        pass_conditioned_router=has_router,
        pass_step_embeddings=has_steps,
        router_lora_rank=router_lora_rank,
        router_lora_alpha=router_lora_alpha,
    )
    if extra_metadata:
        loop_json["training_metadata"] = dict(extra_metadata)
    assert_no_secrets(loop_json, context="exported_loop_json")

    loop_json_path = output_dir / "loop.json"
    tmp_loop = output_dir / ".loop.json.tmp"
    tmp_loop.write_text(json.dumps(loop_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_loop.replace(loop_json_path)

    # 1. entry.safetensors
    entry_path = write_safetensors_atomic(
        output_dir / "entry.safetensors",
        entry_tensors,
        metadata={"component": "entry_gate", "adapter_id": adapter_id},
    )

    # 2. core/adapter_config.json + core/adapter_model.safetensors
    core_cfg = build_peft_adapter_config(
        r=core_lora_rank,
        lora_alpha=core_lora_alpha,
        target_modules=core_target_modules,
        layers_to_transform=list(range(core_start_layer, core_end_layer + 1)),
    )
    tmp_core_cfg = core_dir / ".adapter_config.json.tmp"
    tmp_core_cfg.write_text(json.dumps(core_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_core_cfg.replace(core_dir / "adapter_config.json")

    merged_core_tensors: Dict[str, Any] = dict(core_lora_tensors)
    if router_tensors:
        # Mirror pass-conditioned router biases into core/ for flare/packager/package_loop.py
        for k, v in router_tensors.items():
            if k.endswith("_bias") and k.startswith("model.layers."):
                merged_core_tensors[k] = v

    core_path = write_safetensors_atomic(
        core_dir / "adapter_model.safetensors",
        merged_core_tensors,
        metadata={
            "component": "core",
            "adapter_id": adapter_id,
            "rank": str(core_lora_rank),
            "alpha": str(core_lora_alpha),
        },
    )

    # 3. coda/adapter_config.json + coda/adapter_model.safetensors
    coda_cfg = build_peft_adapter_config(
        r=coda_r,
        lora_alpha=coda_a,
        target_modules=coda_target_modules,
        layers_to_transform=list(range(coda_start_layer, coda_end_layer + 1)),
    )
    tmp_coda_cfg = coda_dir / ".adapter_config.json.tmp"
    tmp_coda_cfg.write_text(json.dumps(coda_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_coda_cfg.replace(coda_dir / "adapter_config.json")

    coda_path = write_safetensors_atomic(
        coda_dir / "adapter_model.safetensors",
        coda_lora_tensors,
        metadata={
            "component": "coda",
            "adapter_id": adapter_id,
            "rank": str(coda_r),
            "alpha": str(coda_a),
        },
    )

    exported_files: Dict[str, str] = {
        "loop.json": _sha256_file(loop_json_path),
        "entry.safetensors": _sha256_file(entry_path),
        "core/adapter_config.json": _sha256_file(core_dir / "adapter_config.json"),
        "core/adapter_model.safetensors": _sha256_file(core_path),
        "coda/adapter_config.json": _sha256_file(coda_dir / "adapter_config.json"),
        "coda/adapter_model.safetensors": _sha256_file(coda_path),
    }

    # 4. Optional Tier 2 router/ directory
    if router_tensors:
        router_dir = output_dir / "router"
        router_dir.mkdir(parents=True, exist_ok=True)
        r_cfg = {
            "adapter_id": adapter_id,
            "layers": [int(core_start_layer), int(core_end_layer)],
            "max_depth": int(max_loop_depth),
            "router_lora_rank": int(router_lora_rank),
            "router_lora_alpha": float(router_lora_alpha),
            "num_routed_experts": int(DS41_ARCH.num_routed_experts),
        }
        tmp_rcfg = router_dir / ".router_config.json.tmp"
        tmp_rcfg.write_text(json.dumps(r_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_rcfg.replace(router_dir / "router_config.json")
        r_path = write_safetensors_atomic(
            router_dir / "router_adapter.safetensors",
            router_tensors,
            metadata={"component": "router", "adapter_id": adapter_id},
        )
        exported_files["router/router_config.json"] = _sha256_file(router_dir / "router_config.json")
        exported_files["router/router_adapter.safetensors"] = _sha256_file(r_path)

    return {
        "adapter_dir": str(output_dir),
        "adapter_id": adapter_id,
        "core_lora_rank": core_lora_rank,
        "coda_lora_rank": coda_r,
        "pass_conditioned_router": has_router,
        "pass_step_embeddings": has_steps,
        "files_sha256": exported_files,
    }


def validate_exported_adapter_dir(adapter_dir: Path) -> Tuple[bool, List[str]]:
    """Validate that ``adapter_dir`` contains every required ``vllm_loop`` + ``flare/packager`` file."""
    adapter_dir = Path(adapter_dir)
    required = (
        "loop.json",
        "entry.safetensors",
        "core/adapter_config.json",
        "core/adapter_model.safetensors",
        "coda/adapter_config.json",
        "coda/adapter_model.safetensors",
    )
    errors: List[str] = []
    for rel in required:
        if not (adapter_dir / rel).is_file():
            errors.append(f"missing required file: {rel}")
    loop_path = adapter_dir / "loop.json"
    if loop_path.is_file():
        try:
            data = json.loads(loop_path.read_text(encoding="utf-8"))
            for k in ("adapter_id", "core_start_layer", "core_end_layer", "coda_start_layer", "coda_end_layer"):
                if k not in data:
                    errors.append(f"loop.json missing key: {k}")
        except Exception as exc:
            errors.append(f"loop.json invalid JSON: {exc}")
    return len(errors) == 0, errors
