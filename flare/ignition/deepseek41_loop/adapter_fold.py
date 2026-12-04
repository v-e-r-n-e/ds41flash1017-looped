"""Exact `sushi-dsv41-loop-v1` (R5-A@300) loader, WorkspaceEntry gate, and MXFP8 LoRA folder.

Pure-NumPy + stdlib implementation (with optional PyTorch fast path when CUDA is present)
for Ignition build-time weight folding:
  - Folds Coda LoRAs (`L36-L39`) directly into base MXFP8 weights (zero runtime VRAM/compute cost).
  - Folds Pass-1 Core LoRAs (`L24-L35`) into cloned dense MXFP8 attention/shared-MLP weights
    (~660 MB/GPU across TP4) while sharing 100% of the 384 MXFP4 routed experts by pointer
    between Pass 0 and Pass 1.
  - Implements exact `entry.p{q}` WorkspaceEntry gate matching `sliderforthewin/Looped-DeepSeek-V4.1-Flash`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ...packager.safetensors_io import read_safetensors

CORE_LAYER_RANGE: Tuple[int, int] = (24, 35)  # inclusive L24..L35 (12 layers)
CODA_LAYER_RANGE: Tuple[int, int] = (36, 39)  # inclusive L36..L39 (4 layers)

# Canonical mapping: (R5-A sushi key suffix -> official DeepSeek-V4.1 checkpoint linear prefix)
LOOP_TARGET_PROJECTIONS: Tuple[Tuple[str, str], ...] = (
    ("attn.linears.wq_a", "attn.wq_a"),
    ("attn.linears.wq_b", "attn.wq_b"),
    ("attn.linears.wkv", "attn.wkv"),
    ("attn.linears.wo_b", "attn.wo_b"),
    ("ffn.shared_experts.w1", "ffn.shared_experts.w1"),
    ("ffn.shared_experts.w2", "ffn.shared_experts.w2"),
    ("ffn.shared_experts.w3", "ffn.shared_experts.w3"),
) + tuple(
    (f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}") for g in range(8)
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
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
        lut[code] = sign * val
    return lut


_FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()
# Positive non-NaN E4M3 codes 0..126 in ascending order for exact nearest-value quantization
_FP8_POS_VALUES: np.ndarray = _FP8_E4M3_LUT[:127].copy()


def dequantize_mxfp8_block_f32(
    weight_u8: np.ndarray,
    scale_e8m0_u8: np.ndarray,
    block_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    """Dequantize DeepSeek-V4.1 block-[32,32] F8_E4M3 weight + F8_E8M0 scale to float32."""
    w_codes = np.asarray(weight_u8, dtype=np.uint8)
    scales = np.asarray(scale_e8m0_u8, dtype=np.uint8)
    w_f32 = _FP8_E4M3_LUT[w_codes]
    exp_i32 = scales.astype(np.int32) - 127
    s_f32 = np.where(scales == 255, 0.0, np.ldexp(np.ones_like(exp_i32, dtype=np.float32), exp_i32))
    m, n = w_f32.shape
    bm, bn = block_size
    expanded = np.repeat(np.repeat(s_f32, bm, axis=0), bn, axis=1)[:m, :n]
    return (w_f32 * expanded).astype(np.float32)


def quantize_mxfp8_block_u8(
    weight_f32: np.ndarray,
    block_size: Tuple[int, int] = (32, 32),
) -> Tuple[np.ndarray, np.ndarray]:
    """Re-quantize float32 [M, N] matrix into block-[32,32] F8_E4M3 + F8_E8M0 scales."""
    w = np.asarray(weight_f32, dtype=np.float32)
    m, n = w.shape
    bm, bn = block_size
    pad_m = (bm - (m % bm)) % bm
    pad_n = (bn - (n % bn)) % bn
    if pad_m or pad_n:
        w_pad = np.pad(w, ((0, pad_m), (0, pad_n)), mode="constant")
    else:
        w_pad = w
    mb, nb = w_pad.shape[0] // bm, w_pad.shape[1] // bn
    blocks = w_pad.reshape(mb, bm, nb, bn).transpose(0, 2, 1, 3)  # [mb, nb, bm, bn]
    amax = np.max(np.abs(blocks), axis=(2, 3))  # [mb, nb]

    # Choose power-of-two E8M0 scale so max(|block|) / scale <= 448.0
    safe_amax = np.maximum(amax, 1e-30)
    raw_exp = np.ceil(np.log2(safe_amax / 448.0)).astype(np.int32)
    exp_clamped = np.clip(raw_exp, -127, 127)
    scale_u8 = np.where(amax == 0.0, np.uint8(127), (exp_clamped + 127).astype(np.uint8))
    scale_f32 = np.ldexp(np.ones_like(exp_clamped, dtype=np.float32), exp_clamped)
    inv_scale = np.where(amax == 0.0, 0.0, 1.0 / scale_f32)

    scaled = blocks * inv_scale[:, :, None, None]
    signs = (scaled < 0.0).astype(np.uint8) << 7
    abs_vals = np.clip(np.abs(scaled), 0.0, 448.0)
    idx = np.searchsorted(_FP8_POS_VALUES, abs_vals, side="left")
    idx = np.clip(idx, 0, 126)
    prev_idx = np.maximum(idx - 1, 0)
    d_hi = np.abs(_FP8_POS_VALUES[idx] - abs_vals)
    d_lo = np.abs(_FP8_POS_VALUES[prev_idx] - abs_vals)
    best_code = np.where(d_lo <= d_hi, prev_idx, idx).astype(np.uint8)
    codes_blocks = signs | best_code
    codes_full = codes_blocks.transpose(0, 2, 1, 3).reshape(mb * bm, nb * bn)[:m, :n]
    return np.ascontiguousarray(codes_full, dtype=np.uint8), np.ascontiguousarray(scale_u8, dtype=np.uint8)


def fold_lora_into_weight_f32(
    base_weight_f32: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    lora_scale: float,
) -> np.ndarray:
    """Fold LoRA delta into `[out_features, in_features]` linear weight.

    Automatically handles both `sushi-dsv41-loop-v1` layout (`A: [in, r], B: [r, out]`)
    and PEFT layout (`A: [r, in], B: [out, r]`).
    """
    w = np.asarray(base_weight_f32, dtype=np.float32)
    a = np.asarray(lora_a, dtype=np.float32)
    b = np.asarray(lora_b, dtype=np.float32)
    out_f, in_f = w.shape
    if a.shape[0] == in_f and b.shape[1] == out_f and a.shape[1] == b.shape[0]:
        delta = (a @ b).T  # [out, in]
    elif a.shape[1] == in_f and b.shape[0] == out_f and a.shape[0] == b.shape[1]:
        delta = b @ a  # [out, in]
    else:
        raise ValueError(
            f"Incompatible LoRA shapes A={a.shape}, B={b.shape} for base weight {w.shape}"
        )
    return (w + np.float32(lora_scale) * delta).astype(np.float32)


def _rms_norm_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True) + eps)
    return (x.astype(np.float32) / rms).astype(np.float32)


def apply_workspace_entry_numpy(
    anchor: np.ndarray,
    state: np.ndarray,
    entry_tensors: Mapping[str, np.ndarray],
    *,
    pass_idx: int = 1,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact NumPy reference for `sushi-dsv41-loop-v1` WorkspaceEntry gate (`entry.p{pass_idx}`).

    Formula from `R5-A@300/loop.json`:
      `x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), rms_norm(a)] @ A @ B)`
    applied per hyper-connection stream `[..., hc_mult, hidden]`.
    """
    pfx = f"entry.p{pass_idx}"
    gs = np.asarray(entry_tensors[f"{pfx}.gs"], dtype=np.float32)
    gm = np.asarray(entry_tensors[f"{pfx}.gm"], dtype=np.float32)
    mat_a = np.asarray(entry_tensors[f"{pfx}.a"], dtype=np.float32)  # [2*H, r]
    mat_b = np.asarray(entry_tensors[f"{pfx}.b"], dtype=np.float32)  # [r, H]

    a_f = np.asarray(anchor, dtype=np.float32)
    s_f = np.asarray(state, dtype=np.float32)
    a_rms = np.sqrt(np.mean(a_f * a_f, axis=-1, keepdims=True) + eps)
    s_norm = _rms_norm_np(s_f, eps=eps)
    a_norm = a_f / a_rms
    s_matched = s_norm * a_rms

    # Broadcast [hc_mult, hidden] over leading batch/seq dims
    lead_shape = (1,) * (a_f.ndim - 2) + gs.shape
    gs_b = np.tanh(gs).reshape(lead_shape)
    gm_b = gm.reshape(lead_shape)

    concat = np.concatenate([s_norm, a_norm], axis=-1)
    mlp_delta = (concat @ mat_a) @ mat_b
    return (a_f + gs_b * (s_matched - a_f) + gm_b * mlp_delta).astype(np.float32)


def apply_workspace_entry_torch(
    anchor: Any,
    state: Any,
    entry_tensors: Mapping[str, Any],
    *,
    pass_idx: int = 1,
    eps: float = 1e-6,
) -> Any:
    """CUDA-graph-safe PyTorch implementation of `sushi-dsv41-loop-v1` WorkspaceEntry gate."""
    import torch

    pfx = f"entry.p{pass_idx}"
    gs = entry_tensors[f"{pfx}.gs"]
    gm = entry_tensors[f"{pfx}.gm"]
    mat_a = entry_tensors[f"{pfx}.a"]
    mat_b = entry_tensors[f"{pfx}.b"]

    a_f = anchor.float()
    s_f = state.float()
    a_rms = torch.sqrt(torch.mean(a_f * a_f, dim=-1, keepdim=True) + eps)
    s_rms = torch.sqrt(torch.mean(s_f * s_f, dim=-1, keepdim=True) + eps)
    s_norm = s_f / s_rms
    a_norm = a_f / a_rms
    s_matched = s_norm * a_rms

    lead_shape = (1,) * (a_f.ndim - 2) + tuple(gs.shape)
    gs_b = torch.tanh(gs.float()).view(lead_shape)
    gm_b = gm.float().view(lead_shape)

    concat = torch.cat([s_norm, a_norm], dim=-1)
    mlp_delta = torch.matmul(torch.matmul(concat, mat_a.float()), mat_b.float())
    return (a_f + gs_b * (s_matched - a_f) + gm_b * mlp_delta).to(dtype=anchor.dtype)


@dataclass(frozen=True)
class LoadedSushiLoopAdapter:
    adapter_dir: Path
    loop_config: Dict[str, Any]
    core_layers: Tuple[int, ...]
    coda_layers: Tuple[int, ...]
    lora_scale: float
    entry_tensors: Dict[str, np.ndarray]
    core_tensors: Dict[str, np.ndarray]
    coda_tensors: Dict[str, np.ndarray]

    def get_lora_pair(
        self,
        scope: str,
        layer_idx: int,
        sushi_suffix: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        bag = self.core_tensors if scope == "core" else self.coda_tensors
        ka = f"blocks.{layer_idx}.{sushi_suffix}.lora_a"
        kb = f"blocks.{layer_idx}.{sushi_suffix}.lora_b"
        if ka in bag and kb in bag:
            return bag[ka], bag[kb]
        return None


def _load_dir_safetensors(directory: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for sf in sorted(directory.glob("*.safetensors")):
        tensors, _ = read_safetensors(sf)
        out.update(tensors)
    if not out:
        raise FileNotFoundError(f"No .safetensors files found in {directory}")
    return out


def load_sushi_loop_adapter(
    adapter_dir: Path,
    *,
    verify_sha256: bool = True,
) -> LoadedSushiLoopAdapter:
    """Load and cryptographically verify a `sushi-dsv41-loop-v1` adapter (e.g. `R5-A@300`)."""
    root = Path(adapter_dir)
    cfg_path = root / "loop.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing loop.json in {root}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("format") != "sushi-dsv41-loop-v1":
        raise ValueError(f"Expected format='sushi-dsv41-loop-v1', got {cfg.get('format')!r}")

    entry_path = root / "entry.safetensors"
    if not entry_path.is_file():
        raise FileNotFoundError(f"Missing {entry_path}")
    if verify_sha256 and cfg.get("entry_sha256"):
        got = _sha256_file(entry_path)
        if got != cfg["entry_sha256"]:
            raise ValueError(f"entry.safetensors SHA-256 mismatch: {got} != {cfg['entry_sha256']}")

    core_dir = root / "core"
    coda_dir = root / "coda"
    if verify_sha256:
        for name, sub_dir in (("core", core_dir), ("coda", coda_dir)):
            expected = (cfg.get("adapters") or {}).get(name, {}).get("adapter_sha256")
            sf = sub_dir / "adapter.safetensors"
            if expected and sf.is_file():
                got = _sha256_file(sf)
                if got != expected:
                    raise ValueError(f"{name}/adapter.safetensors SHA-256 mismatch: {got} != {expected}")

    entry_t, _ = read_safetensors(entry_path)
    core_t = _load_dir_safetensors(core_dir)
    coda_t = _load_dir_safetensors(coda_dir)

    core_layers = tuple(int(x) for x in (cfg.get("adapters") or {}).get("core", {}).get("layers", range(24, 36)))
    coda_layers = tuple(int(x) for x in (cfg.get("adapters") or {}).get("coda", {}).get("layers", range(36, 40)))
    lora_scale = float(cfg.get("lora_scale", 2.0))

    return LoadedSushiLoopAdapter(
        adapter_dir=root,
        loop_config=cfg,
        core_layers=core_layers,
        coda_layers=coda_layers,
        lora_scale=lora_scale,
        entry_tensors=entry_t,
        core_tensors=core_t,
        coda_tensors=coda_t,
    )
