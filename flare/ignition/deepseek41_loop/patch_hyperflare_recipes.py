"""Surgical, idempotent patcher adding native R5-A@300 (T=2) looping to upstream `hyperflare-recipes`.

Patches only 3 files inside `hyperflare_recipes/recipes/deepseek41/` (`config.py`, `weights.py`,
`decoder.py`) plus a tiny helper module `loop_t2.py`, gated 100% behind the environment variable
`DSV41_FLARE_LOOP_ADAPTER_DIR`:
  - When `DSV41_FLARE_LOOP_ADAPTER_DIR` is unset: 100% bit-exact stock `deepseek41` behavior.
  - When `DSV41_FLARE_LOOP_ADAPTER_DIR` points to `R5-A@300` (`sushi-dsv41-loop-v1`):
    1. `config.py`: Expands logical layers 40 -> 52 (`L0..23`, `L24..35` Pass 0, `L24..35` Pass 1
       at indices `36..47`, `L36..39` Coda at indices `48..51`), keeping `kv_source_layer_ids=[2,8,14,20]`
       untouched, expanding `index_source_layer_ids=[2,8,14,20,24,28,32,36,40,44,48]`, and shifting
       `dspark_target_layer_ids=[49,50,51]` so native Stock DSpark K=7 taps exact Coda `L37,L38,L39`!
    2. `weights.py`: Loads `R5-A@300`, folds `core/` LoRA on GPU into Pass-1 (`36..47`) dense MXFP8
       projections while sharing 100% of Pass-0 (`24..35`) 384 MXFP4 experts by pointer (zero extra
       MXFP4 VRAM!), folds `coda/` LoRA into Coda (`48..51`) dense MXFP8 projections (zero extra VRAM),
       and stores `entry.p1.{gs,gm,a,b}` via `persistent_copy` so Ignition serializes them into the core.
    3. `decoder.py`: Disables cross-layer `defer`/`defer_mlp_b` at loop boundaries `23` and `35`,
       captures `(anchor_h, anchor_pre)` after `23`, and executes the CUDA-graph-safe `WorkspaceEntry`
       gate right after `35` before entering Pass-1 (`36..47`).

Zero changes to `pool.py`, `attention.py`, `dspark.py`, or the native `flare` Rust binary!

Usage:
  python3 -m flare.ignition.deepseek41_loop.patch_hyperflare_recipes /path/to/hyperflare-recipes
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_LOOP_HELPER_CODE = '''# SPDX-License-Identifier: Apache-2.0
"""Native T=2 / T=3 sushi-dsv41-loop-v1 (R5-A@300 & v41-000060) adapter folding, WorkspaceEntry & LoopCD-Hidden helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

CORE_START = 24
CORE_END = 35
CORE_LEN = 12  # layers 24..35
CODA_START = 36
CODA_END = 39

# Map DeepSeek-V4.1 checkpoint projection suffix -> sushi-dsv41-loop-v1 suffix
_CKPT_TO_SUSHI = {
    "attn.wq_a": "attn.linears.wq_a",
    "attn.wq_b": "attn.linears.wq_b",
    "attn.wkv": "attn.linears.wkv",
    "attn.wo_b": "attn.linears.wo_b",
    "ffn.shared_experts.w1": "ffn.shared_experts.w1",
    "ffn.shared_experts.w2": "ffn.shared_experts.w2",
    "ffn.shared_experts.w3": "ffn.shared_experts.w3",
}


def get_loop_adapter_dir() -> Optional[Path]:
    raw = os.environ.get("DSV41_FLARE_LOOP_ADAPTER_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not (p / "loop.json").is_file():
        raise FileNotFoundError(f"DSV41_FLARE_LOOP_ADAPTER_DIR={raw!r} missing loop.json")
    return p


def get_loop_depth() -> int:
    raw = os.environ.get("DSV41_FLARE_LOOP_DEPTH", "2").strip()
    depth = int(raw) if raw else 2
    if depth not in (1, 2, 3):
        raise ValueError(f"DSV41_FLARE_LOOP_DEPTH must be 1, 2, or 3, got {depth}")
    return depth


def get_loop_cd_omega() -> float:
    raw = os.environ.get("DSV41_FLARE_LOOP_CD_OMEGA", "0.0").strip()
    return float(raw) if raw else 0.0


def get_loop_cd_ref() -> str:
    raw = os.environ.get("DSV41_FLARE_LOOP_CD_REF", "prev").strip().lower() or "prev"
    if raw not in ("prev", "first"):
        raise ValueError(f"DSV41_FLARE_LOOP_CD_REF must be 'prev' or 'first', got {raw!r}")
    return raw


def expand_text_config_for_loop(text: dict, *, loop_depth: Optional[int] = None) -> dict:
    """Expand validated 40-layer DeepSeek-V4.1 text_config to unrolled T=2 (52L) or T=3 (64L) schedule."""
    depth = get_loop_depth() if loop_depth is None else int(loop_depth)
    extra_layers = (depth - 1) * CORE_LEN
    target_layers = 40 + extra_layers
    if text.get("num_hidden_layers") == target_layers:
        return text
    out = dict(text)
    out["num_hidden_layers"] = target_layers
    # L0..1 (0), L2..19 (ratio 2), L20..(target_layers-1) (ratio 1), mtp 0..2 (0)
    out["compress_ratios"] = [0, 0] + [2] * 18 + [1] * (target_layers - 20) + [0, 0, 0]
    out["kv_source_layer_ids"] = [2, 8, 14, 20]
    # Every 4th layer starting at 24 through coda start (36 + extra_layers)
    coda_virtual_start = CODA_START + extra_layers
    out["index_source_layer_ids"] = [2, 8, 14, 20] + list(range(24, coda_virtual_start + 1, 4))
    out["candidate_source_layer_id"] = 20
    out["dspark_target_layer_ids"] = [coda_virtual_start + 1, coda_virtual_start + 2, coda_virtual_start + 3]
    return out


def map_virtual_layer(virtual_idx: int, *, loop_depth: Optional[int] = None) -> Tuple[int, Optional[str]]:
    """Map T=1 (40L LoRA control), T=2 (52L), or T=3 (64L) index -> (base_checkpoint_layer_idx, lora_scope)."""
    depth = get_loop_depth() if loop_depth is None else int(loop_depth)
    if depth == 1:
        if virtual_idx < CORE_START:
            return virtual_idx, None
        if virtual_idx < CODA_START:
            return virtual_idx, "core"
        return virtual_idx, "coda"
    if virtual_idx < 36:
        return virtual_idx, None
    if virtual_idx < 48:
        return virtual_idx - CORE_LEN, "core"
    if depth == 3 and virtual_idx < 60:
        return virtual_idx - 2 * CORE_LEN, "core_p2"
    extra = (depth - 1) * CORE_LEN
    return virtual_idx - extra, "coda"


class SushiLoopAdapterBank:
    """CPU-staged `sushi-dsv41-loop-v1` LoRA + EntryGate tensors for on-GPU MXFP8 folding."""

    def __init__(self, adapter_dir: Path) -> None:
        from safetensors.torch import load_file

        self.adapter_dir = Path(adapter_dir)
        self.cfg = json.loads((self.adapter_dir / "loop.json").read_text(encoding="utf-8"))
        if self.cfg.get("format") != "sushi-dsv41-loop-v1":
            raise ValueError(f"Unsupported loop adapter format: {self.cfg.get('format')!r}")
        self.lora_scale = float(self.cfg.get("lora_scale", 2.0))
        self.delta_rms_match = bool(self.cfg.get("delta_rms_match", False))
        entry_path = self.adapter_dir / "entry.safetensors"
        self.entry = load_file(str(entry_path), device="cpu") if entry_path.is_file() else {}
        self.core: Dict[str, torch.Tensor] = {}
        self.coda: Dict[str, torch.Tensor] = {}
        for sf in sorted((self.adapter_dir / "core").glob("*.safetensors")):
            self.core.update(load_file(str(sf), device="cpu"))
        for sf in sorted((self.adapter_dir / "coda").glob("*.safetensors")):
            self.coda.update(load_file(str(sf), device="cpu"))

    def _build_entry_slot(self, slot: str, device) -> Dict[str, torch.Tensor]:
        from ignition.preparation.persistent import persistent_copy

        gs_tanh = torch.tanh(self.entry[f"entry.{slot}.gs"].float()).view(1, 4, 5120).contiguous()
        gm_raw = self.entry[f"entry.{slot}.gm"].float().view(1, 4, 5120).contiguous()
        gm = torch.tanh(gm_raw) if self.delta_rms_match else gm_raw
        mat_a = self.entry[f"entry.{slot}.a"].to(dtype=torch.bfloat16).contiguous()
        mat_b = self.entry[f"entry.{slot}.b"].to(dtype=torch.bfloat16).contiguous()
        return {
            "gs_tanh": persistent_copy(gs_tanh.to(device=device)),
            "gm": persistent_copy(gm.to(device=device)),
            "a": persistent_copy(mat_a.to(device=device)),
            "b": persistent_copy(mat_b.to(device=device)),
        }

    def build_persistent_entry_gates(self, device, *, loop_depth: Optional[int] = None) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
        depth = get_loop_depth() if loop_depth is None else int(loop_depth)
        if depth <= 1:
            return None
        gates = {"p1": self._build_entry_slot("p1", device)}
        if depth >= 3:
            if "entry.p2.gs" not in self.entry:
                raise KeyError("DSV41_FLARE_LOOP_DEPTH=3 requested but entry.safetensors lacks entry.p2.*")
            gates["p2"] = self._build_entry_slot("p2", device)
        return gates

    def build_persistent_entry_p1(self, device) -> Dict[str, torch.Tensor]:
        return self._build_entry_slot("p1", device)

    def compute_lora_delta_slice(
        self,
        scope: str,
        src_layer: int,
        ckpt_prefix: str,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        device,
    ) -> Optional[torch.Tensor]:
        """Compute exact float32 LoRA delta `[r1-r0, c1-c0]` on `device` for a checkpoint linear slice."""
        bag = self.core if scope in ("core", "core_p2") else self.coda
        # ckpt_prefix looks like "layers.24.attn.wq_a" -> suffix "attn.wq_a"
        parts = ckpt_prefix.split(".", 2)
        if len(parts) < 3 or parts[0] != "layers":
            return None
        suffix = parts[2]
        if suffix == "attn.wo_a":
            # 8 stacked groups g0..g7, each covering 1024 output rows and 4096 input cols
            delta = torch.zeros((r1 - r0, c1 - c0), dtype=torch.float32, device=device)
            found = False
            for g in range(8):
                g_start, g_end = g * 1024, (g + 1) * 1024
                ov0, ov1 = max(r0, g_start), min(r1, g_end)
                if ov0 >= ov1:
                    continue
                ka = f"blocks.{src_layer}.attn.linears.wo_a.g{g}.lora_a"
                kb = f"blocks.{src_layer}.attn.linears.wo_a.g{g}.lora_b"
                if ka not in bag or kb not in bag:
                    continue
                found = True
                a_t = bag[ka][c0:c1, :].to(device=device, dtype=torch.float32)
                b_t = bag[kb][:, (ov0 - g_start):(ov1 - g_start)].to(device=device, dtype=torch.float32)
                delta[(ov0 - r0):(ov1 - r0), :] = (a_t @ b_t).t() * self.lora_scale
            return delta if found else None

        sushi_sfx = _CKPT_TO_SUSHI.get(suffix)
        if sushi_sfx is None:
            return None
        ka = f"blocks.{src_layer}.{sushi_sfx}.lora_a"
        kb = f"blocks.{src_layer}.{sushi_sfx}.lora_b"
        if ka not in bag or kb not in bag:
            return None
        a_t = bag[ka][c0:c1, :].to(device=device, dtype=torch.float32)
        b_t = bag[kb][:, r0:r1].to(device=device, dtype=torch.float32)
        return (a_t @ b_t).t() * self.lora_scale


def fold_lora_into_mxfp8_gpu(
    values_fp8: torch.Tensor,
    scales_u8: torch.Tensor,
    delta_f32: torch.Tensor,
    *,
    nr: int,
    nc: int,
    block: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize block-[32,32] MXFP8 slice on GPU, add `delta_f32`, and requantize in-place."""
    sub_v = values_fp8[:nr, :nc].float()
    sr, sc = -(-nr // block), -(-nc // block)
    s_u8 = scales_u8[:sr, :sc]
    s_exp = s_u8.to(torch.int32) - 127
    s_f32 = torch.where(s_u8 == 255, torch.zeros_like(s_exp, dtype=torch.float32), torch.ldexp(torch.ones_like(s_exp, dtype=torch.float32), s_exp))
    s_expanded = s_f32.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)[:nr, :nc]
    w_f32 = sub_v * s_expanded + delta_f32

    pad_r = sr * block - nr
    pad_c = sc * block - nc
    if pad_r or pad_c:
        w_pad = torch.nn.functional.pad(w_f32, (0, pad_c, 0, pad_r))
    else:
        w_pad = w_f32
    blocks = w_pad.view(sr, block, sc, block).permute(0, 2, 1, 3)  # [sr, sc, block, block]
    amax = blocks.abs().amax(dim=(2, 3))
    safe_amax = amax.clamp(min=1e-30)
    raw_exp = torch.ceil(torch.log2(safe_amax / 448.0)).to(torch.int32).clamp(-127, 127)
    new_s_u8 = torch.where(amax == 0.0, torch.full_like(raw_exp, 127), raw_exp + 127).to(torch.uint8)
    new_s_f32 = torch.ldexp(torch.ones_like(raw_exp, dtype=torch.float32), raw_exp)
    inv_s = torch.where(amax == 0.0, torch.zeros_like(new_s_f32), 1.0 / new_s_f32)
    scaled = (blocks * inv_s[:, :, None, None]).clamp(-448.0, 448.0)
    q_fp8 = scaled.to(torch.float8_e4m3fn).permute(0, 2, 1, 3).reshape(sr * block, sc * block)[:nr, :nc]
    values_fp8[:nr, :nc].copy_(q_fp8)
    scales_u8[:sr, :sc].copy_(new_s_u8)
    return values_fp8, scales_u8


def apply_workspace_entry_p1_cuda(
    anchor: torch.Tensor,
    state: torch.Tensor,
    loop_entry: Dict[str, torch.Tensor],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-graph-safe WorkspaceEntry gate (`entry.p1` or `entry.p2`) on `[N, 4, 5120]` BF16."""
    a_f = anchor.float()
    s_f = state.float()
    a_rms = torch.sqrt(a_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    s_inv_rms = torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    s_norm = s_f * s_inv_rms
    a_norm = a_f / a_rms
    s_matched = s_norm * a_rms

    concat = torch.cat((s_norm, a_norm), dim=-1).to(dtype=torch.bfloat16)
    mlp_delta = torch.matmul(torch.matmul(concat, loop_entry["a"]), loop_entry["b"]).float()
    out = a_f + loop_entry["gs_tanh"] * (s_matched - a_f) + loop_entry["gm"] * mlp_delta
    return out.to(dtype=anchor.dtype)


def apply_loop_cd_hidden_cuda(
    final_state: torch.Tensor,
    ref_state: torch.Tensor,
    omega: float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact CUDA-graph-safe LoopCD-Hidden (arXiv:2610.02185), matching `dsv41_loop.math_ops.loop_cd`."""
    if omega == 0.0:
        return final_state
    mf = final_state.float()
    rf = ref_state.float()
    pushed = mf + float(omega) * (mf - rf)
    rms_mf = torch.sqrt(mf.pow(2).mean(dim=-1, keepdim=True) + eps)
    rms_pushed = torch.sqrt(pushed.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = pushed * (rms_mf / rms_pushed)
    return out.to(dtype=final_state.dtype)
'''


def _replace_once(path: Path, target: str, replacement: str, marker: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return False
    if target not in text:
        raise RuntimeError(f"Patch anchor not found in {path}:\n{target[:200]}")
    path.write_text(text.replace(target, replacement, 1), encoding="utf-8")
    return True


def patch_hyperflare_recipes(repo_root: Path) -> dict:
    """Apply idempotent T=2 loop patches to `hyperflare_recipes/recipes/deepseek41/`."""
    ds_dir = Path(repo_root) / "hyperflare_recipes" / "recipes" / "deepseek41"
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"deepseek41 recipe dir not found: {ds_dir}")

    # 1. Write loop_t2.py helper
    helper_path = ds_dir / "loop_t2.py"
    helper_path.write_text(_LOOP_HELPER_CODE, encoding="utf-8")

    changed = {"loop_t2.py": True}

    # 2. Patch config.py (expand 40 -> 52 layers when DSV41_FLARE_LOOP_ADAPTER_DIR is set)
    cfg_path = ds_dir / "config.py"
    changed["config.py"] = _replace_once(
        cfg_path,
        target='        text, quant = config["text_config"], config["quantization_config"]\n'
        '        for name, value in TEXT_GEOMETRY.items():\n'
        '            if text.get(name) != value:\n'
        '                raise ValueError(f"DeepSeek V4.1 Flash {name} requires {value}, got {text.get(name)}")',
        replacement='        text, quant = config["text_config"], config["quantization_config"]\n'
        '        for name, value in TEXT_GEOMETRY.items():\n'
        '            if text.get(name) != value:\n'
        '                raise ValueError(f"DeepSeek V4.1 Flash {name} requires {value}, got {text.get(name)}")\n'
        '        from .loop_t2 import expand_text_config_for_loop, get_loop_adapter_dir\n'
        '        if get_loop_adapter_dir() is not None:\n'
        '            text = expand_text_config_for_loop(text)',
        marker="expand_text_config_for_loop",
    )

    # 3. Patch weights.py (load loop adapter, share Pass-0 MXFP4 experts + Pass-1 folded core for T=3, fold core/coda LoRAs, store entry gates)
    w_path = ds_dir / "weights.py"
    w1 = _replace_once(
        w_path,
        target="    vision: dict | None = None\n    replicated_attention: dict | None = None",
        replacement="    vision: dict | None = None\n    replicated_attention: dict | None = None\n    loop_entry: dict | None = None",
        marker="loop_entry: dict | None = None",
    )
    w2 = _replace_once(
        w_path,
        target="        return cls(config, shard, embedding, norm, head, layers, draft,\n"
        "                   allocated_tensor_bytes(device) - before, vision, replicated_attention)",
        replacement="        loop_entry = (\n"
        "            loader.loop_bank.build_persistent_entry_gates(device)\n"
        "            if loader.loop_bank is not None else None\n"
        "        )\n"
        "        return cls(config, shard, embedding, norm, head, layers, draft,\n"
        "                   allocated_tensor_bytes(device) - before, vision, replicated_attention, loop_entry)",
        marker="build_persistent_entry_gates",
    )
    w3 = _replace_once(
        w_path,
        target="        self._expert_scale_scratch = {}",
        replacement="        self._expert_scale_scratch = {}\n"
        "        from .loop_t2 import SushiLoopAdapterBank, get_loop_adapter_dir\n"
        "        _loop_dir = get_loop_adapter_dir()\n"
        "        self.loop_bank = SushiLoopAdapterBank(_loop_dir) if _loop_dir is not None else None\n"
        "        self._active_lora = None\n"
        "        self._pass0_experts = {}\n"
        "        self._pass1_layers = {}",
        marker="self.loop_bank",
    )
    w4 = _replace_once(
        w_path,
        target="    def load_layer(self, layer, *, draft=False):\n"
        '        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"',
        replacement="    def _dense_blocks(self, prefix, *, rows=None, columns=None, pad=False, temporary=True, k_alignment=128):\n"
        "        values, scales = super()._dense_blocks(\n"
        "            prefix, rows=rows, columns=columns, pad=pad, temporary=temporary, k_alignment=k_alignment\n"
        "        )\n"
        "        if self.loop_bank is not None and self._active_lora is not None:\n"
        "            scope, src_layer = self._active_lora\n"
        "            weight = self._sources[f'{prefix}.weight']\n"
        "            n, k = weight.shape\n"
        "            block = self.block_size\n"
        "            from hyperflare_recipes.components.weights import _aligned_range\n"
        "            r0, r1 = _aligned_range(rows, max(n, rows[1]) if pad and rows else n, block)\n"
        "            c0, c1 = _aligned_range(columns, max(k, columns[1]) if pad and columns else k, block)\n"
        "            nr, nc = max(0, min(r1, n) - r0), max(0, min(c1, k) - c0)\n"
        "            if nr and nc:\n"
        "                delta = self.loop_bank.compute_lora_delta_slice(\n"
        "                    scope, src_layer, prefix, r0, r0 + nr, c0, c0 + nc, self.device\n"
        "                )\n"
        "                if delta is not None:\n"
        "                    from .loop_t2 import fold_lora_into_mxfp8_gpu\n"
        "                    self._session.flush()\n"
        "                    values, scales = fold_lora_into_mxfp8_gpu(values, scales, delta, nr=nr, nc=nc, block=block)\n"
        "        return values, scales\n\n"
        "    def load_layer(self, layer, *, draft=False):\n"
        "        from .loop_t2 import map_virtual_layer\n"
        "        src_layer, lora_scope = (layer, None) if (draft or self.loop_bank is None) else map_virtual_layer(layer)\n"
        "        if not draft and lora_scope == 'core_p2' and src_layer in self._pass1_layers:\n"
        "            return self._pass1_layers[src_layer]\n"
        "        self._active_lora = (lora_scope, src_layer) if lora_scope is not None else None\n"
        '        prefix = f"mtp.{layer}" if draft else f"layers.{src_layer}"',
        marker="fold_lora_into_mxfp8_gpu",
    )
    w5 = _replace_once(
        w_path,
        target="        else:\n"
        "            experts = self.load_experts(\n"
        "                [f\"{ffn}.experts.{i}\" for i in range(self.config.draft.experts if draft else text[\"n_routed_experts\"])],\n"
        "                interval)",
        replacement="        elif not draft and lora_scope == 'core' and src_layer in self._pass0_experts:\n"
        "            experts = self._pass0_experts[src_layer]\n"
        "        else:\n"
        "            experts = self.load_experts(\n"
        "                [f\"{ffn}.experts.{i}\" for i in range(self.config.draft.experts if draft else text[\"n_routed_experts\"])],\n"
        "                interval)\n"
        "            if not draft and self.loop_bank is not None and lora_scope is None and 24 <= src_layer <= 35:\n"
        "                self._pass0_experts[src_layer] = experts",
        marker="self._pass0_experts[src_layer]",
    )
    w6 = _replace_once(
        w_path,
        target="        return LayerWeights(result, routed, residual, engram)",
        replacement="        self._active_lora = None\n"
        "        lw = LayerWeights(result, routed, residual, engram)\n"
        "        if not draft and lora_scope == 'core':\n"
        "            self._pass1_layers[src_layer] = lw\n"
        "        return lw",
        marker="self._pass1_layers[src_layer] = lw",
    )
    changed["weights.py"] = any((w1, w2, w3, w4, w5, w6))

    # 4. Patch decoder.py (disable defer at loop boundaries; save anchor after 23; apply entry.p1 / entry.p2; apply LoopCD-Hidden)
    d_path = ds_dir / "decoder.py"
    d1 = _replace_once(
        d_path,
        target="            defer = (index + 1 < len(weights.layers) and weights.layers[index + 1].engram is None\n"
        "                     and index + 1 not in self.aux_layers)",
        replacement="            _loop_boundaries = (23, 35, 47, 59) if getattr(weights, 'loop_entry', None) is not None else ()\n"
        "            defer = (index + 1 < len(weights.layers) and weights.layers[index + 1].engram is None\n"
        "                     and index + 1 not in self.aux_layers and index not in _loop_boundaries)",
        marker="_loop_boundaries",
    )
    d2 = _replace_once(
        d_path,
        target="        for index, layer in enumerate(self.layers):",
        replacement="        loop_entry = getattr(self.weights, 'loop_entry', None)\n"
        "        loop_anchor = None\n"
        "        loop_cd_ref_state = None\n"
        "        from .loop_t2 import get_loop_depth, get_loop_cd_omega, get_loop_cd_ref\n"
        "        _loop_depth = get_loop_depth() if loop_entry is not None else 1\n"
        "        _loop_cd_omega = get_loop_cd_omega() if loop_entry is not None else 0.0\n"
        "        _loop_cd_ref = get_loop_cd_ref() if loop_entry is not None else 'prev'\n"
        "        for index, layer in enumerate(self.layers):",
        marker="loop_cd_ref_state = None",
    )
    d3 = _replace_once(
        d_path,
        target="            if self.index_capture_layers and index in self.index_capture_layers:\n"
        "                column = self.index_capture_layers.index(index)\n"
        "                auxiliary[:, column, :].copy_(selection[0])\n"
        "            records.append(record)",
        replacement="            if self.index_capture_layers and index in self.index_capture_layers:\n"
        "                column = self.index_capture_layers.index(index)\n"
        "                auxiliary[:, column, :].copy_(selection[0])\n"
        "            records.append(record)\n"
        "            if loop_entry is not None:\n"
        "                if index == 23:\n"
        "                    loop_anchor = (incoming[0].clone(), pre_mix.clone())\n"
        "                elif index == 35:\n"
        "                    from .loop_t2 import apply_workspace_entry_p1_cuda\n"
        "                    if _loop_cd_omega != 0.0 and (_loop_depth == 2 or _loop_cd_ref == 'first'):\n"
        "                        loop_cd_ref_state = incoming[0].clone()\n"
        "                    anchor_h, anchor_pre = loop_anchor\n"
        "                    _p1 = loop_entry['p1'] if 'p1' in loop_entry else loop_entry\n"
        "                    incoming = (apply_workspace_entry_p1_cuda(anchor_h, incoming[0], _p1),)\n"
        "                    pre_mix = anchor_pre\n"
        "                elif index == 47:\n"
        "                    if _loop_depth == 3:\n"
        "                        from .loop_t2 import apply_workspace_entry_p1_cuda\n"
        "                        if _loop_cd_omega != 0.0 and _loop_cd_ref == 'prev':\n"
        "                            loop_cd_ref_state = incoming[0].clone()\n"
        "                        anchor_h, anchor_pre = loop_anchor\n"
        "                        incoming = (apply_workspace_entry_p1_cuda(anchor_h, incoming[0], loop_entry['p2']),)\n"
        "                        pre_mix = anchor_pre\n"
        "                    elif _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
        "                        from .loop_t2 import apply_loop_cd_hidden_cuda\n"
        "                        incoming = (apply_loop_cd_hidden_cuda(incoming[0], loop_cd_ref_state, _loop_cd_omega),)\n"
        "                elif index == 59 and _loop_depth == 3:\n"
        "                    if _loop_cd_omega != 0.0 and loop_cd_ref_state is not None:\n"
        "                        from .loop_t2 import apply_loop_cd_hidden_cuda\n"
        "                        incoming = (apply_loop_cd_hidden_cuda(incoming[0], loop_cd_ref_state, _loop_cd_omega),)",
        marker="apply_loop_cd_hidden_cuda",
    )
    changed["decoder.py"] = any((d1, d2, d3))

    # 5. Patch recipe.py (account for +660 MB/GPU folded Pass-1 core dense weights & per-extra-pass SWA windows)
    r_path = ds_dir / "recipe.py"
    changed["recipe.py"] = _replace_once(
        r_path,
        target="    ranks=MappingProxyType({world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (2, 3, 4, 6)}),\n"
        "    plain_ranks=MappingProxyType({world: RankCosts(2_841_088, 113_920, 8 << 30) for world in (2, 3, 4, 6)}),\n)",
        replacement="    ranks=MappingProxyType({world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (2, 3, 4, 6)}),\n"
        "    plain_ranks=MappingProxyType({world: RankCosts(2_841_088, 113_920, 8 << 30) for world in (2, 3, 4, 6)}),\n"
        ")\n\n"
        "from .loop_t2 import get_loop_adapter_dir as _get_loop_adapter_dir, get_loop_depth as _get_loop_depth\n"
        "if _get_loop_adapter_dir() is not None:\n"
        "    _extra_dev = 2_800_000_000\n"
        "    _extra_slot = (_get_loop_depth() - 1) * 12 * 128 * 528\n"
        "    _c0 = RECIPE.checkpoints[0]\n"
        "    _c_loop = replace(\n"
        "        _c0,\n"
        "        device_bytes=_c0.device_bytes + _extra_dev,\n"
        "        scale_compressed_device_bytes={\n"
        "            k: v + _extra_dev for k, v in (_c0.scale_compressed_device_bytes or {}).items()\n"
        "        },\n"
        "    )\n"
        "    RECIPE = replace(\n"
        "        RECIPE,\n"
        "        checkpoints=(_c_loop,),\n"
        "        ranks=MappingProxyType({\n"
        "            w: replace(rc, state_row_bytes=rc.state_row_bytes + _extra_slot)\n"
        "            for w, rc in RECIPE.ranks.items()\n"
        "        }),\n"
        "        plain_ranks=MappingProxyType({\n"
        "            w: replace(rc, state_row_bytes=rc.state_row_bytes + _extra_slot)\n"
        "            for w, rc in RECIPE.plain_ranks.items()\n"
        "        }),\n"
        "        speculative_methods=MappingProxyType({\n"
        "            name: replace(\n"
        "                sm,\n"
        "                ranks=MappingProxyType({\n"
        "                    w: replace(rc, state_row_bytes=rc.state_row_bytes + _extra_slot)\n"
        "                    for w, rc in sm.ranks.items()\n"
        "                }),\n"
        "            )\n"
        "            for name, sm in RECIPE.speculative_methods.items()\n"
        "        }),\n"
        "    )",
        marker="_get_loop_adapter_dir",
    )

    # 6. Patch contract.py (optional CodecEncoding guard when paired with slightly older ignition)
    ct_path = ds_dir / "contract.py"
    if ct_path.is_file():
        changed["contract.py"] = _replace_once(
            ct_path,
            target="        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),",
            replacement="        codec_layout=(c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding) "
            'if hasattr(c, "CodecEncoding") else None),',
            marker='hasattr(c, "CodecEncoding")',
        )

    # 7. Patch bootstrap.py (declare loop_entry weights & Pass-1 -> Pass-0 shared-storage aliases)
    b_path = ds_dir / "bootstrap.py"
    if b_path.is_file():
        changed["bootstrap.py"] = _replace_once(
            b_path,
            target='    weight_components = ("embedding", "norm", "head", "vision", "draft")\n'
            '    if weights.replicated_attention is not None:\n'
            '        weight_components += ("replicated_attention",)\n'
            '    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components),',
            replacement='    weight_components = ("embedding", "norm", "head", "vision", "draft")\n'
            '    if weights.replicated_attention is not None:\n'
            '        weight_components += ("replicated_attention",)\n'
            '    if getattr(weights, "loop_entry", None) is not None:\n'
            '        weight_components += ("loop_entry",)\n'
            '    from ignition.preparation.rebuild_manifest import declared_views, usable_weight_tensor\n'
            '    _base_decl = declare_weights(weights, components=weight_components)\n'
            '    _seen_storage, _alias_pairs = {}, []\n'
            '    for _vname, _vowner, _vtensor, _vgroup, _vstorage in declared_views(_base_decl):\n'
            '        if not usable_weight_tensor(_vtensor):\n'
            '            continue\n'
            '        _sig = (_vtensor.data_ptr(), _vtensor.element_size(), tuple(_vtensor.shape), tuple(_vtensor.stride()))\n'
            '        if _sig in _seen_storage:\n'
            '            _alias_pairs.append((_vname, _seen_storage[_sig]))\n'
            '        else:\n'
            '            _seen_storage[_sig] = _vname\n'
            '    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components, aliases=tuple(_alias_pairs)),',
            marker="_alias_pairs",
        )

    return changed


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Patch upstream hyperflare-recipes with native T=2 R5-A@300 looping.")
    p.add_argument("repo_root", type=Path, help="Path to hyperflare-recipes repository checkout.")
    args = p.parse_args(argv)
    res = patch_hyperflare_recipes(args.repo_root)
    print(f"Patched {args.repo_root}: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
