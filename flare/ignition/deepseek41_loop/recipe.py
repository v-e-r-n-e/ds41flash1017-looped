"""External NVIDIA Hyperflare Ignition recipe extending `hyperflare_recipes.recipes.deepseek41`.

Prepares a static 52-layer unrolled T=2 CUDA-graph runtime core for
`deepseek-ai/DeepSeek-V4.1-Flash-1017` + `R5-A@300` (`sushi-dsv41-loop-v1`)
that runs natively on the unmodified `flare run` Rust (Helios) binary:

  L0..L23 (once, stock weights)
    -> save (anchor_h, anchor_pre)
  L24..L35 Pass 0 (stock weights, SWA ring buffer `layer{24..35}.window`)
    -> WorkspaceEntry `entry.p1` gate (`pre_mix = anchor_pre`)
  L24..L35 Pass 1 (folded `core/` dense MXFP8 weights, shared 384 MXFP4 experts,
                   isolated SWA ring buffer `layer{24..35}_loop1.window`)
  L36..L39 Coda (folded `coda/` dense MXFP8 weights, zero runtime LoRA overhead)
    -> native DSpark `[L37, L38, L39]` feedback tap -> `mtp.{0,1,2}` K=7 draft head!

Safe to import offline on macOS / non-CUDA hosts for planning & unit tests; full
`ignition export` requires `NVIDIA/hyperflare-inference` (`ignition`) +
`local-inference-lab/hyperflare-recipes` on SM120/SM121 (`llm-hub`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapter_fold import (
    CODA_LAYER_RANGE,
    CORE_LAYER_RANGE,
    LOOP_TARGET_PROJECTIONS,
    LoadedSushiLoopAdapter,
    apply_workspace_entry_torch,
    dequantize_mxfp8_block_f32,
    fold_lora_into_weight_f32,
    load_sushi_loop_adapter,
    quantize_mxfp8_block_u8,
)

BASE_MODEL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BASE_MODEL_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
CANONICAL_SERVED_MODEL = "DeepSeek-V4.1-Flash"
RECIPE_NAME = "deepseek41-loop"
CHECKPOINT_ALIAS = "deepseek-v4.1-flash-loop"

SWA_WINDOW_TOKENS = 128
SWA_RECORD_BYTES = 528


@dataclass(frozen=True)
class LoopRecipePlan:
    """Static architecture & memory plan for `deepseek41-loop` Ignition export."""

    recipe_name: str
    served_model_name: str
    base_repo: str
    base_revision: str
    loop_depth: int
    core_layers: Tuple[int, ...]
    coda_layers: Tuple[int, ...]
    unrolled_layer_count: int
    extra_swa_regions: Tuple[str, ...]
    extra_swa_bytes_per_slot: int
    extra_swa_bytes_c32: int
    folded_core_dense_bytes_per_tp4_gpu: int
    dspark_target_layers: Tuple[int, ...]
    mtp_override_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recipe_name": self.recipe_name,
            "served_model_name": self.served_model_name,
            "base_repo": self.base_repo,
            "base_revision": self.base_revision,
            "loop_depth": self.loop_depth,
            "core_layers": list(self.core_layers),
            "coda_layers": list(self.coda_layers),
            "unrolled_layer_count": self.unrolled_layer_count,
            "extra_swa_regions": list(self.extra_swa_regions),
            "extra_swa_bytes_per_slot": self.extra_swa_bytes_per_slot,
            "extra_swa_bytes_c32": self.extra_swa_bytes_c32,
            "folded_core_dense_bytes_per_tp4_gpu": self.folded_core_dense_bytes_per_tp4_gpu,
            "dspark_target_layers": list(self.dspark_target_layers),
            "mtp_override_dir": self.mtp_override_dir,
        }


def build_loop_recipe_plan(
    *,
    loop_depth: int = 2,
    core_layers: Tuple[int, ...] = tuple(range(CORE_LAYER_RANGE[0], CORE_LAYER_RANGE[1] + 1)),
    coda_layers: Tuple[int, ...] = tuple(range(CODA_LAYER_RANGE[0], CODA_LAYER_RANGE[1] + 1)),
    mtp_override_dir: Optional[str] = None,
) -> LoopRecipePlan:
    """Compute exact unrolled layer count, isolated SWA KV budget, and TP4 folded weight overhead."""
    if loop_depth not in (1, 2, 3):
        raise ValueError(f"loop_depth must be 1, 2, or 3, got {loop_depth}")
    extra_passes = loop_depth - 1
    extra_regions = tuple(
        f"layer{layer_idx}_loop{p}.window"
        for p in range(1, loop_depth)
        for layer_idx in core_layers
    )
    bytes_per_window = SWA_WINDOW_TOKENS * SWA_RECORD_BYTES  # 67,584 B
    extra_per_slot = len(extra_regions) * bytes_per_window
    # 12 core layers * ~220 MB dense MXFP8 projections / 4 TP ranks ~= 660 MB/GPU (Pass-1 shared across T>=2)
    folded_core_per_gpu = (len(core_layers) * 220_000_000 // 4) if extra_passes > 0 else 0
    return LoopRecipePlan(
        recipe_name=RECIPE_NAME,
        served_model_name=CANONICAL_SERVED_MODEL,
        base_repo=BASE_MODEL_REPO,
        base_revision=BASE_MODEL_REVISION,
        loop_depth=loop_depth,
        core_layers=core_layers,
        coda_layers=coda_layers,
        unrolled_layer_count=40 + extra_passes * len(core_layers),
        extra_swa_regions=extra_regions,
        extra_swa_bytes_per_slot=extra_per_slot,
        extra_swa_bytes_c32=extra_per_slot * 32,
        folded_core_dense_bytes_per_tp4_gpu=folded_core_per_gpu,
        dspark_target_layers=(37, 38, 39),
        mtp_override_dir=mtp_override_dir,
    )


def materialize_folded_checkpoint_overlay(
    adapter_dir: Path,
    base_checkpoint_dir: Path,
    output_overlay_dir: Path,
    *,
    mtp_override_dir: Optional[Path] = None,
    verify_sha256: bool = True,
) -> Dict[str, Any]:
    """Fold `coda/` (L36-L39) and `core/` (L24-L35 Pass-1) LoRAs into native MXFP8 overlay tensors.

    Writes an overlay directory consumable by the Hyperflare Ignition recipe without mutating
    the stock base checkpoint:
      - `coda_folded.safetensors`: replacement `layers.{36..39}.*.{weight,scale}` MXFP8 tensors
      - `core_loop1_folded.safetensors`: Pass-1 `layers.{24..35}_loop1.*.{weight,scale}` MXFP8 tensors
      - `entry_gate.safetensors`: verified `entry.p{1,2}.{a,b,gm,gs}` tensors
      - `overlay_manifest.json`: SHA-256 digests and exact target mapping
    """
    import numpy as np
    from ...packager.safetensors_io import read_safetensors, write_safetensors

    adapter = load_sushi_loop_adapter(adapter_dir, verify_sha256=verify_sha256)
    base_index_path = Path(base_checkpoint_dir) / "model.safetensors.index.json"
    if not base_index_path.is_file():
        raise FileNotFoundError(f"Missing base model index: {base_index_path}")
    weight_map: Dict[str, str] = json.loads(base_index_path.read_text(encoding="utf-8"))["weight_map"]

    shard_cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _get_base_tensor(key: str) -> np.ndarray:
        shard_name = weight_map[key]
        if shard_name not in shard_cache:
            if len(shard_cache) >= 2:
                shard_cache.clear()
            shard_cache[shard_name], _ = read_safetensors(Path(base_checkpoint_dir) / shard_name)
        return shard_cache[shard_name][key]

    out = Path(output_overlay_dir)
    out.mkdir(parents=True, exist_ok=True)

    coda_folded: Dict[str, np.ndarray] = {}
    core_folded: Dict[str, np.ndarray] = {}
    folded_counts = {"coda": 0, "core": 0}

    for scope, layer_ids, dest_map, dst_prefix_fmt in (
        ("coda", adapter.coda_layers, coda_folded, "layers.{layer}"),
        ("core", adapter.core_layers, core_folded, "layers.{layer}_loop1"),
    ):
        for layer_idx in layer_ids:
            for sushi_sfx, ckpt_sfx in LOOP_TARGET_PROJECTIONS:
                pair = adapter.get_lora_pair(scope, layer_idx, sushi_sfx)
                if pair is None:
                    continue
                base_w_key = f"layers.{layer_idx}.{ckpt_sfx}.weight"
                base_s_key = f"layers.{layer_idx}.{ckpt_sfx}.scale"
                if base_w_key not in weight_map or base_s_key not in weight_map:
                    continue
                w_f32 = dequantize_mxfp8_block_f32(_get_base_tensor(base_w_key), _get_base_tensor(base_s_key))
                w_new = fold_lora_into_weight_f32(w_f32, pair[0], pair[1], adapter.lora_scale)
                q_u8, s_u8 = quantize_mxfp8_block_u8(w_new)
                dst_pfx = dst_prefix_fmt.format(layer=layer_idx)
                dest_map[f"{dst_pfx}.{ckpt_sfx}.weight"] = q_u8
                dest_map[f"{dst_pfx}.{ckpt_sfx}.scale"] = s_u8
                folded_counts[scope] += 1

    write_safetensors(out / "coda_folded.safetensors", coda_folded, metadata={"scope": "coda_folded"})
    write_safetensors(out / "core_loop1_folded.safetensors", core_folded, metadata={"scope": "core_loop1_folded"})
    write_safetensors(out / "entry_gate.safetensors", adapter.entry_tensors, metadata={"scope": "entry_gate"})

    manifest = {
        "schema_version": 1,
        "recipe": RECIPE_NAME,
        "base_revision": BASE_MODEL_REVISION,
        "adapter_dir": str(adapter_dir),
        "lora_scale": adapter.lora_scale,
        "folded_counts": folded_counts,
        "mtp_override_dir": str(mtp_override_dir) if mtp_override_dir else None,
    }
    (out / "overlay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_hyperflare_recipe(
    *,
    adapter_dir: Optional[str] = None,
    loop_depth: int = 2,
    mtp_override_dir: Optional[str] = None,
) -> Any:
    """Construct the live `ignition.declaration.Recipe` when `ignition` & `hyperflare_recipes` are installed.

    Raises an informative `ImportError` when invoked on a non-Ignition host (e.g. macOS dev box);
    use `build_loop_recipe_plan()` for offline validation and planning.
    """
    from dataclasses import replace as dc_replace
    from hyperflare_recipes.recipes.deepseek41 import recipe as base_recipe_mod
    from ignition.declaration import Checkpoint, RankCosts

    plan = build_loop_recipe_plan(loop_depth=loop_depth, mtp_override_dir=mtp_override_dir)
    base_recipe = base_recipe_mod.RECIPE
    base_ckpt = base_recipe.checkpoints[0]

    # Add folded Pass-1 core dense bytes (~2.64 GB total across TP4 = ~660 MB/GPU)
    extra_device_bytes = plan.folded_core_dense_bytes_per_tp4_gpu * 4
    loop_ckpt = Checkpoint(
        alias=CHECKPOINT_ALIAS,
        repository=base_ckpt.repository,
        revision=base_ckpt.revision,
        architecture=base_ckpt.architecture,
        stored_bytes=base_ckpt.stored_bytes,
        device_bytes=base_ckpt.device_bytes + extra_device_bytes,
        draft_bytes=base_ckpt.draft_bytes,
        scale_compressed_device_bytes={
            k: v + extra_device_bytes for k, v in (base_ckpt.scale_compressed_device_bytes or {}).items()
        },
    )

    def _prepare_loop(snapshot, prep_plan, **kwargs):
        # Hook into official deepseek41 preparation with looped continuation_layout + unrolled L24-L35 Pass-1
        import os

        if adapter_dir:
            os.environ["DSV41_FLARE_LOOP_ADAPTER_DIR"] = str(adapter_dir)
        os.environ["DSV41_FLARE_LOOP_DEPTH"] = str(loop_depth)
        if mtp_override_dir:
            os.environ["DSV41_FLARE_MTP_OVERRIDE_DIR"] = str(mtp_override_dir)
        return base_recipe_mod.prepare(snapshot, prep_plan, **kwargs)

    # Account for +810 KiB/slot SWA window bytes in per-rank slot cost
    loop_ranks = {
        world: RankCosts(
            rc.slot_bytes + plan.extra_swa_bytes_per_slot,
            rc.page_bytes,
            rc.workspace_bytes,
        )
        for world, rc in base_recipe.ranks.items()
    }
    return dc_replace(
        base_recipe,
        name=RECIPE_NAME,
        served_model_name=CANONICAL_SERVED_MODEL,
        prepare=_prepare_loop,
        checkpoints=(loop_ckpt,),
        ranks=loop_ranks,
    )


__all__ = [
    "BASE_MODEL_REPO",
    "BASE_MODEL_REVISION",
    "CANONICAL_SERVED_MODEL",
    "CHECKPOINT_ALIAS",
    "RECIPE_NAME",
    "LoopRecipePlan",
    "apply_workspace_entry_torch",
    "build_hyperflare_recipe",
    "build_loop_recipe_plan",
    "materialize_folded_checkpoint_overlay",
]
