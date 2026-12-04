"""External NVIDIA Hyperflare Ignition recipe for Looped DeepSeek-V4.1-Flash-1017 (T=2).

Integrates directly with upstream `NVIDIA/hyperflare-inference` (`ignition`) and
`local-inference-lab/hyperflare-recipes` (`hyperflare_recipes.recipes.deepseek41`)
so the exported signed runtime core runs natively on the unmodified `flare run`
Rust (Helios) binary with static SM120 CUDA graphs, isolated L24-L35 SWA KV slots,
folded Pass-1 core + coda LoRAs, and native DSpark K=5/K=7 speculative decoding.
"""

from .adapter_fold import (
    CORE_LAYER_RANGE,
    CODA_LAYER_RANGE,
    LOOP_TARGET_PROJECTIONS,
    LoadedSushiLoopAdapter,
    apply_workspace_entry_numpy,
    dequantize_mxfp8_block_f32,
    fold_lora_into_weight_f32,
    load_sushi_loop_adapter,
    quantize_mxfp8_block_u8,
)

__all__ = [
    "CORE_LAYER_RANGE",
    "CODA_LAYER_RANGE",
    "LOOP_TARGET_PROJECTIONS",
    "LoadedSushiLoopAdapter",
    "apply_workspace_entry_numpy",
    "dequantize_mxfp8_block_f32",
    "fold_lora_into_weight_f32",
    "load_sushi_loop_adapter",
    "quantize_mxfp8_block_u8",
]
