"""Ignition recipe hook for capturing static T=1 / T=2 / T=3 SM120 CUDA graphs.

Plugs into `NVIDIA/flare-local-inference` (`ignition/recipes/` and
`ignition/preparation/runtime_package.py`) during offline container build ("the kitchen").
Can run in dry-run / planning mode on CPU (no CUDA/PyTorch required) or full SM120 capture
mode inside the Flare Ignition build container.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from ..reference.config import DS41ModelConfig, LoopAdapterConfig
from ..reference.cuda_graph import (
    DEFAULT_BATCH_LADDER,
    StaticCudaGraphSpec,
    compile_unrolled_graph,
)
from ..reference.swa_kv import SwaSlotAllocation


@dataclass(frozen=True)
class IgnitionCapturePlan:
    """Complete SM120 Ignition preparation plan for DeepSeek-V4.1-Flash-1017 Looped."""

    target_arch: str
    tp_size: int
    kv_cache_dtype: str
    graphs: Dict[int, StaticCudaGraphSpec]
    swa_memory_budget: SwaSlotAllocation
    static_device_buffers_bytes: int

    def summary(self) -> Dict[str, object]:
        return {
            "target_arch": self.target_arch,
            "tp_size": self.tp_size,
            "kv_cache_dtype": self.kv_cache_dtype,
            "captured_depths": sorted(self.graphs.keys()),
            "layers_per_depth": {
                t: spec.total_transformer_layers_executed for t, spec in sorted(self.graphs.items())
            },
            "batch_ladder": list(next(iter(self.graphs.values())).batch_ladder),
            "extra_swa_kv_mib_at_c32": round(self.swa_memory_budget.extra_mib_total, 2),
            "extra_swa_fraction_of_54_2_gib_pool": round(
                self.swa_memory_budget.fraction_of_gpu_pool(54.2), 6
            ),
            "static_workspace_buffers_mib": round(
                self.static_device_buffers_bytes / float(1024 * 1024), 2
            ),
        }


def build_ignition_capture_plan(
    model_cfg: DS41ModelConfig,
    adapter_cfg: LoopAdapterConfig,
    batch_ladder: Sequence[int] = DEFAULT_BATCH_LADDER,
    max_concurrency: int = 32,
    tp_size: int = 4,
    target_arch: str = "sm_120",
    kv_cache_dtype: str = "fp8_e4m3",
) -> IgnitionCapturePlan:
    """Build deterministic Ignition CUDA graph capture & VRAM allocation plan."""
    model_cfg.validate()
    adapter_cfg.validate()
    depths = (
        list(range(1, adapter_cfg.max_loop_depth + 1))
        if adapter_cfg.coda_mode == "dual"
        else list(range(2, adapter_cfg.max_loop_depth + 1))
    )
    graphs = {
        t: compile_unrolled_graph(
            model_cfg,
            adapter_cfg,
            loop_depth=t,
            batch_ladder=batch_ladder,
        )
        for t in depths
    }

    # On DeepSeek-V4.1-Flash MLA/SWA, KV heads per TP rank or total compressed KV:
    # Conservative upper bound: 8 KV heads (MLA latent / GQA equivalent) at FP8 (1 byte/elem).
    kv_bytes = 1 if "fp8" in kv_cache_dtype.lower() else 2
    swa_alloc = SwaSlotAllocation(
        core_layers=len(model_cfg.core_layers),
        max_depth=adapter_cfg.max_loop_depth,
        swa_window=model_cfg.swa_window,
        max_concurrency=max_concurrency,
        num_kv_heads=model_cfg.num_heads // tp_size,
        head_dim=model_cfg.head_dim,
        kv_bytes_per_elem=kv_bytes,
    )

    # Static device buffers per TP rank for anchor `a` and `h_pass0_out` (for LoopCD-Hidden):
    # 2 buffers * max_batch * 4 streams * hidden_size * 2 bytes (BF16)
    max_batch = max(batch_ladder)
    static_buf_bytes = 2 * max_batch * model_cfg.n_streams * model_cfg.hidden_size * 2

    return IgnitionCapturePlan(
        target_arch=target_arch,
        tp_size=tp_size,
        kv_cache_dtype=kv_cache_dtype,
        graphs=graphs,
        swa_memory_budget=swa_alloc,
        static_device_buffers_bytes=static_buf_bytes,
    )
