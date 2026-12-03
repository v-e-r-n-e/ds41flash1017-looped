"""Static CUDA graph unrolling specification for NVIDIA Flare (Ignition -> Helios).

Compiles deterministic, branch-free execution graphs for:
- T=1: 40 layers (bit-exact stock L0-L39, zero loop overhead)
- T=2: 52 layers (L0-L23 -> Anchor -> L24-L35[slot 0] -> EntryGate -> L24-L35[slot 1 + Core LoRA]
                  -> LoopCD-Hidden -> L36-L39[+ Coda LoRA] -> LM Head + DSpark K=7 MTP)
- T=3: 64 layers (parameterized Tier 2 3-pass unroll with per-pass SWA slots 0, 1, 2)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import DS41ModelConfig, LoopAdapterConfig


DEFAULT_BATCH_LADDER: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class GraphOp:
    """Single static kernel node inside a captured Flare CUDA graph."""

    op_index: int
    op_kind: str  # "encoder_layer", "prelude_layer", "anchor_capture", "core_layer",
    # "entry_gate", "loopcd_hidden", "coda_layer", "lm_head", "dspark_mtp_draft"
    layer_idx: Optional[int] = None
    pass_idx: int = 0
    kv_pool: Optional[str] = None  # "shared_encoder" or "swa_ring"
    swa_slot: Optional[int] = None
    apply_core_lora: bool = False
    apply_coda_lora: bool = False
    apply_router_bias: bool = False
    loopcd_omega: float = 0.0
    notes: str = ""


@dataclass(frozen=True)
class StaticCudaGraphSpec:
    """Static unrolled CUDA graph descriptor exported by Ignition and replayed by Helios."""

    graph_id: str
    loop_depth: int
    total_transformer_layers_executed: int
    swa_slots_required_for_core: int
    coda_mode: str
    loopcd_omega: float
    batch_ladder: List[int]
    uses_dspark_mtp: bool
    bit_exact_stock: bool
    ops: List[GraphOp] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "loop_depth": self.loop_depth,
            "total_transformer_layers_executed": self.total_transformer_layers_executed,
            "swa_slots_required_for_core": self.swa_slots_required_for_core,
            "coda_mode": self.coda_mode,
            "loopcd_omega": self.loopcd_omega,
            "batch_ladder": list(self.batch_ladder),
            "uses_dspark_mtp": self.uses_dspark_mtp,
            "bit_exact_stock": self.bit_exact_stock,
            "ops": [asdict(op) for op in self.ops],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"


def compile_unrolled_graph(
    model_cfg: DS41ModelConfig,
    adapter_cfg: LoopAdapterConfig,
    loop_depth: int,
    batch_ladder: Sequence[int] = DEFAULT_BATCH_LADDER,
    include_dspark_mtp: bool = True,
) -> StaticCudaGraphSpec:
    """Compile a static, branch-free CUDA graph plan for depth `loop_depth`."""
    model_cfg.validate()
    adapter_cfg.validate()
    if not (1 <= loop_depth <= adapter_cfg.max_loop_depth):
        raise ValueError(
            f"loop_depth={loop_depth} out of [1, {adapter_cfg.max_loop_depth}]"
        )
    if loop_depth == 1 and adapter_cfg.coda_mode == "merge":
        raise ValueError("Cannot compile bit-exact T=1 stock graph when coda_mode='merge'")

    ops: List[GraphOp] = []
    idx = 0

    def emit(
        op_kind: str,
        layer_idx: Optional[int] = None,
        pass_idx: int = 0,
        kv_pool: Optional[str] = None,
        swa_slot: Optional[int] = None,
        apply_core_lora: bool = False,
        apply_coda_lora: bool = False,
        apply_router_bias: bool = False,
        loopcd_omega: float = 0.0,
        notes: str = "",
    ) -> None:
        nonlocal idx
        ops.append(
            GraphOp(
                op_index=idx,
                op_kind=op_kind,
                layer_idx=layer_idx,
                pass_idx=pass_idx,
                kv_pool=kv_pool,
                swa_slot=swa_slot,
                apply_core_lora=apply_core_lora,
                apply_coda_lora=apply_coda_lora,
                apply_router_bias=apply_router_bias,
                loopcd_omega=loopcd_omega,
                notes=notes,
            )
        )
        idx += 1

    # 1. Frozen shared-KV encoder L0-L20 (executed once; untouched across passes)
    for layer in model_cfg.encoder_layers:
        emit(
            "encoder_layer",
            layer_idx=layer,
            pass_idx=0,
            kv_pool="shared_encoder",
            notes="shared-KV causal encoder",
        )

    # 2. Consumer prelude L21-L23 (executed once; 128-token SWA ring)
    for layer in model_cfg.prelude_layers:
        emit(
            "prelude_layer",
            layer_idx=layer,
            pass_idx=0,
            kv_pool="swa_ring",
            swa_slot=0,
            notes="4-stream mHC consumer prelude",
        )

    # 3. Capture 4-stream HyperConnection anchor `a` if looping (T > 1)
    if loop_depth > 1:
        emit(
            "anchor_capture",
            layer_idx=model_cfg.prelude_end_layer,
            pass_idx=0,
            notes="snapshot immutable 4-stream mHC anchor a in static device buffer",
        )

    # 4. Unrolled Core L24-L35 across passes p = 0 .. loop_depth - 1
    for p in range(loop_depth):
        if p >= 1:
            emit(
                "entry_gate",
                layer_idx=model_cfg.core_start_layer,
                pass_idx=p,
                notes="zero-init workspace EntryGate(a, h_prev, pass_idx)",
            )
        for layer in model_cfg.core_layers:
            emit(
                "core_layer",
                layer_idx=layer,
                pass_idx=p,
                kv_pool="swa_ring",
                swa_slot=p,
                apply_core_lora=(p >= 1),
                apply_router_bias=(p >= 1 and adapter_cfg.pass_conditioned_router),
                notes=f"core pass {p} on isolated SWA slot {p}",
            )

    # 5. Optional LoopCD-Hidden guidance before Coda readout (only for T > 1)
    if loop_depth > 1:
        emit(
            "loopcd_hidden",
            layer_idx=model_cfg.core_end_layer,
            pass_idx=loop_depth - 1,
            loopcd_omega=adapter_cfg.loopcd_omega,
            notes="h_cd = h_last + omega * (h_last - h_first)",
        )

    # 6. Coda readout L36-L39
    use_coda_side_branch = loop_depth > 1 and adapter_cfg.coda_mode == "dual"
    for layer in model_cfg.coda_layers:
        emit(
            "coda_layer",
            layer_idx=layer,
            pass_idx=0,
            kv_pool="swa_ring",
            swa_slot=0,
            apply_coda_lora=use_coda_side_branch,
            notes=(
                "coda base + side-branch LoRA"
                if use_coda_side_branch
                else ("coda merged weights" if loop_depth > 1 else "stock coda base only")
            ),
        )

    # 7. Frozen LM Head + DSpark K=7 MTP draft head
    emit("lm_head", notes="4-stream collapse + final RMSNorm + frozen LM head")
    if include_dspark_mtp:
        emit(
            "dspark_mtp_draft",
            notes=(
                f"DSpark K={model_cfg.mtp_draft_tokens} MTP draft head "
                + ("(distilled for looped logits)" if adapter_cfg.dspark_mtp_distilled else "(stock)")
            ),
        )

    transformer_layers_executed = (
        len(model_cfg.encoder_layers)
        + len(model_cfg.prelude_layers)
        + loop_depth * len(model_cfg.core_layers)
        + len(model_cfg.coda_layers)
    )
    return StaticCudaGraphSpec(
        graph_id=f"ds41_loop_t{loop_depth}",
        loop_depth=loop_depth,
        total_transformer_layers_executed=transformer_layers_executed,
        swa_slots_required_for_core=loop_depth,
        coda_mode=adapter_cfg.coda_mode,
        loopcd_omega=0.0 if loop_depth == 1 else adapter_cfg.loopcd_omega,
        batch_ladder=[int(b) for b in batch_ladder],
        uses_dspark_mtp=include_dspark_mtp,
        bit_exact_stock=(loop_depth == 1),
        ops=ops,
    )
