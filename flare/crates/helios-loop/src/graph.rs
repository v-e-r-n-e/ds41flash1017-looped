//! Static CUDA graph unrolling compiler for Helios (`T=1`, `T=2`, parameterized `T=3`).

use crate::config::{CodaMode, DS41Topology, LoopAdapterConfig};

#[derive(Debug, Clone, PartialEq)]
pub enum GraphOpKind {
    EncoderLayer { layer: usize },
    PreludeLayer { layer: usize },
    AnchorCapture { after_layer: usize },
    EntryGate { pass_idx: usize },
    CoreLayer {
        layer: usize,
        pass_idx: usize,
        swa_slot: usize,
        apply_core_lora: bool,
        apply_router_bias: bool,
    },
    LoopCdHidden { omega: f32 },
    CodaLayer {
        layer: usize,
        apply_coda_lora: bool,
    },
    LmHead,
    DSparkMtpDraft { draft_tokens: usize, distilled: bool },
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticCudaGraphPlan {
    pub graph_id: String,
    pub loop_depth: usize,
    pub total_layers_executed: usize,
    pub core_swa_slots_required: usize,
    pub bit_exact_stock: bool,
    pub batch_ladder: Vec<usize>,
    pub ops: Vec<GraphOpKind>,
}

pub fn compile_static_graph(
    topo: &DS41Topology,
    adapter: &LoopAdapterConfig,
    loop_depth: usize,
    batch_ladder: &[usize],
) -> Result<StaticCudaGraphPlan, String> {
    topo.validate()?;
    adapter.validate()?;
    if loop_depth < 1 || loop_depth > adapter.max_loop_depth {
        return Err(format!(
            "loop_depth {loop_depth} outside [1, {}]",
            adapter.max_loop_depth
        ));
    }
    if loop_depth == 1 && adapter.coda_mode == CodaMode::Merge {
        return Err("Bit-exact T=1 graph unavailable when coda_mode=merge".into());
    }

    let mut ops = Vec::new();
    let mut layer_count = 0usize;

    for layer in topo.encoder_start..=topo.encoder_end {
        ops.push(GraphOpKind::EncoderLayer { layer });
        layer_count += 1;
    }
    for layer in topo.prelude_start..=topo.prelude_end {
        ops.push(GraphOpKind::PreludeLayer { layer });
        layer_count += 1;
    }
    if loop_depth > 1 {
        ops.push(GraphOpKind::AnchorCapture {
            after_layer: topo.prelude_end,
        });
    }
    for pass_idx in 0..loop_depth {
        if pass_idx >= 1 {
            ops.push(GraphOpKind::EntryGate { pass_idx });
        }
        for layer in topo.core_start..=topo.core_end {
            ops.push(GraphOpKind::CoreLayer {
                layer,
                pass_idx,
                swa_slot: pass_idx,
                apply_core_lora: pass_idx >= 1,
                apply_router_bias: pass_idx >= 1 && adapter.pass_conditioned_router,
            });
            layer_count += 1;
        }
    }
    if loop_depth > 1 {
        ops.push(GraphOpKind::LoopCdHidden {
            omega: adapter.loopcd_omega,
        });
    }
    let use_coda_lora = loop_depth > 1 && adapter.coda_mode == CodaMode::Dual;
    for layer in topo.coda_start..=topo.coda_end {
        ops.push(GraphOpKind::CodaLayer {
            layer,
            apply_coda_lora: use_coda_lora,
        });
        layer_count += 1;
    }
    ops.push(GraphOpKind::LmHead);
    ops.push(GraphOpKind::DSparkMtpDraft {
        draft_tokens: topo.mtp_draft_tokens,
        distilled: adapter.dspark_mtp_distilled && loop_depth > 1,
    });

    Ok(StaticCudaGraphPlan {
        graph_id: format!("ds41_loop_t{loop_depth}"),
        loop_depth,
        total_layers_executed: layer_count,
        core_swa_slots_required: loop_depth,
        bit_exact_stock: loop_depth == 1,
        batch_ladder: batch_ladder.to_vec(),
        ops,
    })
}
