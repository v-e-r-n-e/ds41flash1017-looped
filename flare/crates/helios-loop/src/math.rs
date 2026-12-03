//! Reference math primitives for Helios recurrent-depth verification.

/// Round FP32 to IEEE-754 BF16 (round-to-nearest-even), returned as FP32.
#[inline]
pub fn to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    f32::from_bits(bits.wrapping_add(rounding_bias) & 0xFFFF_0000)
}

/// RMSNorm over a single vector of length `d` (computed in FP32).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv_rms * w)
        .collect()
}

/// Zero-initialized 4-stream workspace EntryGate (`entry.safetensors`).
///
/// `anchor` and `h_prev` each have layout `[4][hidden_size]` flattened to `4 * hidden_size`.
/// `h_in[s, d] = anchor[s, d] + rms_norm(h_prev[s], norm_weight[s])[d] * gamma_gate[s, d] (+ step_embed[s, d])`.
pub fn entry_gate_4stream(
    anchor: &[f32],
    h_prev: &[f32],
    norm_weight: &[f32],
    gamma_gate: &[f32],
    step_embed: Option<&[f32]>,
    hidden_size: usize,
    eps: f32,
) -> Vec<f32> {
    let n_streams = 4;
    let total = n_streams * hidden_size;
    assert_eq!(anchor.len(), total);
    assert_eq!(h_prev.len(), total);
    assert_eq!(norm_weight.len(), total);
    assert_eq!(gamma_gate.len(), total);
    if let Some(se) = step_embed {
        assert_eq!(se.len(), total);
    }

    let mut out = vec![0.0_f32; total];
    for s in 0..n_streams {
        let start = s * hidden_size;
        let end = start + hidden_size;
        let normed = rms_norm(&h_prev[start..end], &norm_weight[start..end], eps);
        for d in 0..hidden_size {
            let idx = start + d;
            let mut val = anchor[idx] + normed[d] * gamma_gate[idx];
            if let Some(se) = step_embed {
                val += se[idx];
            }
            out[idx] = val;
        }
    }
    out
}

/// LoopCD-Hidden (arXiv:2610.02185): `h_cd = h_last + omega * (h_last - h_first)`.
pub fn apply_loopcd_hidden(h_first: &[f32], h_last: &[f32], omega: f32) -> Vec<f32> {
    assert_eq!(h_first.len(), h_last.len());
    if omega == 0.0 {
        return h_last.to_vec();
    }
    h_first
        .iter()
        .zip(h_last.iter())
        .map(|(&h1, &hr)| hr + omega * (hr - h1))
        .collect()
}

/// Low-rank adapter delta: `delta(x) = scale * ((x @ A^T) @ B^T)`.
///
/// `a` has shape `[rank, in_dim]`, `b` has shape `[out_dim, rank]`.
pub fn lora_delta(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), in_dim);
    assert_eq!(a.len(), rank * in_dim);
    assert_eq!(b.len(), out_dim * rank);

    let mut mid = vec![0.0_f32; rank];
    for r in 0..rank {
        let mut acc = 0.0_f32;
        let row = &a[r * in_dim..(r + 1) * in_dim];
        for i in 0..in_dim {
            acc += x[i] * row[i];
        }
        mid[r] = acc;
    }

    let mut out = vec![0.0_f32; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0_f32;
        let row = &b[o * rank..(o + 1) * rank];
        for r in 0..rank {
            acc += mid[r] * row[r];
        }
        out[o] = acc * scale;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CodaMode, DS41Topology, LoopAdapterConfig};
    use crate::graph::{compile_static_graph, GraphOpKind};
    use crate::routing::{DepthRouter, RequestHints};
    use crate::swa_kv::{IsolatedSwaSlotTable, PrefixCacheHasher};

    #[test]
    fn test_entry_gate_zero_init_preserves_anchor_exactly() {
        let hidden = 8;
        let anchor: Vec<f32> = (0..32).map(|i| (i as f32) * 0.125 - 1.5).collect();
        let h_prev: Vec<f32> = (0..32).map(|i| ((i * 7) as f32).sin()).collect();
        let norm_w = vec![1.0_f32; 32];
        let gamma_zero = vec![0.0_f32; 32];

        let out = entry_gate_4stream(&anchor, &h_prev, &norm_w, &gamma_zero, None, hidden, 1e-6);
        assert_eq!(out, anchor);
    }

    #[test]
    fn test_loopcd_hidden_exact_formula() {
        let h1 = vec![1.0, -2.0, 0.5, 4.0];
        let h2 = vec![1.5, -1.0, 1.5, 2.0];
        assert_eq!(apply_loopcd_hidden(&h1, &h2, 0.0), h2);
        let cd = apply_loopcd_hidden(&h1, &h2, 0.3);
        let expected = vec![1.65, -0.7, 1.8, 1.4];
        for (a, b) in cd.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }

    #[test]
    fn test_coda_lora_merge_equivalence() {
        let x = vec![0.5, -1.2, 0.7, 2.1];
        let w = vec![
            0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, 0.2, 0.1, -0.3, 0.5,
        ]; // [3, 4]
        let a = vec![0.2, -0.1, 0.4, 0.3, -0.3, 0.5, 0.1, -0.2]; // [2, 4]
        let b = vec![0.6, -0.4, 0.2, 0.7, -0.5, 0.3]; // [3, 2]
        let scale = 1.0_f32;

        // Dual side-branch
        let delta = lora_delta(&x, &a, &b, 4, 3, 2, scale);
        let mut y_dual = vec![0.0_f32; 3];
        for o in 0..3 {
            let base: f32 = (0..4).map(|i| x[i] * w[o * 4 + i]).sum();
            y_dual[o] = base + delta[o];
        }

        // Merged W' = W + scale * (B @ A)
        let mut w_merged = w.clone();
        for o in 0..3 {
            for i in 0..4 {
                let dw: f32 = (0..2).map(|r| b[o * 2 + r] * a[r * 4 + i]).sum::<f32>() * scale;
                w_merged[o * 4 + i] += dw;
            }
        }
        let mut y_merged = vec![0.0_f32; 3];
        for o in 0..3 {
            y_merged[o] = (0..4).map(|i| x[i] * w_merged[o * 4 + i]).sum();
        }
        for (yd, ym) in y_dual.iter().zip(y_merged.iter()) {
            assert!((yd - ym).abs() < 1e-6, "dual={yd}, merged={ym}");
        }
    }

    #[test]
    fn test_static_cuda_graph_unroll_counts() {
        let topo = DS41Topology::default();
        let adapter = LoopAdapterConfig::default();
        let ladder = [1, 2, 4, 8, 16, 32];

        let g1 = compile_static_graph(&topo, &adapter, 1, &ladder).unwrap();
        assert_eq!(g1.total_layers_executed, 40);
        assert!(g1.bit_exact_stock);
        assert!(!g1.ops.iter().any(|op| matches!(op, GraphOpKind::EntryGate { .. })));

        let g2 = compile_static_graph(&topo, &adapter, 2, &ladder).unwrap();
        assert_eq!(g2.total_layers_executed, 52);
        assert_eq!(g2.core_swa_slots_required, 2);
        assert!(!g2.bit_exact_stock);

        let g3 = compile_static_graph(&topo, &adapter, 3, &ladder).unwrap();
        assert_eq!(g3.total_layers_executed, 64);
        assert_eq!(g3.core_swa_slots_required, 3);
    }

    #[test]
    fn test_swa_slot_isolation_and_prefix_namespacing() {
        let topo = DS41Topology::default();
        let mut table = IsolatedSwaSlotTable::new(topo, 3, 4).unwrap();
        assert_eq!(table.allocated_slot_count(), 3 + 12 * 3 + 4);

        table.record_encoder_write(0, 5).unwrap();
        table.freeze_encoder_kv();
        assert!(table.record_encoder_write(0, 1).is_err());

        // Write 140 tokens into pass 0 and pass 1 of L24 with distinct values
        for t in 0..140 {
            table
                .slot_mut(24, 0)
                .unwrap()
                .push(&[t as f32, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]);
            table
                .slot_mut(24, 1)
                .unwrap()
                .push(&[t as f32 + 1000.0, 0.0, 0.0, 0.0], &[2.0, 0.0, 0.0, 0.0]);
        }
        let w0 = table.slot(24, 0).unwrap().active_window();
        let w1 = table.slot(24, 1).unwrap().active_window();
        assert_eq!(w0.len(), 128);
        assert_eq!(w1.len(), 128);
        assert_eq!(w0[0].0, 12);
        assert_eq!(w0[127].0, 139);
        assert_eq!(w0[127].1[0], 139.0);
        assert_eq!(w1[127].1[0], 1139.0);

        let hasher = PrefixCacheHasher::new("1a828e726b79adef9a686afd66a588567e20d96c");
        let toks = [1u32, 2, 3, 4, 5];
        let enc1 = hasher.encoder_block_key(&toks, 0);
        let enc2 = hasher.encoder_block_key(&toks, 0);
        assert_eq!(enc1, enc2);

        let swa_t1_a = hasher.core_swa_block_key(&toks, 1, "r5a-000300", 0.0, 0);
        let swa_t1_b = hasher.core_swa_block_key(&toks, 1, "tier2-r64", 0.3, 0);
        assert_eq!(swa_t1_a, swa_t1_b); // T=1 canonicalizes to stock!

        let swa_t2_a = hasher.core_swa_block_key(&toks, 2, "r5a-000300", 0.0, 0);
        let swa_t2_b = hasher.core_swa_block_key(&toks, 2, "tier2-r64", 0.0, 0);
        let swa_t3_a = hasher.core_swa_block_key(&toks, 3, "r5a-000300", 0.0, 0);
        assert_ne!(swa_t1_a, swa_t2_a);
        assert_ne!(swa_t2_a, swa_t2_b);
        assert_ne!(swa_t2_a, swa_t3_a);
    }

    #[test]
    fn test_depth_router_precedence() {
        let router = DepthRouter::default();
        // Default DeepSeek-V4.1-Flash -> T=1 (zero overhead for low-latency / non-thinking traffic)
        let d_default = router
            .route(&RequestHints {
                model: Some("DeepSeek-V4.1-Flash".into()),
                extra_loop_depth: None,
                reasoning_effort: None,
                enable_thinking: Some(false),
                loopcd_omega_override: None,
            })
            .unwrap();
        assert_eq!(d_default.loop_depth, 1);
        assert_eq!(d_default.served_model, "DeepSeek-V4.1-Flash");
        assert_eq!(d_default.enable_thinking, Some(false));

        // Alias DeepSeek-V4.1-Flash-Loop -> T=2
        let d_alias = router
            .route(&RequestHints {
                model: Some("DeepSeek-V4.1-Flash-Loop".into()),
                extra_loop_depth: None,
                reasoning_effort: Some("low".into()),
                enable_thinking: Some(true),
                loopcd_omega_override: None,
            })
            .unwrap();
        assert_eq!(d_alias.loop_depth, 2);
        assert_eq!(d_alias.served_model, "DeepSeek-V4.1-Flash");

        // Explicit extra_body.loop_depth overrides alias
        let d_override = router
            .route(&RequestHints {
                model: Some("DeepSeek-V4.1-Flash-Loop".into()),
                extra_loop_depth: Some(3),
                reasoning_effort: None,
                enable_thinking: Some(true),
                loopcd_omega_override: Some(0.3),
            })
            .unwrap();
        assert_eq!(d_override.loop_depth, 3);
        assert!((d_override.loopcd_omega - 0.3).abs() < 1e-6);

        // Merged coda rejects T=1
        let merged_router = DepthRouter {
            default_depth: 2,
            coda_mode: CodaMode::Merge,
            ..DepthRouter::default()
        };
        assert!(merged_router
            .route(&RequestHints {
                model: Some("DeepSeek-V4.1-Flash".into()),
                extra_loop_depth: Some(1),
                reasoning_effort: None,
                enable_thinking: None,
                loopcd_omega_override: None,
            })
            .is_err());
    }
}
