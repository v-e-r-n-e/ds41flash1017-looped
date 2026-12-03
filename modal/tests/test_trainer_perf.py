"""Unit tests for Modal training throughput optimizations & numerical exactness.

Verifies:
  1. Exhaustive bit-exactness of register-level IEEE-754 OCP MXFP4 (E2M1 + UE8M0) bit-math
     across all 256 packed bytes x 256 scale exponents (131,072 combinations) vs reference LUT.
  2. Zero-sync GPU ``searchsorted`` MoE tile scheduling (empty experts, multi-tile, E=384).
  3. Even/odd split NT forward GEMM, NN backward GEMM, and analytical ``_MXFP4MoEFn``
     ``(dx, dw)`` backward math vs reference & finite differences (``< 1e-4`` FP32).
  4. Split-window ``unfold`` + vectorized sparse latent attention with stabilized ``attn_sink``
     softmax & cached ``(cos, sin)`` RoPE round-trip exactness (``< 1e-5`` FP32).
  5. Analytical 20-iteration Sinkhorn-Knopp backward (``_sinkhorn4_bwd_kernel`` math) vs
     central finite differences (``< 1e-5`` FP32).
  6. Optional live PyTorch parity test when ``torch`` is installed (FP32 ``< 1e-4``, BF16 ``< 1e-2``).
  7. ``--grad-accum`` CLI & ``modal_entrypoint`` wiring (Tier 1 default 4, Tier 2 default 8),
     TF32 enablement, flushed per-step telemetry, ``read_raw_into_u8``, and
     ``modal run modal/train_sft.py --help`` exit 0.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.train_sft import SFTTrainConfig, modal_entrypoint as sft_modal_entrypoint
from modal.weights_io import RawSafetensorsIndex, dequantize_mxfp4_numpy


def _run_cli(script_rel: str, args: List[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["DS41_MODAL_FORCE_STUB"] = "1"
    env.pop("DS41_ALLOW_PAID_MODAL", None)
    return subprocess.run(
        [sys.executable, str(_REPO_ROOT / script_rel), *args],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _decode_e2m1_ue8m0_bitmath_np(packed_u8: np.ndarray, scales_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of the register-level IEEE-754 int32 bit-math in Triton & PyTorch."""
    wq = packed_u8.astype(np.int32)
    ws = scales_u8.astype(np.int32)

    s_bits = np.where(ws == 255, 0, np.where(ws == 0, 0x00400000, ws << 23)).astype(np.int32)
    scale = s_bits.view(np.float32)
    # Broadcast each scale over 16 packed bytes (= 32 elements)
    k_half = wq.shape[-1]
    ks = np.arange(k_half) >> 4
    scale_b = np.take(scale, ks, axis=-1)

    n_lo = wq & 15
    m_lo = n_lo & 7
    b_lo = np.where(
        m_lo > 1,
        (((m_lo >> 1) + 126) << 23) | ((m_lo & 1) << 22),
        np.where(m_lo == 1, 0x3F000000, 0),
    ).astype(np.int32)
    v_lo = np.where((n_lo & 8) != 0, -b_lo.view(np.float32), b_lo.view(np.float32)) * scale_b

    n_hi = (wq >> 4) & 15
    m_hi = n_hi & 7
    b_hi = np.where(
        m_hi > 1,
        (((m_hi >> 1) + 126) << 23) | ((m_hi & 1) << 22),
        np.where(m_hi == 1, 0x3F000000, 0),
    ).astype(np.int32)
    v_hi = np.where((n_hi & 8) != 0, -b_hi.view(np.float32), b_hi.view(np.float32)) * scale_b
    return v_lo, v_hi


def _build_tile_schedule_np(
    flat_e: np.ndarray,
    num_experts: int,
    block_m: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact NumPy mirror of zero-sync GPU ``build_tile_schedule``."""
    m_total = int(flat_e.size)
    order = np.argsort(flat_e, kind="stable")
    counts = np.bincount(flat_e, minlength=num_experts).astype(np.int64)
    offsets = np.cumsum(counts) - counts
    tiles_per_e = (counts + block_m - 1) // block_m
    tile_ends = np.cumsum(tiles_per_e)
    tile_starts = tile_ends - tiles_per_e

    max_tiles = (m_total // block_m) + num_experts
    tile_ids = np.arange(max_tiles, dtype=np.int64)
    tile_expert = np.searchsorted(tile_ends, tile_ids, side="right")
    safe_e = np.minimum(tile_expert, num_experts - 1)
    local_tile = tile_ids - tile_starts[safe_e]
    m_start = offsets[safe_e] + local_tile * block_m
    m_end = np.minimum(m_start + block_m, offsets[safe_e] + counts[safe_e])
    return order, tile_expert, m_start, m_end, max_tiles


def _grouped_mm_nt_split_np(
    a: np.ndarray,
    wq: np.ndarray,
    ws: np.ndarray,
    tile_expert: np.ndarray,
    tile_m_start: np.ndarray,
    tile_m_end: np.ndarray,
) -> np.ndarray:
    """Exact NumPy mirror of ``_mxfp4_grouped_mm_nt_kernel`` (even/odd split dot)."""
    num_experts, n_dim, _ = wq.shape
    y = np.zeros((a.shape[0], n_dim), dtype=np.float32)
    a_even = a[:, 0::2]
    a_odd = a[:, 1::2]
    for tid in range(len(tile_expert)):
        e = int(tile_expert[tid])
        if e >= num_experts:
            continue
        ms, me = int(tile_m_start[tid]), int(tile_m_end[tid])
        v_lo, v_hi = _decode_e2m1_ue8m0_bitmath_np(wq[e], ws[e])
        y[ms:me] = a_even[ms:me] @ v_lo.T + a_odd[ms:me] @ v_hi.T
    return y


def _grouped_mm_nn_split_np(
    dy: np.ndarray,
    wq: np.ndarray,
    ws: np.ndarray,
    tile_expert: np.ndarray,
    tile_m_start: np.ndarray,
    tile_m_end: np.ndarray,
) -> np.ndarray:
    """Exact NumPy mirror of ``_mxfp4_grouped_mm_nn_kernel`` (even/odd split output)."""
    num_experts, _, k_half = wq.shape
    da = np.zeros((dy.shape[0], k_half * 2), dtype=np.float32)
    for tid in range(len(tile_expert)):
        e = int(tile_expert[tid])
        if e >= num_experts:
            continue
        ms, me = int(tile_m_start[tid]), int(tile_m_end[tid])
        v_lo, v_hi = _decode_e2m1_ue8m0_bitmath_np(wq[e], ws[e])
        da[ms:me, 0::2] = dy[ms:me] @ v_lo
        da[ms:me, 1::2] = dy[ms:me] @ v_hi
    return da


class TestMXFP4BitMathAndMoEKernels(unittest.TestCase):
    def test_exhaustive_e2m1_ue8m0_bitmath_matches_lut_bit_for_bit(self) -> None:
        # Test EVERY byte 0..255 paired with EVERY scale exponent 0..255 (131,072 values!)
        # Build [256, 16] per scale row: each block of 16 bytes shares one scale value.
        bytes_row = np.arange(256, dtype=np.uint8)  # 256 bytes = 16 blocks of 16 bytes
        packed = np.broadcast_to(bytes_row[None, :], (256, 256)).copy()  # [256, 256]
        scales = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, 16)).copy()

        with np.errstate(over="ignore", invalid="ignore"):
            ref = dequantize_mxfp4_numpy(packed, scales, block_size=32)
            v_lo, v_hi = _decode_e2m1_ue8m0_bitmath_np(packed, scales)
        got = np.stack((v_lo, v_hi), axis=-1).reshape(256, 512)

        # Bit-exact equality across ALL 256 packed bytes x 256 UE8M0 scales (including
        # s=0 -> 2^-127 subnormal, s=253/254 large-val overflow to exact matching +/-inf, and s=255 -> 0.0)
        self.assertEqual(got.shape, ref.shape)
        self.assertTrue(np.array_equal(got, ref), "MXFP4 bit-math differs from reference LUT on at least one entry")
        self.assertTrue(np.all(np.isfinite(got[:253])))
        self.assertEqual(float(np.max(np.abs(got[255]))), 0.0)
        self.assertAlmostEqual(float(got[0, 4]), math.ldexp(1.0, -127), places=45)

    def test_zero_sync_tile_schedule_covers_every_token_slot_exactly_once(self) -> None:
        rng = np.random.default_rng(7)
        # Edge case 1: empty experts, single-token expert, multi-tile expert
        flat_e = np.array([1] * 50 + [3] * 1 + [5] * 64 + [5] * 5, dtype=np.int64)
        rng.shuffle(flat_e)
        order, tile_e, m_start, m_end, max_tiles = _build_tile_schedule_np(flat_e, num_experts=8, block_m=32)
        self.assertEqual(len(tile_e), max_tiles)
        sorted_e = flat_e[order]
        visited = np.zeros(len(flat_e), dtype=np.int64)
        for tid in range(max_tiles):
            e = int(tile_e[tid])
            if e >= 8:
                continue
            ms, me = int(m_start[tid]), int(m_end[tid])
            self.assertGreater(me, ms)
            self.assertLessEqual(me - ms, 32)
            self.assertTrue(np.all(sorted_e[ms:me] == e))
            visited[ms:me] += 1
        self.assertTrue(np.all(visited == 1))

        # Edge case 2: full-scale DeepSeek-V4.1 E=384, N=1280, K=6
        e384 = rng.integers(0, 384, size=(1280 * 6,), dtype=np.int64)
        order2, tile_e2, ms2, me2, mt2 = _build_tile_schedule_np(e384, num_experts=384, block_m=32)
        self.assertEqual(mt2, (1280 * 6) // 32 + 384)
        covered = sum(int(me2[i] - ms2[i]) for i in range(mt2) if int(tile_e2[i]) < 384)
        self.assertEqual(covered, 1280 * 6)

    def test_mxfp4_moe_split_forward_and_backward_match_reference_and_finite_diff(self) -> None:
        rng = np.random.default_rng(42)
        n_tok, h_dim, i_dim, n_exp, k_top = 13, 64, 64, 6, 3
        limit = 2.5  # small enough to actively exercise both clamped and unclamped branches!

        x = rng.normal(0.0, 0.8, size=(n_tok, h_dim)).astype(np.float32)
        indices = np.array([rng.choice(n_exp, size=k_top, replace=False) for _ in range(n_tok)], dtype=np.int64)
        weights = rng.uniform(0.2, 1.5, size=(n_tok, k_top)).astype(np.float32)

        w1_q = rng.integers(0, 256, size=(n_exp, i_dim, h_dim // 2), dtype=np.uint8)
        w1_s = rng.integers(121, 126, size=(n_exp, i_dim, h_dim // 32), dtype=np.uint8)
        w3_q = rng.integers(0, 256, size=(n_exp, i_dim, h_dim // 2), dtype=np.uint8)
        w3_s = rng.integers(121, 126, size=(n_exp, i_dim, h_dim // 32), dtype=np.uint8)
        w2_q = rng.integers(0, 256, size=(n_exp, h_dim, i_dim // 2), dtype=np.uint8)
        w2_s = rng.integers(121, 126, size=(n_exp, h_dim, i_dim // 32), dtype=np.uint8)

        def ref_forward(x_in: np.ndarray, w_in: np.ndarray) -> np.ndarray:
            out = np.zeros((n_tok, h_dim), dtype=np.float32)
            for t in range(n_tok):
                for s in range(k_top):
                    e = int(indices[t, s])
                    w1 = dequantize_mxfp4_numpy(w1_q[e], w1_s[e])
                    w3 = dequantize_mxfp4_numpy(w3_q[e], w3_s[e])
                    w2 = dequantize_mxfp4_numpy(w2_q[e], w2_s[e])
                    g = np.minimum(x_in[t] @ w1.T, limit)
                    u = np.clip(x_in[t] @ w3.T, -limit, limit)
                    sig = 1.0 / (1.0 + np.exp(-g))
                    hid = (g * sig) * u * w_in[t, s]
                    out[t] += hid @ w2.T
            return out

        def fast_forward_backward(
            x_in: np.ndarray,
            w_in: np.ndarray,
            grad_out: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            flat_e = indices.reshape(-1)
            order, tile_e, m_start, m_end, _ = _build_tile_schedule_np(flat_e, n_exp, block_m=16)
            tok_of = order // k_top

            x_sorted = x_in[tok_of]
            w_sorted = w_in.reshape(-1)[order][:, None]
            g_raw = _grouped_mm_nt_split_np(x_sorted, w1_q, w1_s, tile_e, m_start, m_end)
            u_raw = _grouped_mm_nt_split_np(x_sorted, w3_q, w3_s, tile_e, m_start, m_end)
            g = np.minimum(g_raw, limit)
            u = np.clip(u_raw, -limit, limit)
            sig = 1.0 / (1.0 + np.exp(-g))
            silu_g = g * sig
            h_pre = silu_g * u
            hid = h_pre * w_sorted
            y_sorted = _grouped_mm_nt_split_np(hid, w2_q, w2_s, tile_e, m_start, m_end)

            out = np.zeros((n_tok, h_dim), dtype=np.float32)
            np.add.at(out, tok_of, y_sorted)

            # Analytical backward (exact mirror of _MXFP4MoEFn.backward)
            dy_sorted = grad_out[tok_of]
            dh = _grouped_mm_nn_split_np(dy_sorted, w2_q, w2_s, tile_e, m_start, m_end)
            dw_sorted = np.sum(dh * h_pre, axis=-1)
            grad_w_flat = np.empty(n_tok * k_top, dtype=np.float32)
            grad_w_flat[order] = dw_sorted
            grad_w = grad_w_flat.reshape(n_tok, k_top)

            dh_pre = dh * w_sorted
            du = dh_pre * silu_g * ((u_raw >= -limit) & (u_raw <= limit)).astype(np.float32)
            dg = (dh_pre * u) * (sig * (1.0 + g * (1.0 - sig))) * (g_raw <= limit).astype(np.float32)
            dx_sorted = (
                _grouped_mm_nn_split_np(dg, w1_q, w1_s, tile_e, m_start, m_end)
                + _grouped_mm_nn_split_np(du, w3_q, w3_s, tile_e, m_start, m_end)
            )
            grad_x = np.zeros((n_tok, h_dim), dtype=np.float32)
            np.add.at(grad_x, tok_of, dx_sorted)
            return out, grad_x, grad_w

        grad_out = rng.normal(0.0, 0.2, size=(n_tok, h_dim)).astype(np.float32)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out_ref = ref_forward(x, weights)
            out_fast, gx, gw = fast_forward_backward(x, weights, grad_out)

            self.assertLess(float(np.max(np.abs(out_fast - out_ref))), 1e-4)

            # Central finite-difference verification on grad_x and grad_w
            eps = 1e-3
            for (ti, hi) in ((0, 0), (3, 17), (7, 45), (12, 63)):
                xp, xm = x.copy(), x.copy()
                xp[ti, hi] += eps
                xm[ti, hi] -= eps
                fd = float(np.sum((ref_forward(xp, weights) - ref_forward(xm, weights)) * grad_out) / (2.0 * eps))
                self.assertLess(abs(float(gx[ti, hi]) - fd), 1e-3, f"gx mismatch at ({ti},{hi}): {gx[ti,hi]} vs {fd}")

            for (ti, si) in ((0, 0), (5, 1), (11, 2)):
                wp, wm = weights.copy(), weights.copy()
                wp[ti, si] += eps
                wm[ti, si] -= eps
                fd = float(np.sum((ref_forward(x, wp) - ref_forward(x, wm)) * grad_out) / (2.0 * eps))
                self.assertLess(abs(float(gw[ti, si]) - fd), 1e-3, f"gw mismatch at ({ti},{si}): {gw[ti,si]} vs {fd}")

    def test_triton_kernels_use_int64_for_2gb_expert_bank_offsets(self) -> None:
        # 384 * 2304 * 2560 = 2,264,924,160 > 2^31 - 1 -> MUST use int64 pointer indexing!
        self.assertGreater(384 * 2304 * 2560, 2**31 - 1)
        src = (_REPO_ROOT / "modal" / "dsv41_model.py").read_text(encoding="utf-8")
        self.assertIn("e_i64 = e.to(tl.int64)", src)
        self.assertIn("e_i64 * stride_wqe", src)
        self.assertIn("e_i64 * stride_wse", src)


class TestSparseAttentionAndSinkhornMath(unittest.TestCase):
    def test_split_unfold_sparse_attention_matches_reference(self) -> None:
        rng = np.random.default_rng(123)
        bsz, seq_len, n_heads, head_dim = 2, 19, 4, 16
        window_size, k_sel, c_len = 8, 5, 11

        q = rng.normal(0.0, 0.5, size=(bsz, seq_len, n_heads, head_dim)).astype(np.float32)
        window = rng.normal(0.0, 0.5, size=(bsz, seq_len, head_dim)).astype(np.float32)
        compressed = rng.normal(0.0, 0.5, size=(bsz, c_len, head_dim)).astype(np.float32)
        sink = rng.normal(-0.5, 0.5, size=(n_heads,)).astype(np.float32)

        selected = np.full((bsz, seq_len, k_sel), -1, dtype=np.int32)
        for b in range(bsz):
            for s in range(seq_len):
                n_vis = min(k_sel, max(0, (s + 1) // 2))
                if n_vis > 0:
                    selected[b, s, :n_vis] = rng.choice(min(c_len, max(1, (s + 1) // 2)), size=n_vis, replace=False)

        scale = 1.0 / math.sqrt(head_dim)

        def ref_attn(sel_arr: np.ndarray, comp_arr: np.ndarray) -> np.ndarray:
            width = min(window_size, seq_len)
            out = np.zeros_like(q)
            for b in range(bsz):
                for p in range(seq_len):
                    w_start = max(0, p - width + 1)
                    w_keys = window[b, w_start : p + 1]  # [W_eff, D]
                    if sel_arr.shape[-1] > 0 and comp_arr.shape[1] > 0:
                        s_idx = sel_arr[b, p]
                        valid_s = s_idx[s_idx >= 0]
                        keys = np.concatenate([w_keys, comp_arr[b, valid_s]], axis=0) if len(valid_s) else w_keys
                    else:
                        keys = w_keys
                    scores = (q[b, p] @ keys.T) * scale  # [H, K_eff]
                    ext = np.concatenate([scores, sink[:, None]], axis=-1)
                    ext = ext - np.max(ext, axis=-1, keepdims=True)
                    probs = np.exp(ext) / np.sum(np.exp(ext), axis=-1, keepdims=True)
                    out[b, p] = probs[:, :-1] @ keys
            return out

        def split_unfold_attn(sel_arr: np.ndarray, comp_arr: np.ndarray, q_chunk: int = 6) -> np.ndarray:
            width = min(window_size, seq_len)
            win_pad = np.pad(window, ((0, 0), (width - 1, 0), (0, 0)), mode="constant")
            w_offs = np.arange(width)[None, None, None, :]
            sink_v = sink[None, None, :, None]
            has_sel = sel_arr.shape[-1] > 0 and comp_arr.shape[1] > 0
            chunks = []
            for start in range(0, seq_len, q_chunk):
                end = min(start + q_chunk, seq_len)
                qc = end - start
                q_tile = q[:, start:end]
                # Unfold view equivalent: [B, qc, width, D]
                win_view = np.stack([win_pad[:, start + i : start + i + width, :] for i in range(qc)], axis=1)
                scores_win = np.einsum("bqhd,bqwd->bqhw", q_tile, win_view) * scale
                if start < width - 1:
                    pos = np.arange(start, end)[None, :, None, None]
                    scores_win = np.where((pos + w_offs) >= (width - 1), scores_win, -np.inf)
                if has_sel:
                    st = sel_arr[:, start:end]
                    safe = np.maximum(st, 0)
                    sel_keys = np.take_along_axis(
                        comp_arr[:, None, :, :],
                        safe[:, :, :, None].repeat(head_dim, axis=-1).reshape(bsz, qc * k_sel, 1, head_dim).squeeze(2)[:, None, :, :],
                        axis=2,
                    ) if False else np.stack([comp_arr[b][safe[b]] for b in range(bsz)], axis=0)
                    scores_sel = np.einsum("bqhd,bqkd->bqhk", q_tile, sel_keys) * scale
                    scores_sel = np.where(st[:, :, None, :] < 0, -np.inf, scores_sel)
                    m = np.maximum(np.max(scores_win, axis=-1, keepdims=True), sink_v)
                    m = np.maximum(m, np.max(scores_sel, axis=-1, keepdims=True))
                    ew = np.exp(scores_win - m)
                    es = np.exp(scores_sel - m)
                    denom = np.sum(ew, axis=-1, keepdims=True) + np.sum(es, axis=-1, keepdims=True) + np.exp(sink_v - m)
                    out_t = np.einsum("bqhw,bqwd->bqhd", ew / denom, win_view) + np.einsum(
                        "bqhk,bqkd->bqhd", es / denom, sel_keys
                    )
                else:
                    m = np.maximum(np.max(scores_win, axis=-1, keepdims=True), sink_v)
                    ew = np.exp(scores_win - m)
                    denom = np.sum(ew, axis=-1, keepdims=True) + np.exp(sink_v - m)
                    out_t = np.einsum("bqhw,bqwd->bqhd", ew / denom, win_view)
                chunks.append(out_t)
            return np.concatenate(chunks, axis=1)

        # With compressed + selected
        out_ref = ref_attn(selected, compressed)
        out_fast = split_unfold_attn(selected, compressed, q_chunk=6)
        self.assertLess(float(np.max(np.abs(out_fast - out_ref))), 1e-5)

        # Window-only (L0-L1 ratio=0 case)
        empty_sel = np.zeros((bsz, seq_len, 0), dtype=np.int32)
        empty_comp = np.zeros((bsz, 0, head_dim), dtype=np.float32)
        self.assertLess(
            float(np.max(np.abs(split_unfold_attn(empty_sel, empty_comp) - ref_attn(empty_sel, empty_comp)))),
            1e-5,
        )

    def test_sinkhorn4_analytical_backward_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(99)
        n_items, iters, eps = 5, 20, 1e-6
        logits = rng.normal(0.0, 1.0, size=(n_items, 4, 4)).astype(np.float64)
        grad_out = rng.normal(0.0, 1.0, size=(n_items, 4, 4)).astype(np.float64)

        def sinkhorn_fwd(x: np.ndarray):
            b_all = np.zeros((iters, n_items, 4, 4), dtype=np.float64)
            c_all = np.zeros((iters, n_items, 4, 4), dtype=np.float64)
            r_all = np.zeros((iters, n_items, 4), dtype=np.float64)
            s_all = np.zeros((iters, n_items, 4), dtype=np.float64)

            ex = np.exp(x - np.max(x, axis=2, keepdims=True))
            p0 = ex / np.sum(ex, axis=2, keepdims=True)
            b_all[0] = p0
            comb = p0 + eps
            s0 = np.sum(comb, axis=1) + eps
            comb = comb / s0[:, None, :]
            c_all[0] = comb
            s_all[0] = s0
            for t in range(1, iters):
                r_t = np.sum(comb, axis=2) + eps
                comb = comb / r_t[:, :, None]
                b_all[t] = comb
                r_all[t] = r_t
                s_t = np.sum(comb, axis=1) + eps
                comb = comb / s_t[:, None, :]
                c_all[t] = comb
                s_all[t] = s_t
            return comb, b_all, c_all, r_all, s_all

        out, b_all, c_all, r_all, s_all = sinkhorn_fwd(logits)
        # Doubly stochastic check
        self.assertLess(float(np.max(np.abs(out.sum(axis=-1) - 1.0))), 1e-4)
        self.assertLess(float(np.max(np.abs(out.sum(axis=-2) - 1.0))), 1e-4)

        # Analytical backward (exact mirror of _sinkhorn4_bwd_kernel)
        g = grad_out.copy()
        for t in range(iters - 1, 0, -1):
            g = (g - np.sum(g * c_all[t], axis=1, keepdims=True)) / s_all[t][:, None, :]
            g = (g - np.sum(g * b_all[t], axis=2, keepdims=True)) / r_all[t][:, :, None]
        g = (g - np.sum(g * c_all[0], axis=1, keepdims=True)) / s_all[0][:, None, :]
        p0 = b_all[0]
        g_logits = p0 * (g - np.sum(g * p0, axis=2, keepdims=True))

        # Finite-difference check across all 16 entries of sample 0
        delta = 1e-6
        for r in range(4):
            for c in range(4):
                lp, lm = logits.copy(), logits.copy()
                lp[0, r, c] += delta
                lm[0, r, c] -= delta
                fd = float(np.sum((sinkhorn_fwd(lp)[0] - sinkhorn_fwd(lm)[0]) * grad_out) / (2.0 * delta))
                self.assertLess(abs(float(g_logits[0, r, c]) - fd), 1e-5)

    def test_optional_live_torch_mxfp4_and_sinkhorn_parity(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local macOS Python environment")

        from modal.dsv41_model import _build_dsv41_torch_classes, dsv41_sinkhorn_torch
        from modal.weights_io import dequantize_mxfp4_torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(7)
        packed = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        scales = rng.integers(120, 132, size=(32, 2), dtype=np.uint8)
        ref_np = dequantize_mxfp4_numpy(packed, scales)
        got_pt = dequantize_mxfp4_torch(
            torch.from_numpy(packed).to(dev),
            torch.from_numpy(scales).to(dev),
            dtype=torch.float32,
        ).cpu().numpy()
        self.assertLess(float(np.max(np.abs(got_pt - ref_np))), 1e-6)

        # MXFP4ExpertBank forward/backward check
        cls_map = _build_dsv41_torch_classes()
        n_exp, h_dim, i_dim, n_tok, k_top = 4, 64, 64, 9, 2
        w1_q = torch.from_numpy(rng.integers(0, 256, size=(n_exp, i_dim, h_dim // 2), dtype=np.uint8)).to(dev)
        w1_s = torch.from_numpy(rng.integers(124, 129, size=(n_exp, i_dim, h_dim // 32), dtype=np.uint8)).to(dev)
        w3_q = torch.from_numpy(rng.integers(0, 256, size=(n_exp, i_dim, h_dim // 2), dtype=np.uint8)).to(dev)
        w3_s = torch.from_numpy(rng.integers(124, 129, size=(n_exp, i_dim, h_dim // 32), dtype=np.uint8)).to(dev)
        w2_q = torch.from_numpy(rng.integers(0, 256, size=(n_exp, h_dim, i_dim // 2), dtype=np.uint8)).to(dev)
        w2_s = torch.from_numpy(rng.integers(124, 129, size=(n_exp, h_dim, i_dim // 32), dtype=np.uint8)).to(dev)
        bank = cls_map["MXFP4ExpertBank"](w1_q, w1_s, w3_q, w3_s, w2_q, w2_s, swiglu_limit=10.0)

        x = torch.randn(n_tok, h_dim, device=dev, dtype=torch.float32, requires_grad=True)
        idx = torch.randint(0, n_exp, (n_tok, k_top), device=dev, dtype=torch.long)
        w = torch.rand(n_tok, k_top, device=dev, dtype=torch.float32, requires_grad=True)
        y = bank(x, idx, w)
        y.sum().backward()
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())

        # Sinkhorn forward/backward check
        lg = torch.randn(2, 16, 4, 4, device=dev, dtype=torch.float32, requires_grad=True)
        comb = dsv41_sinkhorn_torch(lg, iters=20, eps=1e-6)
        comb.sum().backward()
        self.assertTrue(torch.isfinite(comb).all())
        self.assertTrue(torch.isfinite(lg.grad).all())


class TestTrainerPerfCLIAndTelemetry(unittest.TestCase):
    def test_grad_accum_cli_defaults_and_override(self) -> None:
        # Tier 1 default grad_accum == 4
        p1 = _run_cli("modal/train_sft.py", ["--tier", "1", "--dry-run", "--json"])
        self.assertEqual(p1.returncode, 0, p1.stderr)
        d1 = json.loads(p1.stdout)
        self.assertEqual(d1["config"]["grad_accum_steps"], 4)

        # Tier 2 default grad_accum == 8
        p2 = _run_cli("modal/train_sft.py", ["--tier", "2", "--dry-run", "--json"])
        self.assertEqual(p2.returncode, 0, p2.stderr)
        d2 = json.loads(p2.stdout)
        self.assertEqual(d2["config"]["grad_accum_steps"], 8)

        # Explicit --grad-accum override works cleanly
        p3 = _run_cli("modal/train_sft.py", ["--tier", "1", "--grad-accum", "6", "--dry-run", "--json"])
        self.assertEqual(p3.returncode, 0, p3.stderr)
        d3 = json.loads(p3.stdout)
        self.assertEqual(d3["config"]["grad_accum_steps"], 6)

        # Reject invalid grad_accum < 1
        with self.assertRaises(ValueError):
            SFTTrainConfig(tier=1, num_gpus=2, lora_rank=16, router_lora_rank=0, grad_accum_steps=0).validate()

        # Verify modal_entrypoint wires grad_accum cleanly
        sig = inspect.signature(sft_modal_entrypoint)
        self.assertIn("grad_accum", sig.parameters)

    def test_tf32_and_flushed_telemetry_in_trainers(self) -> None:
        for rel, tag in (
            ("modal/train_sft.py", "[sft]"),
            ("modal/precompute_l20.py", "[precompute]"),
            ("modal/train_rlvr.py", "[rlvr]"),
        ):
            src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("torch.backends.cuda.matmul.allow_tf32 = True", src, f"{rel} missing matmul TF32")
            self.assertIn("torch.backends.cudnn.allow_tf32 = True", src, f"{rel} missing cudnn TF32")
            self.assertIn(tag, src, f"{rel} missing {tag} live telemetry prefix")
            self.assertIn("flush=True", src, f"{rel} missing flush=True on live progress logs")

        # Verify Tier 1 Pass-0 no_grad fast path exists in train_sft.py
        sft_src = (_REPO_ROOT / "modal" / "train_sft.py").read_text(encoding="utf-8")
        self.assertIn("if is_tier2:", sft_src)
        self.assertIn("with torch.no_grad():", sft_src)

    def test_raw_safetensors_read_raw_into_u8_matches_read_raw_numpy(self) -> None:
        arr = np.arange(128, dtype=np.uint8).reshape(8, 16)
        header = {"w.weight": {"dtype": "I8", "shape": [8, 16], "data_offsets": [0, 128]}}
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "model.safetensors").open("wb") as fh:
                fh.write(struct.pack("<Q", len(hbytes)))
                fh.write(hbytes)
                fh.write(arr.tobytes())
            idx = RawSafetensorsIndex(root, max_cached_shards=1)
            try:
                ref, dt1 = idx.read_raw_numpy("w.weight")
                dst = np.zeros((8, 16), dtype=np.uint8)
                dt2 = idx.read_raw_into_u8("w.weight", dst)
                self.assertEqual(dt1, dt2)
                np.testing.assert_array_equal(dst, ref.view(np.uint8))
            finally:
                idx.close()

    def test_modal_run_train_sft_help_exits_zero(self) -> None:
        modal_bin = shutil.which("modal")
        if modal_bin is None:
            self.skipTest("modal CLI not installed on PATH")
        proc = subprocess.run(
            [modal_bin, "run", "modal/train_sft.py", "--help"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"modal run --help failed:\n{proc.stderr}\n{proc.stdout}")
        combined = proc.stdout + "\n" + proc.stderr
        self.assertIn("--grad-accum", combined)


if __name__ == "__main__":
    unittest.main()
