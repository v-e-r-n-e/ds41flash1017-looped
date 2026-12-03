"""Numerical parity tests for Flare native recurrent-depth looping.

Verifies:
1. T=1 bit-exact numerical parity against stock forward pass (FP32 and BF16).
2. Zero-init step-0 invariance (T=2 and T=3 match stock when gamma_gate=0 and B=0).
3. T=2 and T=3 parity against independent vllm_loop reference (FP32 < 1e-6, BF16 < 1e-3).
4. LoopCD-Hidden omega (omega=0.0 no-op, omega=0.3 exact formula).
5. Isolated 128-token SWA KV ring slots across multi-turn decode + ring wrap-around +
   L0-L20 shared encoder KV immutability.
6. Coda LoRA merge vs dual side-branch mathematical equivalence.
"""

from __future__ import annotations

import unittest

import numpy as np

from flare.reference.config import DS41ModelConfig, LoopAdapterConfig
from flare.reference.loop_engine import (
    DS41BaseWeights,
    FlareLoopedEngine,
    LoopAdapterWeights,
    VllmLoopReferenceEngine,
    apply_loopcd_hidden,
)


class TestLoopMathParity(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DS41ModelConfig.tiny(
            hidden_size=16,
            num_heads=4,
            vocab_size=32,
            swa_window=128,
            num_routed_experts=4,
            top_k_experts=2,
        )
        self.base = DS41BaseWeights.random_init(self.cfg, seed=42)
        self.adapter_cfg = LoopAdapterConfig(
            adapter_id="r5a-000300",
            hidden_size=self.cfg.hidden_size,
            swa_window=self.cfg.swa_window,
            default_loop_depth=2,
            max_loop_depth=3,
            core_lora_rank=4,
            core_lora_alpha=4.0,
            coda_lora_rank=4,
            coda_lora_alpha=4.0,
            loopcd_omega=0.0,
            coda_mode="dual",
        )
        self.adapter = LoopAdapterWeights.trained_synthetic(self.cfg, self.adapter_cfg, seed=300)

    def test_t1_bit_exact_stock_parity_fp32_and_bf16(self) -> None:
        """T=1 on a dual-mode looped engine must be bit-exact (max_abs_diff == 0.0) with stock."""
        for bf16 in (False, True):
            stock = FlareLoopedEngine(self.base, adapter=None, bf16=bf16)
            looped_t1 = FlareLoopedEngine(self.base, adapter=self.adapter, bf16=bf16)

            # Multi-turn prefill + 4 autoregressive decode steps
            turns = [[1, 5, 9, 12], [7], [3], [18], [2]]
            for toks in turns:
                out_stock = stock.forward(toks, loop_depth=1)
                out_t1 = looped_t1.forward(toks, loop_depth=1)
                max_diff = float(np.max(np.abs(out_stock.logits - out_t1.logits)))
                self.assertEqual(
                    max_diff,
                    0.0,
                    f"T=1 not bit-exact (bf16={bf16}): max_abs_diff={max_diff}",
                )
                self.assertEqual(
                    out_stock.encoder_kv_fingerprint,
                    out_t1.encoder_kv_fingerprint,
                )
                self.assertEqual(
                    float(np.max(np.abs(out_stock.mtp_draft_hidden - out_t1.mtp_draft_hidden))),
                    0.0,
                )

    def test_zero_init_step0_invariance(self) -> None:
        """At step-0 init (gamma_gate=0, B_core=0, B_coda=0), T=2 and T=3 match stock T=1."""
        zero_adapter = LoopAdapterWeights.zero_init(self.cfg, self.adapter_cfg, seed=101)
        stock = FlareLoopedEngine(self.base, adapter=None, bf16=False)
        eng_t2 = FlareLoopedEngine(self.base, adapter=zero_adapter, bf16=False)
        eng_t3 = FlareLoopedEngine(self.base, adapter=zero_adapter, bf16=False)

        for toks in ([2, 4, 6], [8], [10]):
            r1 = stock.forward(toks, loop_depth=1)
            r2 = eng_t2.forward(toks, loop_depth=2)
            r3 = eng_t3.forward(toks, loop_depth=3)
            self.assertLess(float(np.max(np.abs(r1.logits - r2.logits))), 1e-6)
            self.assertLess(float(np.max(np.abs(r1.logits - r3.logits))), 1e-6)

    def test_t2_and_t3_parity_against_vllm_loop_fp32_and_bf16(self) -> None:
        """Flare static-unrolled T=2 and T=3 must match independent vllm_loop across multi-turn decode."""
        tier2_cfg = LoopAdapterConfig(
            adapter_id="tier2-router-r64",
            hidden_size=self.cfg.hidden_size,
            swa_window=self.cfg.swa_window,
            default_loop_depth=2,
            max_loop_depth=3,
            core_lora_rank=4,
            core_lora_alpha=8.0,
            coda_lora_rank=4,
            coda_lora_alpha=8.0,
            loopcd_omega=0.0,
            coda_mode="dual",
            pass_conditioned_router=True,
            pass_step_embeddings=True,
            dspark_mtp_distilled=True,
        )
        tier2_adapter = LoopAdapterWeights.trained_synthetic(self.cfg, tier2_cfg, seed=777)

        for depth in (2, 3):
            for bf16 in (False, True):
                flare_eng = FlareLoopedEngine(self.base, adapter=tier2_adapter, bf16=bf16)
                vllm_eng = VllmLoopReferenceEngine(self.base, adapter=tier2_adapter, bf16=bf16)
                tol = 1e-3 if bf16 else 1e-6

                for toks in ([3, 11, 19, 25, 1], [6], [14], [29]):
                    f_out = flare_eng.forward(toks, loop_depth=depth)
                    v_out = vllm_eng.forward(toks, loop_depth=depth)
                    diff_logits = float(np.max(np.abs(f_out.logits - v_out.logits)))
                    diff_mtp = float(
                        np.max(np.abs(f_out.mtp_draft_hidden - v_out.mtp_draft_hidden))
                    )
                    self.assertLess(
                        diff_logits,
                        tol,
                        f"T={depth} bf16={bf16} logits diff {diff_logits} >= {tol}",
                    )
                    self.assertLess(diff_mtp, tol)

                # Confirm T=2 / T=3 actually diverges from stock T=1 (trained adapter is active)
                stock = FlareLoopedEngine(self.base, adapter=None, bf16=bf16)
                for toks in ([3, 11, 19, 25, 1], [6], [14], [29]):
                    s_out = stock.forward(toks, loop_depth=1)
                self.assertGreater(float(np.max(np.abs(f_out.logits - s_out.logits))), 1e-3)

    def test_loopcd_hidden_omega(self) -> None:
        """LoopCD-Hidden omega=0.0 is no-op; omega=0.3 matches h_R + 0.3*(h_R - h_1) vs vllm_loop."""
        h1 = np.array([[[1.0, -2.0, 0.5, 4.0]]], dtype=np.float32)
        h2 = np.array([[[1.5, -1.0, 1.5, 2.0]]], dtype=np.float32)
        np.testing.assert_array_equal(apply_loopcd_hidden(h1, h2, 0.0), h2)
        expected = h2 + 0.3 * (h2 - h1)
        np.testing.assert_allclose(apply_loopcd_hidden(h1, h2, 0.3), expected, atol=1e-6)

        flare_eng = FlareLoopedEngine(self.base, adapter=self.adapter, bf16=False)
        vllm_eng = VllmLoopReferenceEngine(self.base, adapter=self.adapter, bf16=False)
        flare_zero = FlareLoopedEngine(self.base, adapter=self.adapter, bf16=False)

        f_cd = flare_eng.forward([1, 4, 7], loop_depth=2, loopcd_omega=0.3)
        v_cd = vllm_eng.forward([1, 4, 7], loop_depth=2, loopcd_omega=0.3)
        f_0 = flare_zero.forward([1, 4, 7], loop_depth=2, loopcd_omega=0.0)

        self.assertLess(float(np.max(np.abs(f_cd.logits - v_cd.logits))), 1e-6)
        self.assertGreater(float(np.max(np.abs(f_cd.logits - f_0.logits))), 1e-4)

    def test_swa_kv_isolation_wraparound_and_l0_l20_immutability(self) -> None:
        """Verify per-pass SWA ring isolation across wrap-around and untouched L0-L20 KV."""
        # Use swa_window=8 and run 15 tokens (prefill 6 + 9 single-token decode steps) to force wrap-around
        wrap_cfg = DS41ModelConfig.tiny(
            hidden_size=16,
            num_heads=4,
            vocab_size=32,
            swa_window=8,
            num_routed_experts=4,
            top_k_experts=2,
        )
        wrap_base = DS41BaseWeights.random_init(wrap_cfg, seed=55)
        wrap_acfg = LoopAdapterConfig(
            adapter_id="r5a-000300",
            hidden_size=16,
            swa_window=8,
            core_lora_rank=4,
            core_lora_alpha=4.0,
            coda_lora_rank=4,
            coda_lora_alpha=4.0,
            max_loop_depth=3,
        )
        wrap_adapter = LoopAdapterWeights.trained_synthetic(wrap_cfg, wrap_acfg, seed=56)

        flare_t1 = FlareLoopedEngine(wrap_base, adapter=wrap_adapter, bf16=False)
        flare_t2 = FlareLoopedEngine(wrap_base, adapter=wrap_adapter, bf16=False)
        flare_t3 = FlareLoopedEngine(wrap_base, adapter=wrap_adapter, bf16=False)
        vllm_t2 = VllmLoopReferenceEngine(wrap_base, adapter=wrap_adapter, bf16=False)
        corrupted_t2 = FlareLoopedEngine(
            wrap_base,
            adapter=wrap_adapter,
            bf16=False,
            disable_swa_isolation_for_ablation=True,
        )

        sequence_chunks = [[1, 2, 3, 4, 5, 6]] + [[(7 + i) % 32] for i in range(9)]
        for chunk in sequence_chunks:
            r1 = flare_t1.forward(chunk, loop_depth=1)
            r2 = flare_t2.forward(chunk, loop_depth=2)
            r3 = flare_t3.forward(chunk, loop_depth=3)
            rv2 = vllm_t2.forward(chunk, loop_depth=2)
            rc2 = corrupted_t2.forward(chunk, loop_depth=2)

            # L0-L20 shared encoder KV must be bit-for-bit identical across T=1, T=2, T=3
            self.assertEqual(r1.encoder_kv_fingerprint, r2.encoder_kv_fingerprint)
            self.assertEqual(r2.encoder_kv_fingerprint, r3.encoder_kv_fingerprint)

            # Isolated Flare SWA ring matches vllm_loop even after ring wrap-around!
            self.assertLess(float(np.max(np.abs(r2.logits - rv2.logits))), 1e-6)

        # Pass 0 and Pass 1 SWA ring fingerprints must differ (isolated states, no overwrite)
        self.assertNotEqual(
            flare_t2.swa_kv.core_pass_ring_fingerprint(0),
            flare_t2.swa_kv.core_pass_ring_fingerprint(1),
        )
        # Ring retained exactly swa_window=8 latest tokens [7..14]
        _, _, pos0 = flare_t2.swa_kv.ring(24, 0).read_window()
        _, _, pos1 = flare_t2.swa_kv.ring(24, 1).read_window()
        np.testing.assert_array_equal(pos0, np.arange(7, 15, dtype=np.int64))
        np.testing.assert_array_equal(pos1, np.arange(7, 15, dtype=np.int64))

        # Ablation check: naive shared SWA slot corrupts T=2 logits measurably!
        self.assertGreater(float(np.max(np.abs(r2.logits - rc2.logits))), 1e-3)

    def test_coda_merge_vs_dual_side_branch_equivalence(self) -> None:
        """Folding Coda LoRA (L36-L39) into base weights matches dual side-branch at T=2."""
        dual_eng = FlareLoopedEngine(self.base, adapter=self.adapter, bf16=False)

        merged_base = self.base.with_merged_coda(self.adapter)
        merged_cfg = LoopAdapterConfig.from_dict({**self.adapter_cfg.to_dict(), "coda_mode": "merge"})
        merged_adapter = LoopAdapterWeights(
            config=merged_cfg,
            entry_gate=self.adapter.entry_gate,
            core_loras=self.adapter.core_loras,
            coda_loras={},  # Already folded into base L36-L39!
        )
        merged_eng = FlareLoopedEngine(merged_base, adapter=merged_adapter, bf16=False)

        for toks in ([2, 5, 11], [17], [23]):
            r_dual = dual_eng.forward(toks, loop_depth=2)
            r_merged = merged_eng.forward(toks, loop_depth=2)
            self.assertLess(float(np.max(np.abs(r_dual.logits - r_merged.logits))), 1e-5)

        # Merged-coda engine must refuse T=1 stock fallback
        with self.assertRaises(ValueError):
            merged_eng.forward([1], loop_depth=1)


if __name__ == "__main__":
    unittest.main()
