"""Tests for static CUDA graph unrolling, request depth routing, and prefix-cache namespacing."""

from __future__ import annotations

import unittest

from flare.ignition.deepseek_v41_loop import build_ignition_capture_plan
from flare.reference.config import (
    DEFAULT_FLARE_REVISION,
    DS41ModelConfig,
    LoopAdapterConfig,
)
from flare.reference.cuda_graph import compile_unrolled_graph
from flare.reference.routing import DepthRouter
from flare.reference.swa_kv import PrefixCacheNamespace


class TestCudaGraphAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.model_cfg = DS41ModelConfig()
        self.adapter_cfg = LoopAdapterConfig(
            adapter_id="r5a-000300",
            base_flare_revision=DEFAULT_FLARE_REVISION,
            default_loop_depth=2,
            max_loop_depth=3,
            coda_mode="dual",
        )

    def test_static_cuda_graph_unrolling_t1_t2_t3(self) -> None:
        g1 = compile_unrolled_graph(self.model_cfg, self.adapter_cfg, loop_depth=1)
        g2 = compile_unrolled_graph(self.model_cfg, self.adapter_cfg, loop_depth=2)
        g3 = compile_unrolled_graph(self.model_cfg, self.adapter_cfg, loop_depth=3)

        # Exact layer counts: 40 (T=1), 52 (T=2), 64 (T=3)
        self.assertEqual(g1.total_transformer_layers_executed, 40)
        self.assertTrue(g1.bit_exact_stock)
        self.assertEqual(g1.swa_slots_required_for_core, 1)
        self.assertFalse(any(op.op_kind == "entry_gate" for op in g1.ops))
        self.assertFalse(any(op.apply_core_lora or op.apply_coda_lora for op in g1.ops))

        self.assertEqual(g2.total_transformer_layers_executed, 52)
        self.assertFalse(g2.bit_exact_stock)
        self.assertEqual(g2.swa_slots_required_for_core, 2)
        core_ops_t2 = [op for op in g2.ops if op.op_kind == "core_layer"]
        self.assertEqual(len(core_ops_t2), 24)
        self.assertTrue(all(op.swa_slot == 0 and not op.apply_core_lora for op in core_ops_t2[:12]))
        self.assertTrue(all(op.swa_slot == 1 and op.apply_core_lora for op in core_ops_t2[12:]))
        self.assertEqual(sum(1 for op in g2.ops if op.op_kind == "entry_gate"), 1)
        self.assertEqual(sum(1 for op in g2.ops if op.op_kind == "loopcd_hidden"), 1)
        coda_ops_t2 = [op for op in g2.ops if op.op_kind == "coda_layer"]
        self.assertTrue(all(op.apply_coda_lora for op in coda_ops_t2))

        self.assertEqual(g3.total_transformer_layers_executed, 64)
        self.assertEqual(g3.swa_slots_required_for_core, 3)
        self.assertEqual(sum(1 for op in g3.ops if op.op_kind == "entry_gate"), 2)

    def test_ignition_capture_plan_vram_budget(self) -> None:
        plan = build_ignition_capture_plan(self.model_cfg, self.adapter_cfg)
        summary = plan.summary()
        self.assertEqual(summary["captured_depths"], [1, 2, 3])
        self.assertEqual(summary["layers_per_depth"], {1: 40, 2: 52, 3: 64})
        # Extra SWA KV for T=3 at C=32 FP8 must be negligible (< 1% of 54.2 GiB live GPU KV pool)
        self.assertLess(summary["extra_swa_fraction_of_54_2_gib_pool"], 0.01)

    def test_request_depth_routing_and_api_compatibility(self) -> None:
        router = DepthRouter(
            canonical_model="DeepSeek-V4.1-Flash",
            default_depth=1,
            max_depth=3,
            high_effort_depth=2,
            coda_mode="dual",
        )

        # Low-latency non-thinking default request -> T=1 stock, chat_template_kwargs.enable_thinking preserved
        r_default = router.route(
            {
                "model": "DeepSeek-V4.1-Flash",
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        self.assertEqual(r_default.loop_depth, 1)
        self.assertEqual(r_default.served_model_name, "DeepSeek-V4.1-Flash")
        self.assertIs(r_default.enable_thinking, False)
        self.assertEqual(r_default.graph_id, "ds41_loop_t1")
        self.assertEqual(r_default.warnings, ())

        # Model alias DeepSeek-V4.1-Flash-Loop -> T=2, canonical response model stays DeepSeek-V4.1-Flash
        r_alias = router.route(
            {
                "model": "DeepSeek-V4.1-Flash-Loop",
                "chat_template_kwargs": {"enable_thinking": True},
            }
        )
        self.assertEqual(r_alias.loop_depth, 2)
        self.assertEqual(r_alias.served_model_name, "DeepSeek-V4.1-Flash")
        self.assertIs(r_alias.enable_thinking, True)

        # reasoning_effort routing
        r_effort_low = router.route({"model": "DeepSeek-V4.1-Flash", "reasoning_effort": "low"})
        r_effort_high = router.route({"model": "DeepSeek-V4.1-Flash", "reasoning_effort": "high"})
        r_effort_xhigh = router.route({"model": "DeepSeek-V4.1-Flash", "reasoning_effort": "xhigh"})
        self.assertEqual(r_effort_low.loop_depth, 1)
        self.assertEqual(r_effort_high.loop_depth, 2)
        self.assertEqual(r_effort_xhigh.loop_depth, 3)

        # Explicit extra_body.loop_depth overrides model alias & reasoning_effort
        r_override = router.route(
            {
                "model": "DeepSeek-V4.1-Flash-Loop",
                "reasoning_effort": "low",
                "extra_body": {"loop_depth": 3, "loopcd_omega": 0.3},
            }
        )
        self.assertEqual(r_override.loop_depth, 3)
        self.assertAlmostEqual(r_override.loopcd_omega, 0.3, places=6)
        self.assertEqual(r_override.source, "extra_body.loop_depth")

        # Legacy top-level 'thinking' produces a clear Flare compatibility warning
        r_warn = router.route({"model": "DeepSeek-V4.1-Flash", "thinking": True})
        self.assertTrue(len(r_warn.warnings) == 1)
        self.assertIn("enable_thinking", r_warn.warnings[0])

        # Out-of-range depth and unknown alias rejected
        with self.assertRaises(ValueError):
            router.route({"model": "DeepSeek-V4.1-Flash", "extra_body": {"loop_depth": 4}})
        with self.assertRaises(ValueError):
            router.route({"model": "Unknown-Model"})

    def test_prefix_cache_namespacing_shared_encoder_isolated_core(self) -> None:
        ns = PrefixCacheNamespace(base_flare_revision=DEFAULT_FLARE_REVISION, block_size=128)
        prompt = list(range(1, 260))

        enc_t1, swa_t1_a = ns.keys_for_request(prompt, depth_t=1, adapter_id="r5a-000300", loopcd_omega=0.0)
        enc_t1_b, swa_t1_b = ns.keys_for_request(prompt, depth_t=1, adapter_id="tier2-r64", loopcd_omega=0.3)
        enc_t2_a, swa_t2_a = ns.keys_for_request(prompt, depth_t=2, adapter_id="r5a-000300", loopcd_omega=0.0)
        enc_t2_b, swa_t2_b = ns.keys_for_request(prompt, depth_t=2, adapter_id="tier2-r64", loopcd_omega=0.0)
        enc_t2_cd, swa_t2_cd = ns.keys_for_request(prompt, depth_t=2, adapter_id="r5a-000300", loopcd_omega=0.3)
        enc_t3_a, swa_t3_a = ns.keys_for_request(prompt, depth_t=3, adapter_id="r5a-000300", loopcd_omega=0.0)

        # L0-L20 encoder block keys MUST be 100% shared across all depths and adapters!
        self.assertEqual(enc_t1, enc_t2_a)
        self.assertEqual(enc_t2_a, enc_t2_b)
        self.assertEqual(enc_t2_a, enc_t3_a)
        self.assertEqual(len(enc_t1), 3)  # 128 + 128 + 3 tail tokens

        # T=1 SWA keys canonicalize to "stock" regardless of loaded adapter
        self.assertEqual(swa_t1_a, swa_t1_b)
        self.assertEqual(swa_t1_a.adapter_id, "stock")

        # Distinct (depth_t, adapter_id, loopcd_omega) MUST produce distinct SWA keys
        distinct_digests = {
            swa_t1_a.digest_hex,
            swa_t2_a.digest_hex,
            swa_t2_b.digest_hex,
            swa_t2_cd.digest_hex,
            swa_t3_a.digest_hex,
        }
        self.assertEqual(len(distinct_digests), 5)


if __name__ == "__main__":
    unittest.main()
