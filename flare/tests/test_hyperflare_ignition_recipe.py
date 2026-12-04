"""Unit tests for the external NVIDIA Hyperflare Ignition recipe (`deepseek41-loop`)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flare.ignition.deepseek41_loop.adapter_fold import (
    apply_workspace_entry_numpy,
    dequantize_mxfp8_block_f32,
    fold_lora_into_weight_f32,
    load_sushi_loop_adapter,
    quantize_mxfp8_block_u8,
)
from flare.ignition.deepseek41_loop.cli import main as cli_main
from flare.ignition.deepseek41_loop.recipe import (
    CANONICAL_SERVED_MODEL,
    build_loop_recipe_plan,
)
from flare.packager.safetensors_io import write_safetensors


class TestHyperflareIgnitionRecipe(unittest.TestCase):
    def test_mxfp8_roundtrip_and_lora_fold(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(0.0, 0.25, size=(64, 96)).astype(np.float32)
        q_u8, s_u8 = quantize_mxfp8_block_u8(base)
        self.assertEqual(q_u8.shape, (64, 96))
        self.assertEqual(s_u8.shape, (2, 3))
        rec = dequantize_mxfp8_block_f32(q_u8, s_u8)
        rel_err = float(np.linalg.norm(rec - base) / (np.linalg.norm(base) + 1e-8))
        self.assertLess(rel_err, 0.08)

        # Sushi layout: A [in, r], B [r, out]
        a = rng.normal(0.0, 0.05, size=(96, 16)).astype(np.float32)
        b = rng.normal(0.0, 0.05, size=(16, 64)).astype(np.float32)
        folded_sushi = fold_lora_into_weight_f32(rec, a, b, lora_scale=2.0)
        # PEFT layout: A_peft [r, in], B_peft [out, r]
        folded_peft = fold_lora_into_weight_f32(rec, a.T, b.T, lora_scale=2.0)
        np.testing.assert_allclose(folded_sushi, folded_peft, rtol=1e-5, atol=1e-6)

        q2, s2 = quantize_mxfp8_block_u8(folded_sushi)
        rec2 = dequantize_mxfp8_block_f32(q2, s2)
        rel_err2 = float(np.linalg.norm(rec2 - folded_sushi) / (np.linalg.norm(folded_sushi) + 1e-8))
        self.assertLess(rel_err2, 0.08)

    def test_workspace_entry_zero_gates_is_identity(self) -> None:
        rng = np.random.default_rng(11)
        anchor = rng.normal(0.0, 1.0, size=(2, 5, 4, 32)).astype(np.float32)
        state = rng.normal(0.0, 2.0, size=(2, 5, 4, 32)).astype(np.float32)
        entry = {
            "entry.p1.gs": np.zeros((4, 32), dtype=np.float32),
            "entry.p1.gm": np.zeros((4, 32), dtype=np.float32),
            "entry.p1.a": rng.normal(0.0, 0.1, size=(64, 8)).astype(np.float32),
            "entry.p1.b": rng.normal(0.0, 0.1, size=(8, 32)).astype(np.float32),
        }
        out = apply_workspace_entry_numpy(anchor, state, entry, pass_idx=1)
        np.testing.assert_allclose(out, anchor, rtol=1e-6, atol=1e-6)

        # Non-zero gates produce finite non-identical shift
        entry["entry.p1.gs"] = np.full((4, 32), 0.3, dtype=np.float32)
        entry["entry.p1.gm"] = np.full((4, 32), 0.2, dtype=np.float32)
        out2 = apply_workspace_entry_numpy(anchor, state, entry, pass_idx=1)
        self.assertTrue(np.all(np.isfinite(out2)))
        self.assertGreater(float(np.max(np.abs(out2 - anchor))), 1e-3)

    def test_loop_recipe_plan_t2_geometry(self) -> None:
        plan = build_loop_recipe_plan(loop_depth=2)
        self.assertEqual(plan.served_model_name, CANONICAL_SERVED_MODEL)
        self.assertEqual(plan.unrolled_layer_count, 52)
        self.assertEqual(len(plan.extra_swa_regions), 12)
        self.assertEqual(plan.extra_swa_regions[0], "layer24_loop1.window")
        self.assertEqual(plan.extra_swa_regions[-1], "layer35_loop1.window")
        self.assertEqual(plan.extra_swa_bytes_per_slot, 12 * 128 * 528)
        self.assertEqual(plan.dspark_target_layers, (37, 38, 39))

    def test_load_sushi_adapter_and_cli_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "synthetic_r5a"
            (root / "core").mkdir(parents=True)
            (root / "coda").mkdir(parents=True)
            write_safetensors(
                root / "entry.safetensors",
                {
                    "entry.p1.gs": np.zeros((4, 16), dtype=np.float32),
                    "entry.p1.gm": np.zeros((4, 16), dtype=np.float32),
                    "entry.p1.a": np.zeros((32, 4), dtype=np.float32),
                    "entry.p1.b": np.zeros((4, 16), dtype=np.float32),
                },
            )
            write_safetensors(
                root / "core" / "adapter.safetensors",
                {
                    "blocks.24.attn.linears.wkv.lora_a": np.zeros((16, 4), dtype=np.float32),
                    "blocks.24.attn.linears.wkv.lora_b": np.zeros((4, 8), dtype=np.float32),
                },
            )
            write_safetensors(
                root / "coda" / "adapter.safetensors",
                {
                    "blocks.36.attn.linears.wkv.lora_a": np.zeros((16, 4), dtype=np.float32),
                    "blocks.36.attn.linears.wkv.lora_b": np.zeros((4, 8), dtype=np.float32),
                },
            )
            (root / "loop.json").write_text(
                json.dumps(
                    {
                        "format": "sushi-dsv41-loop-v1",
                        "lora_scale": 2.0,
                        "adapters": {
                            "core": {"layers": [24]},
                            "coda": {"layers": [36]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_sushi_loop_adapter(root, verify_sha256=False)
            self.assertEqual(loaded.core_layers, (24,))
            self.assertEqual(loaded.coda_layers, (36,))
            self.assertIsNotNone(loaded.get_lora_pair("core", 24, "attn.linears.wkv"))
            self.assertEqual(cli_main(["--plan", "--verify-adapter", str(root)]), 0)


if __name__ == "__main__":
    unittest.main()
