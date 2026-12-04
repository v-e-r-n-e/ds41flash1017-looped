"""Unit tests for modal/vllm_loop_bridge.py and eval_runner vllm_loop integration."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.eval_runner import (
    _IFEVAL_PACKAGE_SPEC,
    _LCB_TEST6_DOWNLOAD_CMD,
    _VLLM_LOOP_INSTALL_CMD,
    eval_vllm_image,
    execute_endpoint_eval_lifecycle,
)
from modal.vllm_loop_bridge import (
    PATCH_MARKER,
    bf16_bytes_to_f32,
    build_vllm_loop_site_patch_cmd,
    f32_to_bf16_bytes,
    gated_rmsnorm_entry_numpy,
    is_sushi_v1_adapter_dir,
    map_peft_key_to_vllm_loop,
    patch_vllm_loop_package,
    prepare_vllm_loop_adapter_dir,
    read_safetensors_raw,
    sha256_file,
    write_safetensors_raw,
)

# Exact DeepSeek-V4.1-Flash-1017 per-layer LoRA (in_dim, out_dim) across all 15 projections
_DSV41_PROJECTION_DIMS: List[Tuple[str, int, int]] = [
    ("attn.wkv", 5120, 512),
    ("attn.wo_a.g0", 4096, 1024),
    ("attn.wo_a.g1", 4096, 1024),
    ("attn.wo_a.g2", 4096, 1024),
    ("attn.wo_a.g3", 4096, 1024),
    ("attn.wo_a.g4", 4096, 1024),
    ("attn.wo_a.g5", 4096, 1024),
    ("attn.wo_a.g6", 4096, 1024),
    ("attn.wo_a.g7", 4096, 1024),
    ("attn.wo_b", 8192, 5120),
    ("attn.wq_a", 5120, 1280),
    ("attn.wq_b", 1280, 32768),
    ("ffn.shared_experts.w1", 5120, 2304),
    ("ffn.shared_experts.w2", 2304, 5120),
    ("ffn.shared_experts.w3", 5120, 2304),
]

_EXPECTED_SUSHI_TARGETS = [
    "shexp_w1",
    "shexp_w2",
    "shexp_w3",
    "wkv",
    "wo_a",
    "wo_b",
    "wq_a",
    "wq_b",
]


def _build_synthetic_ours_adapter(
    root: Path,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    hidden_size: int = 64,
    use_full_dims: bool = False,
    seed: int = 7,
) -> Path:
    """Create a realistic ``dsv41_recurrent_depth`` adapter directory on disk."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "coda").mkdir(parents=True, exist_ok=True)

    proj_dims = (
        _DSV41_PROJECTION_DIMS
        if use_full_dims
        else [(name, 16, 12) for name, _in, _out in _DSV41_PROJECTION_DIMS]
    )
    h_dim = 5120 if use_full_dims else hidden_size

    loop_meta = {
        "adapter_id": "ds41-sft_tier1_pilot",
        "architecture": "dsv41_recurrent_depth",
        "core_start_layer": 24,
        "core_end_layer": 35,
        "core_layers": [24, 35],
        "coda_start_layer": 36,
        "coda_end_layer": 39,
        "coda_layers": [36, 39],
        "core_lora_rank": rank,
        "core_lora_alpha": alpha,
        "coda_lora_rank": rank,
        "coda_lora_alpha": alpha,
        "lora_rank": rank,
        "lora_alpha": alpha,
        "hidden_size": h_dim,
        "n_streams": 4,
        "default_loop_depth": 2,
        "max_loop_depth": 2,
        "entry_gate_mode": "gated_rmsnorm",
        "training_metadata": {
            "steps_completed": 500,
            "initial_loss": 0.972441,
            "final_loss": 0.338986,
            "tier": 1,
        },
    }
    (root / "loop.json").write_text(json.dumps(loop_meta, indent=2) + "\n", encoding="utf-8")

    gamma = rng.normal(0.0, 0.01, size=(4, h_dim)).astype(np.float32)
    norm_w = (1.0 + rng.normal(0.0, 0.005, size=(4, h_dim))).astype(np.float32)
    write_safetensors_raw(
        root / "entry.safetensors",
        {
            "entry_gate.gamma_gate": ("BF16", [4, h_dim], f32_to_bf16_bytes(gamma)),
            "entry_gate.norm_weight": ("BF16", [4, h_dim], f32_to_bf16_bytes(norm_w)),
        },
        metadata={"adapter_id": "ds41-sft_tier1_pilot", "component": "entry_gate"},
    )

    def _write_part(part_dir: Path, layers: List[int]) -> None:
        tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
        for lid in layers:
            for proj_name, in_d, out_d in proj_dims:
                a = rng.normal(0.0, 0.05, size=(rank, in_d)).astype(np.float32)
                b = rng.normal(0.0, 0.05, size=(out_d, rank)).astype(np.float32)
                tensors[f"model.layers.{lid}.{proj_name}.lora_A.weight"] = (
                    "BF16",
                    [rank, in_d],
                    f32_to_bf16_bytes(a),
                )
                tensors[f"model.layers.{lid}.{proj_name}.lora_B.weight"] = (
                    "BF16",
                    [out_d, rank],
                    f32_to_bf16_bytes(b),
                )
        write_safetensors_raw(part_dir / "adapter_model.safetensors", tensors)
        (part_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "layers_to_transform": layers}),
            encoding="utf-8",
        )

    _write_part(root / "core", list(range(24, 36)))
    _write_part(root / "coda", list(range(36, 40)))
    return root


def _build_synthetic_sushi_r5a_adapter(root: Path, *, rank: int = 16, alpha: float = 32.0) -> Path:
    """Create a valid ``sushi-dsv41-loop-v1`` (R5-A@300-style) adapter directory."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "coda").mkdir(parents=True, exist_ok=True)

    entry_tensors = {
        "entry.p1.gs": ("F32", [4, 16], np.zeros((4, 16), dtype=np.float32).tobytes()),
        "entry.p1.gm": ("F32", [4, 16], np.zeros((4, 16), dtype=np.float32).tobytes()),
        "entry.p1.a": ("F32", [32, 8], np.zeros((32, 8), dtype=np.float32).tobytes()),
        "entry.p1.b": ("F32", [8, 16], np.zeros((8, 16), dtype=np.float32).tobytes()),
    }
    entry_path = write_safetensors_raw(root / "entry.safetensors", entry_tensors)

    core_tensors = {
        "blocks.24.attn.linears.wkv.lora_a": ("F32", [16, rank], np.zeros((16, rank), dtype=np.float32).tobytes()),
        "blocks.24.attn.linears.wkv.lora_b": ("F32", [rank, 8], np.zeros((rank, 8), dtype=np.float32).tobytes()),
    }
    core_path = write_safetensors_raw(root / "core" / "adapter.safetensors", core_tensors)
    (root / "core" / "adapter_config.json").write_text(
        json.dumps(
            {
                "format": "exl3-mlx-deepseek-short-text-v1-wide1",
                "adapter_sha256": sha256_file(core_path),
                "rank": rank,
                "alpha": alpha,
                "adapter_layers": [24],
                "targets": ["wkv"],
                "wo_a_groups": 8,
            }
        ),
        encoding="utf-8",
    )

    coda_tensors = {
        "blocks.36.attn.linears.wkv.lora_a": ("F32", [16, rank], np.zeros((16, rank), dtype=np.float32).tobytes()),
        "blocks.36.attn.linears.wkv.lora_b": ("F32", [rank, 8], np.zeros((rank, 8), dtype=np.float32).tobytes()),
    }
    coda_path = write_safetensors_raw(root / "coda" / "adapter.safetensors", coda_tensors)
    (root / "coda" / "adapter_config.json").write_text(
        json.dumps(
            {
                "format": "exl3-mlx-deepseek-short-text-v1-wide1",
                "adapter_sha256": sha256_file(coda_path),
                "rank": rank,
                "alpha": alpha,
                "adapter_layers": [36],
                "targets": ["wkv"],
                "wo_a_groups": 8,
            }
        ),
        encoding="utf-8",
    )

    loop_meta = {
        "format": "sushi-dsv41-loop-v1",
        "core": [24, 36],
        "coda": [36, 37, 38, 39],
        "passes": 2,
        "entry_rank": 8,
        "hidden": 16,
        "hc_mult": 4,
        "lora_rank": rank,
        "lora_scale": alpha / float(rank),
        "entry_sha256": sha256_file(entry_path),
        "adapters": {
            "core": {"layers": [24], "adapter_sha256": sha256_file(core_path), "targets": ["wkv"]},
            "coda": {"layers": [36], "adapter_sha256": sha256_file(coda_path), "targets": ["wkv"]},
        },
    }
    (root / "loop.json").write_text(json.dumps(loop_meta, indent=2) + "\n", encoding="utf-8")
    return root


class TestVllmLoopAdapterBridge(unittest.TestCase):
    def test_key_mapping_covers_all_15_dsv41_projections_and_skips_pass_aux(self) -> None:
        self.assertEqual(
            map_peft_key_to_vllm_loop("model.layers.24.attn.wkv.lora_A.weight"),
            ("blocks.24.attn.linears.wkv.lora_a", True),
        )
        self.assertEqual(
            map_peft_key_to_vllm_loop("model.layers.24.attn.wo_a.g7.lora_B.weight"),
            ("blocks.24.attn.linears.wo_a.g7.lora_b", True),
        )
        self.assertEqual(
            map_peft_key_to_vllm_loop("model.layers.35.ffn.shared_experts.w2.lora_A.weight"),
            ("blocks.35.ffn.shared_experts.w2.lora_a", True),
        )
        self.assertEqual(
            map_peft_key_to_vllm_loop("blocks.24.attn.linears.wq_b.lora_b"),
            ("blocks.24.attn.linears.wq_b.lora_b", False),
        )
        self.assertIsNone(map_peft_key_to_vllm_loop("model.layers.24.attn.wkv.pass_1.lora_A.weight"))
        self.assertIsNone(map_peft_key_to_vllm_loop("model.layers.24.mlp.gate.pass_0_bias"))

    def test_convert_360_core_and_120_coda_keys_shapes_transpose_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vllm_bridge_syn_") as td:
            root = Path(td)
            ours_dir = _build_synthetic_ours_adapter(root / "ours", rank=32, alpha=64.0, use_full_dims=False)
            staging_dir = root / "staged"

            self.assertFalse(is_sushi_v1_adapter_dir(ours_dir))
            out_dir = prepare_vllm_loop_adapter_dir(ours_dir, staging_dir=staging_dir)
            self.assertEqual(out_dir, staging_dir)
            self.assertTrue(is_sushi_v1_adapter_dir(out_dir))

            # Verify loop.json schema & exact SHA-256 digests
            loop_meta = json.loads((out_dir / "loop.json").read_text(encoding="utf-8"))
            self.assertEqual(loop_meta["format"], "sushi-dsv41-loop-v1")
            self.assertEqual(loop_meta["core"], [24, 36])
            self.assertEqual(loop_meta["coda"], [36, 37, 38, 39])
            self.assertEqual(loop_meta["passes"], 2)
            self.assertEqual(loop_meta["lora_rank"], 32)
            self.assertAlmostEqual(loop_meta["lora_scale"], 2.0)
            self.assertEqual(loop_meta["entry_gate_mode"], "gated_rmsnorm")
            self.assertEqual(loop_meta["hc_mult"], 4)
            self.assertEqual(loop_meta["entry_sha256"], sha256_file(out_dir / "entry.safetensors"))
            self.assertEqual(loop_meta["entry_sha256"], sha256_file(ours_dir / "entry.safetensors"))

            # Verify 360 core + 120 coda tensors & adapter_config.json
            core_raw, _ = read_safetensors_raw(out_dir / "core" / "adapter.safetensors")
            coda_raw, _ = read_safetensors_raw(out_dir / "coda" / "adapter.safetensors")
            self.assertEqual(len(core_raw), 360)
            self.assertEqual(len(coda_raw), 120)

            core_cfg = json.loads((out_dir / "core" / "adapter_config.json").read_text(encoding="utf-8"))
            coda_cfg = json.loads((out_dir / "coda" / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(core_cfg["adapter_layers"], list(range(24, 36)))
            self.assertEqual(coda_cfg["adapter_layers"], [36, 37, 38, 39])
            self.assertEqual(core_cfg["targets"], _EXPECTED_SUSHI_TARGETS)
            self.assertEqual(coda_cfg["targets"], _EXPECTED_SUSHI_TARGETS)
            self.assertEqual(core_cfg["wo_a_groups"], 8)
            self.assertEqual(coda_cfg["wo_a_groups"], 8)
            self.assertEqual(core_cfg["adapter_sha256"], sha256_file(out_dir / "core" / "adapter.safetensors"))
            self.assertEqual(coda_cfg["adapter_sha256"], sha256_file(out_dir / "coda" / "adapter.safetensors"))
            self.assertEqual(loop_meta["adapters"]["core"]["adapter_sha256"], core_cfg["adapter_sha256"])
            self.assertEqual(loop_meta["adapters"]["coda"]["adapter_sha256"], coda_cfg["adapter_sha256"])

            # Verify exact transpose math: ((x @ A_peft^T) @ B_peft^T) * scale == ((x @ a_sushi) @ b_sushi) * scale
            orig_core, _ = read_safetensors_raw(ours_dir / "core" / "adapter_model.safetensors")
            a_orig_dt, a_orig_shp, a_orig_b = orig_core["model.layers.24.attn.wkv.lora_A.weight"]
            b_orig_dt, b_orig_shp, b_orig_b = orig_core["model.layers.24.attn.wkv.lora_B.weight"]
            a_new_dt, a_new_shp, a_new_b = core_raw["blocks.24.attn.linears.wkv.lora_a"]
            b_new_dt, b_new_shp, b_new_b = core_raw["blocks.24.attn.linears.wkv.lora_b"]

            self.assertEqual(a_orig_dt, "BF16")
            self.assertEqual(a_new_dt, "BF16")
            self.assertEqual(a_new_shp, [a_orig_shp[1], a_orig_shp[0]])
            self.assertEqual(b_new_shp, [b_orig_shp[1], b_orig_shp[0]])

            a_peft = bf16_bytes_to_f32(a_orig_b, a_orig_shp)  # [r, in]
            b_peft = bf16_bytes_to_f32(b_orig_b, b_orig_shp)  # [out, r]
            a_sushi = bf16_bytes_to_f32(a_new_b, a_new_shp)   # [in, r]
            b_sushi = bf16_bytes_to_f32(b_new_b, b_new_shp)   # [r, out]

            np.testing.assert_array_equal(a_sushi, a_peft.T)
            np.testing.assert_array_equal(b_sushi, b_peft.T)

            x = np.random.default_rng(123).normal(size=(5, a_orig_shp[1])).astype(np.float32)
            peft_delta = ((x @ a_peft.T) @ b_peft.T) * 2.0
            sushi_delta = ((x @ a_sushi) @ b_sushi) * 2.0
            np.testing.assert_allclose(sushi_delta, peft_delta, rtol=1e-6, atol=1e-6)

            # Re-running on staged output must pass through unchanged
            re_out = prepare_vllm_loop_adapter_dir(out_dir, staging_dir=root / "should_not_create")
            self.assertEqual(re_out, out_dir)
            self.assertFalse((root / "should_not_create").exists())

    def test_real_tmp_sft_tier1_pilot_matches_real_r5a_300_key_for_key_and_shape(self) -> None:
        required = (
            Path("/tmp/r5a_loop.json"),
            Path("/tmp/r5a_core_cfg.json"),
            Path("/tmp/r5a_core.safetensors"),
            Path("/tmp/ours_loop.json"),
            Path("/tmp/ours_entry.safetensors"),
            Path("/tmp/ours_core.safetensors"),
        )
        if not all(p.is_file() for p in required):
            self.skipTest("Reference /tmp/r5a_* and /tmp/ours_* files not present on this host")

        r5a_loop = json.loads(Path("/tmp/r5a_loop.json").read_text(encoding="utf-8"))
        r5a_core_cfg = json.loads(Path("/tmp/r5a_core_cfg.json").read_text(encoding="utf-8"))
        r5a_core_raw, _ = read_safetensors_raw("/tmp/r5a_core.safetensors")

        with tempfile.TemporaryDirectory(prefix="vllm_bridge_real_") as td:
            root = Path(td)
            ours_dir = root / "sft_tier1_pilot"
            (ours_dir / "core").mkdir(parents=True)
            (ours_dir / "coda").mkdir(parents=True)
            shutil.copy2("/tmp/ours_loop.json", ours_dir / "loop.json")
            shutil.copy2("/tmp/ours_entry.safetensors", ours_dir / "entry.safetensors")
            shutil.copy2("/tmp/ours_core.safetensors", ours_dir / "core" / "adapter_model.safetensors")

            # Construct matching 4-layer coda (L36..L39, 120 tensors) with exact r=32 dims
            coda_tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
            for lid in range(36, 40):
                for proj_name, in_d, out_d in _DSV41_PROJECTION_DIMS:
                    coda_tensors[f"model.layers.{lid}.{proj_name}.lora_A.weight"] = (
                        "BF16",
                        [32, in_d],
                        bytes(32 * in_d * 2),
                    )
                    coda_tensors[f"model.layers.{lid}.{proj_name}.lora_B.weight"] = (
                        "BF16",
                        [out_d, 32],
                        bytes(out_d * 32 * 2),
                    )
            write_safetensors_raw(ours_dir / "coda" / "adapter_model.safetensors", coda_tensors)

            staged = prepare_vllm_loop_adapter_dir(ours_dir, staging_dir=root / "staged")
            staged_loop = json.loads((staged / "loop.json").read_text(encoding="utf-8"))
            staged_core_cfg = json.loads((staged / "core" / "adapter_config.json").read_text(encoding="utf-8"))
            staged_core_raw, _ = read_safetensors_raw(staged / "core" / "adapter.safetensors")
            staged_coda_raw, _ = read_safetensors_raw(staged / "coda" / "adapter.safetensors")

            # 100% key-for-key match with real R5-A@300 (360 core tensors)
            self.assertEqual(len(staged_core_raw), 360)
            self.assertEqual(len(staged_coda_raw), 120)
            self.assertEqual(set(staged_core_raw.keys()), set(r5a_core_raw.keys()))

            # 100% shape-for-shape match (with rank=32 vs R5-A's rank=16)
            for key, (_dt_r5a, shp_r5a, _raw_r5a) in r5a_core_raw.items():
                _dt_ours, shp_ours, _raw_ours = staged_core_raw[key]
                if key.endswith(".lora_a"):
                    self.assertEqual(shp_ours, [shp_r5a[0], 32], f"shape mismatch for {key}")
                else:
                    self.assertEqual(shp_ours, [32, shp_r5a[1]], f"shape mismatch for {key}")

            # Exact loop.json & adapter_config.json schema parity with R5-A@300
            self.assertEqual(staged_loop["format"], r5a_loop["format"])
            self.assertEqual(staged_loop["core"], r5a_loop["core"])
            self.assertEqual(staged_loop["coda"], r5a_loop["coda"])
            self.assertEqual(staged_loop["hidden"], r5a_loop["hidden"])
            self.assertEqual(staged_loop["hc_mult"], r5a_loop["hc_mult"])
            self.assertEqual(staged_loop["lora_rank"], 32)
            self.assertAlmostEqual(staged_loop["lora_scale"], 2.0)
            self.assertEqual(staged_loop["entry_gate_mode"], "gated_rmsnorm")
            self.assertEqual(staged_loop["adapters"]["core"]["layers"], r5a_loop["adapters"]["core"]["layers"])
            self.assertEqual(staged_loop["adapters"]["core"]["targets"], r5a_loop["adapters"]["core"]["targets"])
            self.assertEqual(staged_loop["adapters"]["coda"]["layers"], r5a_loop["adapters"]["coda"]["layers"])
            self.assertEqual(staged_loop["adapters"]["coda"]["targets"], r5a_loop["adapters"]["coda"]["targets"])
            self.assertEqual(staged_core_cfg["targets"], r5a_core_cfg["targets"])
            self.assertEqual(staged_core_cfg["adapter_layers"], r5a_core_cfg["adapter_layers"])
            self.assertEqual(staged_core_cfg["wo_a_groups"], r5a_core_cfg["wo_a_groups"])
            self.assertEqual(staged_loop["entry_sha256"], sha256_file("/tmp/ours_entry.safetensors"))
            self.assertEqual(
                staged_core_cfg["adapter_sha256"],
                sha256_file(staged / "core" / "adapter.safetensors"),
            )

            # Spot-check exact transpose parity on real trained weights from /tmp/ours_core.safetensors
            orig_raw, _ = read_safetensors_raw("/tmp/ours_core.safetensors")
            for src_k, dst_k in (
                ("model.layers.24.attn.wkv.lora_A.weight", "blocks.24.attn.linears.wkv.lora_a"),
                ("model.layers.24.attn.wo_a.g3.lora_B.weight", "blocks.24.attn.linears.wo_a.g3.lora_b"),
                ("model.layers.35.ffn.shared_experts.w3.lora_A.weight", "blocks.35.ffn.shared_experts.w3.lora_a"),
            ):
                _d0, s0, b0 = orig_raw[src_k]
                _d1, s1, b1 = staged_core_raw[dst_k]
                np.testing.assert_array_equal(bf16_bytes_to_f32(b1, s1), bf16_bytes_to_f32(b0, s0).T)

    def test_passthrough_existing_sushi_v1_adapter_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vllm_bridge_r5a_") as td:
            root = Path(td)
            r5a_dir = _build_synthetic_sushi_r5a_adapter(root / "R5-A@300")
            staging_dir = root / "unused_staging"

            self.assertTrue(is_sushi_v1_adapter_dir(r5a_dir))
            result = prepare_vllm_loop_adapter_dir(r5a_dir, staging_dir=staging_dir)
            self.assertEqual(result, r5a_dir)
            self.assertFalse(staging_dir.exists())

            # Raw trainer checkpoint (`loop_config.json`) also passes through unchanged
            raw_ckpt = root / "raw_trainer_step_300"
            raw_ckpt.mkdir()
            (raw_ckpt / "loop_config.json").write_text('{"spec": {"lora_mode": "stem"}}', encoding="utf-8")
            self.assertTrue(is_sushi_v1_adapter_dir(raw_ckpt))
            self.assertEqual(prepare_vllm_loop_adapter_dir(raw_ckpt, staging_dir=staging_dir), raw_ckpt)
            self.assertFalse(staging_dir.exists())


class TestGatedRMSNormParityAndSitePatch(unittest.TestCase):
    def test_gated_rmsnorm_entry_exact_numerical_parity(self) -> None:
        rng = np.random.default_rng(42)
        t_len, hc, d_model = 7, 4, 64
        anchor = rng.normal(0.0, 1.5, size=(t_len, hc, d_model)).astype(np.float32)
        h_prev = rng.normal(0.0, 2.0, size=(t_len, hc, d_model)).astype(np.float32)
        gamma = rng.normal(0.0, 0.05, size=(hc, d_model)).astype(np.float32)
        norm_w = (1.0 + rng.normal(0.0, 0.02, size=(hc, d_model))).astype(np.float32)
        eps = 1e-6

        # Reference matching modal/models.py TorchRMSNormEntryGate.forward
        rms = 1.0 / np.sqrt(np.mean(h_prev ** 2, axis=-1, keepdims=True) + eps)
        expected = anchor + ((h_prev * rms) * norm_w) * gamma
        actual = gated_rmsnorm_entry_numpy(anchor, h_prev, gamma, norm_w, eps=eps)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

        # Zero-init gamma_gate must be bit-exact identity: out == anchor
        zero_out = gated_rmsnorm_entry_numpy(anchor, h_prev, np.zeros_like(gamma), norm_w, eps=eps)
        np.testing.assert_array_equal(zero_out, anchor)

        # Optional step_embed adds cleanly
        step_e = rng.normal(0.0, 0.01, size=(hc, d_model)).astype(np.float32)
        with_step = gated_rmsnorm_entry_numpy(anchor, h_prev, gamma, norm_w, eps=eps, step_embed=step_e)
        np.testing.assert_allclose(with_step, expected + step_e, rtol=1e-6, atol=1e-6)

        # 4D [B, T, hc, D] shape matches squeezed 3D [T, hc, D]
        out_4d = gated_rmsnorm_entry_numpy(anchor[None], h_prev[None], gamma, norm_w, eps=eps)
        np.testing.assert_allclose(out_4d[0], actual, rtol=0.0, atol=0.0)

        # Verify on real trained sft_tier1_pilot entry.safetensors when available
        ours_entry_path = Path("/tmp/ours_entry.safetensors")
        if ours_entry_path.is_file():
            eraw, _ = read_safetensors_raw(ours_entry_path)
            g_real = bf16_bytes_to_f32(eraw["entry_gate.gamma_gate"][2], eraw["entry_gate.gamma_gate"][1])
            nw_real = bf16_bytes_to_f32(eraw["entry_gate.norm_weight"][2], eraw["entry_gate.norm_weight"][1])
            a_big = rng.normal(0.0, 1.0, size=(3, 4, 5120)).astype(np.float32)
            h_big = rng.normal(0.0, 1.0, size=(3, 4, 5120)).astype(np.float32)
            y_real = gated_rmsnorm_entry_numpy(a_big, h_big, g_real, nw_real, eps=1e-6)
            self.assertEqual(y_real.shape, (3, 4, 5120))
            self.assertTrue(np.all(np.isfinite(y_real)))
            self.assertGreater(float(np.max(np.abs(y_real - a_big))), 1e-4)

    def test_site_patch_vllm_loop_package_and_idempotency(self) -> None:
        upstream_math = Path("/tmp/vllm_loop_math_ops.py")
        upstream_plugin = Path("/tmp/vllm_loop_plugin.py")

        with tempfile.TemporaryDirectory(prefix="vllm_loop_patch_") as td:
            pkg = Path(td) / "dsv41_loop"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")

            if upstream_math.is_file() and upstream_plugin.is_file():
                shutil.copy2(upstream_math, pkg / "math_ops.py")
                shutil.copy2(upstream_plugin, pkg / "plugin.py")
            else:
                # Minimal faithful fixture matching upstream dsv41_loop anchors
                (pkg / "math_ops.py").write_text(
                    textwrap.dedent(
                        """\
                        from __future__ import annotations
                        from dataclasses import dataclass
                        from pathlib import Path
                        import json
                        import torch
                        ENTRY_EPS: float = 1e-6
                        def entry_apply(
                            anchor: torch.Tensor,
                            s: torch.Tensor,
                            gs: torch.Tensor,
                            gm: torch.Tensor,
                            a: torch.Tensor,
                            b: torch.Tensor,
                            *,
                            zero_short_circuit: bool = False,
                            delta_rms_match: bool = False,
                        ) -> torch.Tensor:
                            if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
                                return anchor
                            return anchor
                        @dataclass
                        class WorkspaceEntryWeights:
                            gs: torch.Tensor  # [hc, D] fp32
                            gm: torch.Tensor  # [hc, D] fp32
                            a: torch.Tensor   # [2*D, r] fp32
                            b: torch.Tensor   # [r, D] fp32
                            is_zero: bool

                            def to(self, device: torch.device) -> WorkspaceEntryWeights:
                                return WorkspaceEntryWeights(
                                    gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
                                    gm=self.gm.to(device=device, dtype=torch.float32).contiguous(),
                                    a=self.a.to(device=device, dtype=torch.float32).contiguous(),
                                    b=self.b.to(device=device, dtype=torch.float32).contiguous(),
                                    is_zero=self.is_zero,
                                )

                            def anchor_only(self) -> WorkspaceEntryWeights:
                                \"\"\"Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`.\"\"\"
                                d = self.gs.shape[-1]
                                return self
                        @dataclass
                        class LoopAdapterBundle:
                            coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
                            delta_rms_match: bool = False
                            def zeroed(self):
                                z_entries = {
                                    q: WorkspaceEntryWeights(
                                        gs=torch.zeros_like(e.gs),
                                        gm=torch.zeros_like(e.gm),
                                        a=e.a.clone(),
                                        b=e.b.clone(),
                                        is_zero=True,
                                    )
                                    for q, e in self.entries.items()
                                }
                                return LoopAdapterBundle(
                                    delta_rms_match=self.delta_rms_match,
                                )
                        def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
                            meta = json.loads((export_dir / "loop.json").read_text())
                            et = {}
                            passes = int(meta["passes"])
                            entries: dict[int, WorkspaceEntryWeights] = {}
                            for q in range(1, passes):
                                gs = et[f"entry.p{q}.gs"].to(torch.float32)
                                gm = et[f"entry.p{q}.gm"].to(torch.float32)
                                a = et[f"entry.p{q}.a"].to(torch.float32)
                                b = et[f"entry.p{q}.b"].to(torch.float32)
                                is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
                                entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)
                            core_lora = {}
                            coda_lora = {}
                            return LoopAdapterBundle(
                                entry_rank=int(meta["entry_rank"]),
                                lora_rank=int(meta["lora_rank"]),
                                lora_scale=float(meta["lora_scale"]),
                                control=bool(meta.get("control", False)),
                                entries=entries,
                                core_lora=core_lora,
                                coda_lora=coda_lora,
                                delta_rms_match=bool(meta.get("delta_rms_match", False)),
                            )
                        """
                    ),
                    encoding="utf-8",
                )
                (pkg / "plugin.py").write_text(
                    textwrap.dedent(
                        """\
                        def run(anchor_h, s_curr, ew, bundle):
                            if True:
                                if True:
                                    if True:
                                        if True:
                                            pass_in = entry_apply(
                                                anchor_h,
                                                s_curr,
                                                ew.gs,
                                                ew.gm,
                                                ew.a,
                                                ew.b,
                                                zero_short_circuit=False,
                                                delta_rms_match=bundle.delta_rms_match,
                                            )
                            return pass_in
                        """
                    ),
                    encoding="utf-8",
                )
                # Fix indentation in minimal fixture to match upstream 20-space indent
                p_txt = (pkg / "plugin.py").read_text(encoding="utf-8").replace(
                    "                    " + "                    pass_in = entry_apply(",
                    "                    pass_in = entry_apply(",
                )
                (pkg / "plugin.py").write_text(
                    "def run(anchor_h, s_curr, ew, bundle):\n"
                    "    if True:\n"
                    "        if True:\n"
                    "            if True:\n"
                    "                if True:\n"
                    "                    pass_in = entry_apply(\n"
                    "                        anchor_h,\n"
                    "                        s_curr,\n"
                    "                        ew.gs,\n"
                    "                        ew.gm,\n"
                    "                        ew.a,\n"
                    "                        ew.b,\n"
                    "                        zero_short_circuit=False,\n"
                    "                        delta_rms_match=bundle.delta_rms_match,\n"
                    "                    )\n"
                    "    return pass_in\n",
                    encoding="utf-8",
                )

            # Run the exact shell site-patch command used in eval_vllm_image
            env = dict(os.environ)
            env["PYTHONPATH"] = td
            proc = subprocess.run(
                build_vllm_loop_site_patch_cmd(),
                shell=True,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(PATCH_MARKER, proc.stdout)

            patched_math = (pkg / "math_ops.py").read_text(encoding="utf-8")
            patched_plugin = (pkg / "plugin.py").read_text(encoding="utf-8")
            self.assertIn(PATCH_MARKER, patched_math)
            self.assertIn("def entry_apply_gated_rmsnorm(", patched_math)
            self.assertIn('entry_gate_mode == "gated_rmsnorm"', patched_math)
            self.assertIn(PATCH_MARKER, patched_plugin)
            self.assertIn("entry_gate_mode=", patched_plugin)

            # Both patched files must be valid Python AST
            ast.parse(patched_math)
            ast.parse(patched_plugin)

            # Idempotent on second call
            res2 = patch_vllm_loop_package(pkg)
            self.assertFalse(res2["math_ops_patched"])
            self.assertFalse(res2["plugin_patched"])

            # Verify patched entry_apply_gated_rmsnorm math executes identically to gated_rmsnorm_entry_numpy
            class _MiniTensor:
                def __init__(self, arr: np.ndarray):
                    self.arr = np.asarray(arr, dtype=np.float32)
                    self.shape = self.arr.shape
                    self.dtype = "float32"
                    self.device = "cpu"

                def to(self, *args: Any, **kwargs: Any) -> "_MiniTensor":
                    return _MiniTensor(self.arr.copy())

                def pow(self, exp: int) -> "_MiniTensor":
                    return _MiniTensor(self.arr ** exp)

                def mean(self, dim: int = -1, keepdim: bool = False) -> "_MiniTensor":
                    return _MiniTensor(np.mean(self.arr, axis=dim, keepdims=keepdim, dtype=np.float32))

                def __add__(self, other: Any) -> "_MiniTensor":
                    o = other.arr if isinstance(other, _MiniTensor) else other
                    return _MiniTensor(self.arr + o)

                def __mul__(self, other: Any) -> "_MiniTensor":
                    o = other.arr if isinstance(other, _MiniTensor) else other
                    return _MiniTensor(self.arr * o)

            fake_torch = types.SimpleNamespace(
                Tensor=_MiniTensor,
                float32="float32",
                rsqrt=lambda x: _MiniTensor(1.0 / np.sqrt(x.arr)),
                count_nonzero=lambda x: int(np.count_nonzero(x.arr)),
            )
            # Extract and execute entry_apply_gated_rmsnorm from patched math_ops.py
            tree = ast.parse(patched_math)
            fn_node = next(
                n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "entry_apply_gated_rmsnorm"
            )
            mod_ns: Dict[str, Any] = {"torch": fake_torch, "ENTRY_EPS": 1e-6}
            exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<patched>", "exec"), mod_ns)

            rng = np.random.default_rng(99)
            a_np = rng.normal(size=(4, 4, 32)).astype(np.float32)
            s_np = rng.normal(size=(4, 4, 32)).astype(np.float32)
            g_np = rng.normal(0.0, 0.02, size=(4, 32)).astype(np.float32)
            nw_np = (1.0 + rng.normal(0.0, 0.01, size=(4, 32))).astype(np.float32)

            got = mod_ns["entry_apply_gated_rmsnorm"](
                _MiniTensor(a_np), _MiniTensor(s_np), _MiniTensor(g_np), _MiniTensor(nw_np)
            ).arr
            ref = gated_rmsnorm_entry_numpy(a_np, s_np, g_np, nw_np, eps=1e-6)
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


class TestEvalRunnerBridgeAndImageWiring(unittest.TestCase):
    def test_eval_vllm_image_includes_ifeval_test6_and_site_patch(self) -> None:
        steps_joined = " ".join(getattr(eval_vllm_image, "steps", []))
        self.assertIn(_IFEVAL_PACKAGE_SPEC, steps_joined)
        self.assertIn("git+https://github.com/josejg/instruction_following_eval", steps_joined)
        self.assertIn("livecodebench/code_generation_lite", _LCB_TEST6_DOWNLOAD_CMD)
        self.assertIn("/opt/dsv41-loop-eval/bench_data/test6.jsonl", _LCB_TEST6_DOWNLOAD_CMD)
        self.assertIn(_LCB_TEST6_DOWNLOAD_CMD, _VLLM_LOOP_INSTALL_CMD)
        self.assertIn("zlib.decompress", _VLLM_LOOP_INSTALL_CMD)

    def test_execute_endpoint_eval_lifecycle_bridges_ours_and_passes_through_sushi(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_bridge_lc_") as td:
            root = Path(td)
            ours_dir = _build_synthetic_ours_adapter(root / "sft_tier1_pilot", rank=32, alpha=64.0)
            r5a_dir = _build_synthetic_sushi_r5a_adapter(root / "R5-A@300")
            results_root = root / "results"

            for label, adapter_dir, expect_converted in (
                ("ours_t2", ours_dir, True),
                ("r5a_t2", r5a_dir, False),
            ):
                env_dump = root / f"{label}_env.json"
                ready_flag = root / f"{label}.ready"
                srv_py = root / f"{label}_srv.py"
                srv_py.write_text(
                    textwrap.dedent(
                        f"""\
                        import json, os, signal, sys, time
                        from pathlib import Path
                        Path({str(env_dump)!r}).write_text(
                            json.dumps({{"DSV41_LOOP_DIR": os.environ.get("DSV41_LOOP_DIR", "")}}),
                            encoding="utf-8",
                        )
                        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
                        Path({str(ready_flag)!r}).write_text("ok", encoding="utf-8")
                        while True:
                            time.sleep(0.05)
                        """
                    ),
                    encoding="utf-8",
                )

                spec = {
                    "engine": "vllm_loop",
                    "env": {"DSV41_LOOP_DIR": str(adapter_dir)},
                    "command": [sys.executable, str(srv_py)],
                }
                res = execute_endpoint_eval_lifecycle(
                    spec,
                    [sys.executable, "-c", "print('eval ok')"],
                    profile_name=label,
                    results_root=results_root,
                    startup_timeout_s=10.0,
                    initial_poll_interval_s=0.02,
                    max_poll_interval_s=0.1,
                    shutdown_grace_s=1.0,
                    health_check_fn=lambda _u, _t, rf=ready_flag: rf.exists(),
                )
                self.assertTrue(res["passed"])
                seen_dir = Path(json.loads(env_dump.read_text(encoding="utf-8"))["DSV41_LOOP_DIR"])
                self.assertEqual(str(seen_dir), res["prepared_loop_dir"])
                if expect_converted:
                    self.assertNotEqual(seen_dir.resolve(), adapter_dir.resolve())
                    self.assertTrue((seen_dir / "core" / "adapter.safetensors").is_file())
                    self.assertTrue((seen_dir / "coda" / "adapter.safetensors").is_file())
                    meta = json.loads((seen_dir / "loop.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["format"], "sushi-dsv41-loop-v1")
                    self.assertEqual(meta["entry_gate_mode"], "gated_rmsnorm")
                else:
                    self.assertEqual(seen_dir.resolve(), adapter_dir.resolve())


if __name__ == "__main__":
    unittest.main()
