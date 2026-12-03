"""Preflight verification tests for Modal custom looped-model training pipelines.

Verifies:
  1. Zero ``NotImplementedError`` across ALL training & distillation apps
     (``precompute_l20.py``, ``train_sft.py``, ``train_rlvr.py``, ``distill_mtp.py``).
  2. Exact FP8 blockwise (``weight_scale_inv``) and OCP MXFP4 (E2M1 + UE8M0) dequantization math,
     plus 196B Engram CPU offload key detection.
  3. Canonical adapter export (``loop.json``, ``entry.safetensors``,
     ``core/adapter_config.json`` + ``core/adapter_model.safetensors``,
     ``coda/adapter_config.json`` + ``coda/adapter_model.safetensors``, optional ``router/``)
     validated DIRECTLY by ``flare/packager/package_loop.py`` (``validate_adapter_directory`` +
     ``package_loop_runtime`` + ``verify_loop_runtime_package``) AND ``vllm_loop`` contract.
  4. Tier 1 custom looped SFT pilot (``--tier 1``, ``<= $300``, no ``--tier2-approved`` needed)
     vs Tier 2 scaled SFT & RLVR (gated behind ``--tier2-approved``, ``<= $2,500``).
  5. Modal 1.7.0 compatibility: ``/app/ds41_modal`` mount, ``PYTHONPATH``, ``app.run()``,
     ``@app.local_entrypoint()``, and curated HuggingFace dataset normalization.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flare.packager.package_loop import (
    package_loop_runtime,
    validate_adapter_directory,
    verify_loop_runtime_package,
)
from flare.reference.config import DS41ModelConfig

from modal._sdk import _StubApp
from modal.distill_mtp import distill_image
from modal.precompute_l20 import (
    CURATED_HF_DATASET_SOURCES,
    build_mixed_replay_schedule,
    build_replay_prompts,
    extract_prompt_and_completion,
    precompute_image,
)
from modal.train_rlvr import (
    app as rlvr_app,
    grade_rlvr_rollout,
    load_verifiable_rlvr_tasks,
    rlvr_image,
)
from modal.train_sft import (
    SFTTrainConfig,
    app as sft_app,
    estimate_sft_cost_and_vram,
    sft_image,
)
from modal.weights_io import (
    DEFAULT_CORE_TARGET_MODULES,
    dequantize_fp8_blockwise_numpy,
    dequantize_mxfp4_numpy,
    export_loop_adapter_checkpoint,
    is_engram_weight_key,
    validate_exported_adapter_dir,
)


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


class TestZeroNotImplementedAndModal170TrainingApps(unittest.TestCase):
    ALL_TRAINING_APPS = (
        "modal/precompute_l20.py",
        "modal/train_sft.py",
        "modal/train_rlvr.py",
        "modal/distill_mtp.py",
    )

    def test_zero_not_implemented_errors_in_all_training_apps(self) -> None:
        for rel in self.ALL_TRAINING_APPS:
            path = _REPO_ROOT / rel
            src = path.read_text(encoding="utf-8")
            self.assertNotIn("NotImplementedError", src, f"NotImplementedError left in {rel}")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Raise) and node.exc is not None:
                    self.assertNotIn("NotImplementedError", ast.dump(node.exc))

    def test_modal_170_images_mounts_and_entrypoints_for_all_trainers(self) -> None:
        for name, img in (
            ("precompute_image", precompute_image),
            ("sft_image", sft_image),
            ("rlvr_image", rlvr_image),
            ("distill_image", distill_image),
        ):
            steps_joined = " ".join(getattr(img, "steps", []))
            self.assertIn("->/app/ds41_modal", steps_joined, f"{name} missing /app/ds41_modal mount")
            self.assertIn("PYTHONPATH", steps_joined, f"{name} missing PYTHONPATH")
            self.assertIn("huggingface_hub[hf_xet]>=1.0.0", steps_joined, f"{name} missing hf_xet")
            self.assertIn("datasets>=3.0.0", steps_joined, f"{name} missing datasets")
            self.assertIn("safetensors>=0.4.5", steps_joined, f"{name} missing safetensors")
            self.assertIn("entrypoint:[]", steps_joined, f"{name} missing entrypoint:[]")

        for name, modal_app in (("train_sft", sft_app), ("train_rlvr", rlvr_app)):
            if isinstance(modal_app, _StubApp):
                self.assertIn("modal_entrypoint", modal_app.local_entrypoints, f"{name} missing @app.local_entrypoint")
                with modal_app.run() as active:
                    self.assertIs(active, modal_app)

        for rel in ("modal/train_sft.py", "modal/train_rlvr.py"):
            src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("app.run()", src, f"{rel} must hydrate via app.run()")
            self.assertIn("@app.local_entrypoint()", src, f"{rel} missing @app.local_entrypoint()")
            self.assertIn("Path(\"/app/ds41_modal\")", src, f"{rel} missing /app/ds41_modal fallback")


class TestQuantizationDequantAndEngramOffload(unittest.TestCase):
    def test_fp8_blockwise_dequantization_handles_non_divisible_blocks(self) -> None:
        # 5x6 matrix with 2x2 block scales (3x3 block grid)
        w = np.ones((5, 6), dtype=np.float32) * 2.0
        scales = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)
        out = dequantize_fp8_blockwise_numpy(w, scales, block_size=(2, 2))
        self.assertEqual(out.shape, (5, 6))
        self.assertAlmostEqual(float(out[0, 0]), 2.0)
        self.assertAlmostEqual(float(out[0, 2]), 4.0)
        self.assertAlmostEqual(float(out[2, 4]), 12.0)
        self.assertAlmostEqual(float(out[4, 5]), 18.0)

    def test_ocp_mxfp4_e2m1_ue8m0_exact_values(self) -> None:
        # Pack nibbles: low=2 (1.0), high=7 (6.0) -> byte = (7 << 4) | 2 = 0x72
        # low=10 (-1.0), high=15 (-6.0) -> byte = (15 << 4) | 10 = 0xFA
        packed = np.zeros((1, 32), dtype=np.uint8)  # 64 unpacked values (2 blocks of 32)
        packed[0, 0] = 0x72
        packed[0, 16] = 0xFA
        # Block 0 scale exponent 128 -> 2^(128-127) = 2.0; Block 1 exponent 126 -> 2^-1 = 0.5
        scales = np.array([[128, 126]], dtype=np.uint8)
        out = dequantize_mxfp4_numpy(packed, scales, block_size=32)
        self.assertEqual(out.shape, (1, 64))
        self.assertAlmostEqual(float(out[0, 0]), 1.0 * 2.0, places=6)
        self.assertAlmostEqual(float(out[0, 1]), 6.0 * 2.0, places=6)
        self.assertAlmostEqual(float(out[0, 32]), -1.0 * 0.5, places=6)
        self.assertAlmostEqual(float(out[0, 33]), -6.0 * 0.5, places=6)

    def test_engram_cpu_offload_key_detection(self) -> None:
        self.assertTrue(is_engram_weight_key("model.layers.1.engram.embed.weight"))
        self.assertTrue(is_engram_weight_key("model.layers.14.engram.embed.weight_packed"))
        self.assertTrue(is_engram_weight_key("model.layers.14.engram.hash_table.scales"))
        self.assertFalse(is_engram_weight_key("model.layers.24.self_attn.q_proj.weight"))
        self.assertFalse(is_engram_weight_key("model.layers.24.mlp.experts.0.gate_proj.weight"))


class TestCanonicalAdapterExportCrossCompatibility(unittest.TestCase):
    def test_exported_adapter_validates_and_packages_with_flare_packager_and_vllm_loop(self) -> None:
        tiny_cfg = DS41ModelConfig.tiny(hidden_size=16, num_heads=4, vocab_size=32, num_routed_experts=4, top_k_experts=2)
        d = tiny_cfg.hidden_size
        r = 4
        rng = np.random.default_rng(123)

        entry_tensors = {
            "entry_gate.gamma_gate": np.zeros((4, d), dtype=np.float32),
            "entry_gate.norm_weight": np.ones((4, d), dtype=np.float32),
            "entry_gate.pass_step_embeddings": np.zeros((2, 4, d), dtype=np.float32),
        }
        core_tensors: Dict[str, np.ndarray] = {}
        for l_idx in range(24, 36):
            for mod in DEFAULT_CORE_TARGET_MODULES:
                core_tensors[f"model.layers.{l_idx}.{mod}.lora_A.weight"] = rng.normal(0, 0.05, size=(r, d)).astype(np.float32)
                core_tensors[f"model.layers.{l_idx}.{mod}.lora_B.weight"] = np.zeros((d, r), dtype=np.float32)

        coda_tensors: Dict[str, np.ndarray] = {}
        for l_idx in range(36, 40):
            for mod in DEFAULT_CORE_TARGET_MODULES:
                coda_tensors[f"model.layers.{l_idx}.{mod}.lora_A.weight"] = rng.normal(0, 0.05, size=(r, d)).astype(np.float32)
                coda_tensors[f"model.layers.{l_idx}.{mod}.lora_B.weight"] = np.zeros((d, r), dtype=np.float32)

        router_tensors: Dict[str, np.ndarray] = {}
        for l_idx in range(24, 36):
            for p_idx in range(3):
                router_tensors[f"model.layers.{l_idx}.mlp.gate.pass_{p_idx}_bias"] = np.zeros((4,), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "custom_adapter"
            report = export_loop_adapter_checkpoint(
                adapter_dir,
                adapter_id="ds41-custom-pilot",
                entry_tensors=entry_tensors,
                core_lora_tensors=core_tensors,
                coda_lora_tensors=coda_tensors,
                core_lora_rank=r,
                core_lora_alpha=float(r * 2),
                hidden_size=d,
                max_loop_depth=3,
                router_tensors=router_tensors,
                router_lora_rank=2,
                router_lora_alpha=2.0,
                pass_step_embeddings=True,
            )

            # 1. Verify vllm_loop PEFT + loop.json layout
            ok, errs = validate_exported_adapter_dir(adapter_dir)
            self.assertTrue(ok, errs)
            self.assertIn("core/adapter_config.json", report["files_sha256"])
            self.assertIn("coda/adapter_config.json", report["files_sha256"])
            self.assertIn("router/router_adapter.safetensors", report["files_sha256"])

            core_peft = json.loads((adapter_dir / "core" / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(core_peft["peft_type"], "LORA")
            self.assertEqual(core_peft["r"], r)
            self.assertEqual(core_peft["layers_to_transform"], list(range(24, 36)))

            # 2. Cross-verify DIRECTLY against flare/packager/package_loop.py!
            adapter_cfg, entry_t, core_t, coda_t, _ = validate_adapter_directory(adapter_dir, model_cfg=tiny_cfg)
            self.assertEqual(adapter_cfg.adapter_id, "ds41-custom-pilot")
            self.assertEqual(tuple(entry_t["entry_gate.gamma_gate"].shape), (4, d))
            self.assertIn("model.layers.24.mlp.gate.pass_1_bias", core_t)
            self.assertIn("model.layers.36.self_attn.q_proj.lora_A.weight", coda_t)

            # 3. Full Flare Kitchen package + Ed25519 sign + offline verify!
            test_seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            pkg_dir = Path(tmp) / "flare_pkg"
            bundle = package_loop_runtime(
                adapter_dir=adapter_dir,
                output_dir=pkg_dir,
                signing_seed=test_seed,
                coda_mode="dual",
                model_cfg=tiny_cfg,
            )
            ver = verify_loop_runtime_package(bundle.manifest_path, bundle.publisher_keys_path, bundle.trust_store_path)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["adapter_id"], "ds41-custom-pilot")


class TestTier1PilotSFTAndDatasets(unittest.TestCase):
    def test_tier1_custom_sft_pilot_fits_under_300_without_tier2_flag(self) -> None:
        # 2x H200, 400 steps, r=16 -> ~$40, fits in VRAM, no --tier2-approved needed
        proc = _run_cli("modal/train_sft.py", ["--tier", "1", "--dry-run", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["tier"], 1)
        self.assertEqual(data["config"]["num_gpus"], 2)
        self.assertEqual(data["config"]["lora_rank"], 16)
        self.assertTrue(data["cost_estimate"]["within_budget"])
        self.assertLessEqual(data["cost_estimate"]["total_usd"], 300.0)
        self.assertTrue(data["vram_budget"]["fits"])
        self.assertEqual(data["export_adapter_path"], "/vol/checkpoints/sft_tier1_pilot/adapter")

        # 1x H200 pilot also fits in VRAM and <= $300
        cfg_1gpu = SFTTrainConfig(
            tier=1,
            run_name="pilot_1gpu",
            num_gpus=1,
            max_steps=400,
            seq_len=4096,
            lora_rank=16,
            router_lora_rank=0,
            depth_probs=(0.15, 0.85, 0.0),
        )
        est, vram, params = estimate_sft_cost_and_vram(cfg_1gpu)
        self.assertTrue(est.within_budget)
        self.assertLessEqual(est.total_usd, 100.0)
        self.assertTrue(vram.fits, vram)
        self.assertTrue(params["within_tier1_pilot_band"])

        # Non-dry-run Tier 1 pilot does NOT fail with TierApprovalError; fails on DS41_ALLOW_PAID_MODAL=1 instead!
        blocked = _run_cli("modal/train_sft.py", ["--tier", "1", "--max-steps", "100"])
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("DS41_ALLOW_PAID_MODAL=1", blocked.stderr)
        self.assertNotIn("TierApprovalError", blocked.stderr)

    def test_precompute_curated_hf_dataset_normalization_and_missing_jsonl_fail_fast(self) -> None:
        self.assertEqual(
            set(CURATED_HF_DATASET_SOURCES.keys()),
            {"coding", "tool_calling", "json_structured", "general_instruct"},
        )
        p1, c1 = extract_prompt_and_completion(
            {"messages": [{"role": "user", "content": "Solve LIS"}, {"role": "assistant", "content": "Use bisect"}]}
        )
        self.assertIn("Solve LIS", p1)
        self.assertEqual(c1, "Use bisect")

        p2, c2 = extract_prompt_and_completion(
            {"query": "Find docs", "tools": [{"name": "search"}], "answers": [{"name": "search", "arguments": {}}]}
        )
        self.assertIn("Find docs", p2)
        self.assertIn("search", c2)

        schedule = build_mixed_replay_schedule(8, seed=42)
        with self.assertRaises(FileNotFoundError):
            build_replay_prompts(schedule, prompts_path=Path("/nonexistent/prompts.jsonl"), require_prompts_path=True)

    def test_rlvr_builtin_verifiable_tasks_and_grading(self) -> None:
        tasks = load_verifiable_rlvr_tasks(tasks_file=None, hf_token=None, max_hf_tasks=0)
        self.assertGreaterEqual(len(tasks), 3)
        py_task = next(t for t in tasks if t["task_id"] == "py_lis_length")
        good_resp = (
            "<think>Use patience sorting with bisect_left.</think>\n"
            "```python\nimport bisect\ndef lis_length(nums):\n"
            "    tails = []\n"
            "    for x in nums:\n"
            "        i = bisect.bisect_left(tails, x)\n"
            "        if i == len(tails): tails.append(x)\n"
            "        else: tails[i] = x\n"
            "    return len(tails)\n```"
        )
        g = grade_rlvr_rollout(py_task, good_resp, num_tokens=120, target_budget=8192)
        self.assertTrue(g["passed"])
        self.assertAlmostEqual(g["reward"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
