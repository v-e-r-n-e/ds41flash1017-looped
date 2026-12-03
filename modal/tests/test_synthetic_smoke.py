"""Synthetic forward/backward smoke tests and functional unit tests for Modal pipelines."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.distill_mtp import (
    compute_topk_kl_ce_loss_and_grad,
    run_synthetic_mtp_smoke_test,
)
from modal.eval_runner import (
    EvalRunnerConfig,
    build_server_launch_spec,
    eval_flare_image,
    eval_vllm_image,
    select_remote_eval_entrypoint,
)
from modal.models import (
    SyntheticRecurrentConsumer,
    Tier2AdapterConfig,
    apply_loopcd_hidden,
    estimate_tier2_adapter_params,
    export_adapter_loop_json,
)
from modal.precompute_l20 import (
    build_mixed_replay_schedule,
    run_local_synthetic_precompute,
    validate_domain_mix,
)
from modal.train_rlvr import (
    compute_dapo_surrogate_loss_and_dlogp,
    compute_grpo_dapo_advantages,
    compute_length_efficiency_reward,
    evaluate_format_penalty,
    run_synthetic_rlvr_smoke_test,
    verify_json_tool_schema,
    verify_python_unit_tests,
)
from modal.train_sft import SFTTrainConfig, run_synthetic_sft_smoke_test
from modal.volume_stage import stage_local_directory_resumable, validate_manifest


class TestVolumeStageResumableAndManifest(unittest.TestCase):
    def test_resumable_staging_and_checksum_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_base = root / "src_base"
            src_adapter = root / "src_adapter"
            dest = root / "vol_weights"

            src_base.mkdir()
            (src_base / "config.json").write_text('{"hidden_size": 5120}', encoding="utf-8")
            (src_base / "shard-0001.bin").write_bytes(b"fake-weight-bytes-0001")

            (src_adapter / "core").mkdir(parents=True)
            (src_adapter / "coda").mkdir(parents=True)
            (src_adapter / "loop.json").write_text('{"core_layers": [24, 35]}', encoding="utf-8")
            (src_adapter / "entry.safetensors").write_bytes(b"zero-init-entry")
            (src_adapter / "core" / "lora.bin").write_bytes(b"core-lora")
            (src_adapter / "coda" / "lora.bin").write_bytes(b"coda-lora")

            # First run copies everything and writes verified manifest
            m1 = stage_local_directory_resumable(
                source_map={"base_model": src_base, "loop_adapter": src_adapter},
                dest_root=dest,
            )
            self.assertGreater(m1.artifacts["loop_adapter"]["copied_this_run"], 0)
            ok, errs = validate_manifest(dest)
            self.assertTrue(ok, errs)

            # Second run resumes and skips already-verified files
            m2 = stage_local_directory_resumable(
                source_map={"base_model": src_base, "loop_adapter": src_adapter},
                dest_root=dest,
            )
            self.assertEqual(m2.artifacts["loop_adapter"]["copied_this_run"], 0)
            self.assertGreater(m2.artifacts["loop_adapter"]["skipped_verified"], 0)

            # Corrupt a staged file and verify manifest validation catches SHA-256 mismatch
            corrupted = dest / m2.artifacts["loop_adapter"]["target_subdir"] / "entry.safetensors"
            corrupted.write_bytes(b"CORRUPTED-BYTES")
            ok_after, errs_after = validate_manifest(dest)
            self.assertFalse(ok_after)
            self.assertTrue(any("mismatch" in e for e in errs_after))


class TestPrecomputeL20(unittest.TestCase):
    def test_enforces_15_percent_mixed_replay(self) -> None:
        bad_mix = {
            "coding": 0.75,
            "tool_calling": 0.10,
            "json_structured": 0.10,
            "general_instruct": 0.05,  # < 15% floor
        }
        with self.assertRaises(ValueError):
            validate_domain_mix(bad_mix)

        schedule = build_mixed_replay_schedule(100)
        general_count = sum(1 for r in schedule if r["domain"] == "general_instruct")
        self.assertGreaterEqual(general_count, 15)

    def test_sharded_resumable_l20_precompute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "l20_cache"
            # Step 1: write only 2 shards
            r1 = run_local_synthetic_precompute(out, num_samples=20, seq_len=16, shard_size=8, max_steps=2)
            self.assertEqual(r1["shards_written"], 2)
            self.assertEqual(r1["total_shards"], 3)

            # Step 2: resume and finish remaining shard while skipping the 2 verified shards
            r2 = run_local_synthetic_precompute(out, num_samples=20, seq_len=16, shard_size=8, max_steps=5)
            self.assertEqual(r2["shards_skipped"], 2)
            self.assertEqual(r2["shards_written"], 1)
            self.assertEqual(r2["completed_shards"], 3)

            manifest = json.loads((out / "l20_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["full_scale_bytes_per_token"], 40960)


class TestMTPDistillationSmoke(unittest.TestCase):
    def test_topk_kl_ce_analytical_gradient_matches_finite_diff(self) -> None:
        rng = np.random.default_rng(7)
        s = rng.normal(0.0, 0.5, size=(4, 12))
        t = rng.normal(0.0, 0.5, size=(4, 12))
        y = np.array([1, 3, 5, 7], dtype=np.int64)

        _, _, _, grad = compute_topk_kl_ce_loss_and_grad(
            s, t, y, top_k=6, temperature=1.5, kl_weight=0.85, ce_weight=0.15
        )
        eps = 1e-6
        num_grad = np.zeros_like(s)
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                s_pos = s.copy()
                s_pos[i, j] += eps
                s_neg = s.copy()
                s_neg[i, j] -= eps
                l_pos, _, _, _ = compute_topk_kl_ce_loss_and_grad(
                    s_pos, t, y, top_k=6, temperature=1.5, kl_weight=0.85, ce_weight=0.15
                )
                l_neg, _, _, _ = compute_topk_kl_ce_loss_and_grad(
                    s_neg, t, y, top_k=6, temperature=1.5, kl_weight=0.85, ce_weight=0.15
                )
                num_grad[i, j] = (l_pos - l_neg) / (2.0 * eps)

        max_err = float(np.max(np.abs(grad - num_grad)))
        self.assertLess(max_err, 1e-6, f"Analytical vs finite-diff max err: {max_err}")

    def test_synthetic_dspark_k7_distillation_smoke(self) -> None:
        res = run_synthetic_mtp_smoke_test(steps=30, batch_size=32, mtp_k=7)
        self.assertTrue(res["all_grad_norms_finite"])
        self.assertTrue(res["loss_decreased"])
        self.assertGreater(
            res["acceptance_after"]["overall_token_accept_rate"],
            res["acceptance_before"]["overall_token_accept_rate"],
        )
        self.assertEqual(len(res["acceptance_after"]["per_horizon_accept_rate"]), 7)
        self.assertEqual(
            set(res["acceptance_after"]["domain_accept_rate"].keys()),
            {"coding", "tool_use", "json", "prose"},
        )


class TestTier2ModelsAndSFTSmoke(unittest.TestCase):
    def test_tier2_adapter_capacity_300m_to_600m(self) -> None:
        for rank, router_rank in ((64, 32), (96, 48), (128, 64)):
            cfg = Tier2AdapterConfig(lora_rank=rank, router_lora_rank=router_rank)
            cfg.validate()
            info = estimate_tier2_adapter_params(cfg)
            self.assertTrue(
                info["within_tier2_band_300m_600m"],
                f"rank={rank} produced {info['total_params_m']}M params (outside 300M-600M)",
            )
            loop_meta = export_adapter_loop_json(cfg)
            self.assertTrue(loop_meta["pass_conditioned_moe_router"]["enabled"])
            self.assertEqual(loop_meta["core_layers"], [24, 35])
            self.assertEqual(loop_meta["coda_layers"], [36, 39])

    def test_loopcd_hidden_formula(self) -> None:
        h_r = np.array([[2.0, 4.0]])
        h_prev = np.array([[1.0, 1.0]])
        np.testing.assert_allclose(apply_loopcd_hidden(h_r, h_prev, omega=0.0), h_r)
        np.testing.assert_allclose(apply_loopcd_hidden(h_r, h_prev, omega=0.3), [[2.3, 4.9]])

    def test_sft_rejects_replay_below_15_percent(self) -> None:
        bad = SFTTrainConfig(replay_ratio=0.10)
        with self.assertRaises(ValueError):
            bad.validate()

    def test_synthetic_sft_forward_backward_pass_conditioned_lora_and_router(self) -> None:
        res = run_synthetic_sft_smoke_test(steps=24, batch_size=20, replay_ratio=0.15)
        self.assertEqual(res["t1_parity_before"], 0.0)
        self.assertEqual(res["t1_parity_after"], 0.0)
        self.assertTrue(res["all_grad_norms_finite"])
        self.assertTrue(res["t2_loss_decreased"])
        self.assertTrue(res["t3_loss_decreased"])
        self.assertGreaterEqual(res["min_replay_share"], 0.15)
        # Verify randomized depth covered T in {1, 2, 3}
        self.assertGreater(res["depth_counts"][1], 0)
        self.assertGreater(res["depth_counts"][2], 0)
        self.assertGreater(res["depth_counts"][3], 0)
        # Pass-conditioned router & Core LoRA actually learned distinct pass-1 vs pass-2 deltas
        self.assertGreater(res["router_pass_delta_norm"], 0.0)
        self.assertGreater(res["core_lora_pass_delta_norm"], 0.0)


class TestRLVRRewardsAndGRPODAPOSmoke(unittest.TestCase):
    def test_exact_length_efficiency_reward_formula(self) -> None:
        # Under target budget -> zero length penalty
        r_under = compute_length_efficiency_reward(
            1.0, tokens=7000, target_budget=8192, lambda_len=1e-4, lambda_format=0.25, format_penalty=0.0
        )
        self.assertAlmostEqual(r_under, 1.0, places=8)

        # Over target budget by 2000 tokens + format_penalty=0.4
        r_over = compute_length_efficiency_reward(
            1.0, tokens=10192, target_budget=8192, lambda_len=1e-4, lambda_format=0.25, format_penalty=0.4
        )
        expected = 1.0 - (1e-4 * 2000) - (0.25 * 0.4)  # 1.0 - 0.2 - 0.1 = 0.7
        self.assertAlmostEqual(r_over, expected, places=8)

    def test_format_penalty_evaluation(self) -> None:
        pen_ok, _ = evaluate_format_penalty("<think>brief check</think>\n42", require_think_tags=True)
        self.assertEqual(pen_ok, 0.0)

        pen_unclosed, diag = evaluate_format_penalty("<think>never closed", require_think_tags=True)
        self.assertGreater(pen_unclosed, 0.5)
        self.assertTrue(any("mismatched" in i for i in diag["issues"]))

    def test_python_unit_test_verifier(self) -> None:
        pass_res = verify_python_unit_tests("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5")
        self.assertTrue(pass_res["passed"])
        self.assertEqual(pass_res["r_correctness"], 1.0)

        fail_res = verify_python_unit_tests("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5")
        self.assertFalse(fail_res["passed"])
        self.assertEqual(fail_res["r_correctness"], 0.0)

        timeout_res = verify_python_unit_tests("import time\ntime.sleep(5)\n", "assert True", timeout_sec=0.3)
        self.assertFalse(timeout_res["passed"])
        self.assertTrue(timeout_res["timed_out"])

    def test_json_tool_schema_verifier(self) -> None:
        schema = {
            "type": "object",
            "required": ["tool", "args"],
            "additionalProperties": False,
            "properties": {
                "tool": {"type": "string", "enum": ["calendar.create", "shell.exec"]},
                "args": {
                    "type": "object",
                    "required": ["limit"],
                    "properties": {"limit": {"type": "integer"}},
                },
            },
        }
        good = verify_json_tool_schema('{"tool": "calendar.create", "args": {"limit": 5}}', schema)
        self.assertTrue(good["passed"], good["errors"])

        bad_bool_as_int = verify_json_tool_schema('{"tool": "calendar.create", "args": {"limit": true}}', schema)
        self.assertFalse(bad_bool_as_int["passed"])

        bad_extra = verify_json_tool_schema('{"tool": "calendar.create", "args": {"limit": 5}, "x": 1}', schema)
        self.assertFalse(bad_extra["passed"])

    def test_grpo_dapo_advantages_and_clip_higher(self) -> None:
        # Zero-variance group skipped under DAPO dynamic sampling
        adv_zero, skipped = compute_grpo_dapo_advantages(np.array([1.0, 1.0, 1.0, 1.0]), dynamic_sampling=True)
        self.assertTrue(skipped)
        np.testing.assert_array_equal(adv_zero, np.zeros(4))

        # Non-zero variance normalized to mean ~0, std ~1
        adv, skipped2 = compute_grpo_dapo_advantages(np.array([1.0, 1.0, 0.0, 0.0]), dynamic_sampling=True)
        self.assertFalse(skipped2)
        self.assertAlmostEqual(float(np.mean(adv)), 0.0, places=6)

        # Asymmetric clip-higher allows ratio=1.25 (>1.20, <1.28) unclipped when A>0
        new_lp = np.array([np.log(1.25), np.log(0.70)])
        old_lp = np.zeros(2)
        ref_lp = np.zeros(2)
        a_pos = np.array([1.0, -1.0])
        _, grad, clip_frac = compute_dapo_surrogate_loss_and_dlogp(
            new_lp, old_lp, ref_lp, a_pos, clip_eps_low=0.20, clip_eps_high=0.28, kl_beta=0.0
        )
        # Element 0 (ratio 1.25, A=+1): inside [0.80, 1.28] -> unclipped -> non-zero grad
        # Element 1 (ratio 0.70, A=-1): below 0.80 -> clipped -> zero grad
        self.assertNotEqual(grad[0], 0.0)
        self.assertEqual(grad[1], 0.0)
        self.assertAlmostEqual(clip_frac, 0.5)

    def test_synthetic_rlvr_grpo_dapo_forward_backward_smoke(self) -> None:
        res = run_synthetic_rlvr_smoke_test(steps=20, group_size=8)
        self.assertTrue(res["all_grad_norms_finite"])
        self.assertTrue(res["preferred_prob_increased"])


class TestEvalRunnerContract(unittest.TestCase):
    def test_flare_profiles_keep_prefix_cache_disk_off(self) -> None:
        for prof, depth in (("stock", 1), ("flare_loop", 2)):
            spec = build_server_launch_spec(EvalRunnerConfig(profile=prof, loop_depth=depth))
            self.assertNotIn("--prefix-cache-disk", spec["command"])
            self.assertEqual(spec["command"][:2], ["flare", "run"])
            self.assertIn("DeepSeek-V4.1-Flash", spec["command"])
        loop_spec = build_server_launch_spec(EvalRunnerConfig(profile="flare_loop", loop_depth=2))
        self.assertIn("--loop-default-depth", loop_spec["command"])
        self.assertIn("--loop-cd-omega", loop_spec["command"])
        self.assertIn("--trust-store", loop_spec["command"])
        self.assertIn("/vol/weights/trust.toml", loop_spec["command"])
        self.assertIn("--publisher-keys", loop_spec["command"])
        self.assertIn("--offline", loop_spec["command"])

    def test_stock_rejects_loop_depth_gt_1(self) -> None:
        with self.assertRaises(ValueError):
            EvalRunnerConfig(profile="stock", loop_depth=2).validate()

    def test_remote_entrypoint_dispatches_by_engine_image(self) -> None:
        flare_spec = build_server_launch_spec(EvalRunnerConfig(profile="flare_loop", loop_depth=2))
        fn_name, _, img = select_remote_eval_entrypoint(flare_spec)
        self.assertEqual(fn_name, "run_flare_eval_endpoint_remote")
        self.assertIs(img, eval_flare_image)

        stock_spec = build_server_launch_spec(EvalRunnerConfig(profile="stock", loop_depth=1))
        fn_name_s, _, img_s = select_remote_eval_entrypoint(stock_spec)
        self.assertEqual(fn_name_s, "run_flare_eval_endpoint_remote")
        self.assertIs(img_s, eval_flare_image)

        vllm_spec = build_server_launch_spec(EvalRunnerConfig(profile="vllm_loop", loop_depth=2))
        fn_name_v, _, img_v = select_remote_eval_entrypoint(vllm_spec)
        self.assertEqual(fn_name_v, "run_vllm_eval_endpoint_remote")
        self.assertIs(img_v, eval_vllm_image)


if __name__ == "__main__":
    unittest.main()
