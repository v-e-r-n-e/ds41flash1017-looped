"""Unit tests for modal/config.py and modal/cost.py guardrails, VRAM checks, and secret hygiene."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.config import (
    ADAPTER_REPO,
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    CANONICAL_SERVED_MODEL,
    DS41_ARCH,
    FLARE_REVISION,
    HF_SECRET_NAME,
    L20_CACHE_VOLUME_NAME,
    MIN_MIXED_REPLAY_RATIO,
    TIER1_MAX_USD,
    TIER2_MAX_USD,
    WEIGHTS_VOLUME_NAME,
    SecretLeakError,
    assert_no_secrets,
    scan_text_for_secrets,
)
from modal.cost import (
    GPU_SPECS,
    BudgetExceededError,
    TierApprovalError,
    VRAMBudgetError,
    build_tier_cost_summary,
    enforce_budget_guardrails,
    enforce_vram_budget,
    estimate_job_cost,
    estimate_vram_budget,
    format_preflight_banner,
)


class TestConfigPinsAndArchitecture(unittest.TestCase):
    def test_exact_hf_and_flare_pins(self) -> None:
        self.assertEqual(BASE_MODEL_REPO, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(BASE_MODEL_REVISION, "1bae0e1088993b9b82de08f59de5be5a34e42170")
        self.assertEqual(ADAPTER_REPO, "sliderforthewin/Looped-DeepSeek-V4.1-Flash")
        self.assertEqual(FLARE_REVISION, "1a828e726b79adef9a686afd66a588567e20d96c")
        self.assertEqual(CANONICAL_SERVED_MODEL, "DeepSeek-V4.1-Flash")
        self.assertEqual(WEIGHTS_VOLUME_NAME, "dsv41-weights")
        self.assertEqual(L20_CACHE_VOLUME_NAME, "dsv41-l20-cache")
        self.assertEqual(HF_SECRET_NAME, "hf-token")

    def test_hard_tier_caps(self) -> None:
        self.assertEqual(TIER1_MAX_USD, 300.0)
        self.assertEqual(TIER2_MAX_USD, 2500.0)
        self.assertEqual(MIN_MIXED_REPLAY_RATIO, 0.15)

    def test_ds41_architecture_math(self) -> None:
        self.assertEqual(DS41_ARCH.num_layers, 40)
        self.assertEqual(DS41_ARCH.num_encoder_layers, 21)   # L0..L20
        self.assertEqual(DS41_ARCH.num_consumer_layers, 19)  # L21..L39
        self.assertEqual(DS41_ARCH.num_loop_core_layers, 12) # L24..L35
        self.assertEqual(DS41_ARCH.num_coda_layers, 4)       # L36..L39
        self.assertEqual(DS41_ARCH.hidden_size, 5120)
        self.assertEqual(DS41_ARCH.hc_streams, 4)
        self.assertEqual(DS41_ARCH.mtp_draft_tokens, 7)
        # 4 streams * 5120 hidden * 2 bytes (BF16) = 40,960 bytes = 40 KiB/token
        self.assertEqual(DS41_ARCH.l20_state_bytes_per_token, 40960)


class TestCostAndBudgetGuardrails(unittest.TestCase):
    def test_gpu_rates_defined_for_h200_and_b200(self) -> None:
        self.assertIn("H200", GPU_SPECS)
        self.assertIn("B200", GPU_SPECS)
        self.assertEqual(GPU_SPECS["H200"].vram_gb, 141.0)
        self.assertEqual(GPU_SPECS["B200"].vram_gb, 180.0)
        self.assertGreater(GPU_SPECS["B200"].effective_hourly_usd, GPU_SPECS["H200"].effective_hourly_usd)

    def test_refuses_tier1_spend_above_300(self) -> None:
        est = estimate_job_cost(
            job_name="oversized_tier1",
            tier=1,
            gpu_type="B200",
            num_gpus=4,
            wall_hours=15.0,  # 60 GPU-hrs * $6.55 = $393 > $300
        )
        self.assertFalse(est.within_budget)
        with self.assertRaises(BudgetExceededError):
            enforce_budget_guardrails(est, dry_run=True)

    def test_refuses_cumulative_tier1_spend_above_300(self) -> None:
        est = estimate_job_cost(
            job_name="second_tier1_job",
            tier=1,
            gpu_type="H200",
            num_gpus=1,
            wall_hours=15.0,  # ~$71.85
            prior_tier_spend_usd=250.0,  # cumulative ~$321.85 > $300
        )
        self.assertFalse(est.within_budget)
        with self.assertRaises(BudgetExceededError):
            enforce_budget_guardrails(est, dry_run=True)

    def test_refuses_max_budget_override_above_tier_cap(self) -> None:
        with self.assertRaises(BudgetExceededError):
            estimate_job_cost(
                job_name="bad_override",
                tier=1,
                gpu_type="H200",
                num_gpus=1,
                wall_hours=1.0,
                max_budget_usd=350.0,
            )

    def test_refuses_tier2_live_without_approval(self) -> None:
        est = estimate_job_cost(
            job_name="sft_tier2",
            tier=2,
            gpu_type="H200",
            num_gpus=4,
            wall_hours=10.0,
        )
        self.assertTrue(est.within_budget)
        # Dry-run succeeds so user can inspect cost
        enforce_budget_guardrails(est, tier2_approved=False, dry_run=True)
        # Live launch without --tier2-approved MUST raise TierApprovalError
        with self.assertRaises(TierApprovalError):
            enforce_budget_guardrails(est, tier2_approved=False, dry_run=False)
        # With --tier2-approved=True it passes
        enforce_budget_guardrails(est, tier2_approved=True, dry_run=False)

    def test_refuses_tier2_spend_above_2500(self) -> None:
        est = estimate_job_cost(
            job_name="oversized_rlvr",
            tier=2,
            gpu_type="B200",
            num_gpus=8,
            wall_hours=60.0,  # 480 GPU-hrs * $6.55 = $3144 > $2500
        )
        with self.assertRaises(BudgetExceededError):
            enforce_budget_guardrails(est, tier2_approved=True, dry_run=True)

    def test_canonical_tier_summary_within_caps(self) -> None:
        summary = build_tier_cost_summary()
        self.assertTrue(summary["tier1"]["within_cap"])
        self.assertLessEqual(summary["tier1"]["estimated_total_usd"], TIER1_MAX_USD)
        self.assertTrue(summary["tier2"]["within_cap"])
        self.assertLessEqual(summary["tier2"]["estimated_total_usd"], TIER2_MAX_USD)

    def test_preflight_banner_contains_gpu_hours_and_usd(self) -> None:
        est = estimate_job_cost(
            job_name="unit_test_job",
            tier=1,
            gpu_type="H200",
            num_gpus=1,
            wall_hours=4.0,
        )
        vram = estimate_vram_budget(workload="l20_precompute", gpu_type="H200", num_gpus=1)
        banner = format_preflight_banner(est, vram, dry_run=True, max_steps=10)
        self.assertIn("DRY-RUN", banner)
        self.assertIn("GPU-hrs", banner)
        self.assertIn("$", banner)
        self.assertIn("VRAM / GPU", banner)


class TestVRAMBudgetChecks(unittest.TestCase):
    def test_valid_workloads_fit_in_vram(self) -> None:
        valid_cases = [
            dict(workload="l20_precompute", gpu_type="H200", num_gpus=1, layers_per_stream_chunk=4),
            dict(workload="mtp_distill_train", gpu_type="H200", num_gpus=1, adapter_params_m=1200.0),
            dict(workload="sft_tier2", gpu_type="H200", num_gpus=4, adapter_params_m=450.0, seq_len=8192),
            dict(workload="sft_tier2", gpu_type="H200", num_gpus=8, adapter_params_m=593.0, seq_len=16384),
            dict(workload="rlvr_tier2", gpu_type="H200", num_gpus=8, adapter_params_m=450.0, seq_len=16384),
            dict(workload="eval_4gpu", gpu_type="H200", num_gpus=4, max_loop_depth=2, weights_dtype="fp8"),
            dict(workload="eval_4gpu", gpu_type="B200", num_gpus=4, max_loop_depth=3, weights_dtype="fp8"),
        ]
        for kwargs in valid_cases:
            budget = estimate_vram_budget(**kwargs)
            self.assertTrue(budget.fits, f"Expected to fit: {budget}")
            enforce_vram_budget(budget)

    def test_rejects_oom_configurations(self) -> None:
        # Trying to pin all 21 L0-L20 layers (~290 GB FP8) on 1x H200 (141 GB) must fail
        oom_l20 = estimate_vram_budget(
            workload="l20_precompute",
            gpu_type="H200",
            num_gpus=1,
            layers_per_stream_chunk=21,
        )
        self.assertFalse(oom_l20.fits)
        with self.assertRaises(VRAMBudgetError):
            enforce_vram_budget(oom_l20)

        # Full 552B BF16 (~1104 GB) on 4x H200 (564 GB total) must fail
        oom_eval = estimate_vram_budget(
            workload="eval_4gpu",
            gpu_type="H200",
            num_gpus=4,
            weights_dtype="bf16",
        )
        self.assertFalse(oom_eval.fits)
        with self.assertRaises(VRAMBudgetError):
            enforce_vram_budget(oom_eval)

        # SFT on 4x H200 without gradient checkpointing at 32k seq_len must fail
        oom_sft = estimate_vram_budget(
            workload="sft_tier2",
            gpu_type="H200",
            num_gpus=4,
            seq_len=32768,
            gradient_checkpointing=False,
        )
        self.assertFalse(oom_sft.fits)
        with self.assertRaises(VRAMBudgetError):
            enforce_vram_budget(oom_sft)


class TestSecretFreeConfigAndCodebase(unittest.TestCase):
    def test_secret_scanner_catches_synthetic_leaks(self) -> None:
        fake_hf = "hf_" + ("A" * 28)
        fake_modal = "ak-" + ("B" * 20)
        self.assertIn("huggingface_token", scan_text_for_secrets(fake_hf))
        self.assertIn("modal_token_id", scan_text_for_secrets(fake_modal))
        with self.assertRaises(SecretLeakError):
            assert_no_secrets({"nested": [fake_hf]}, context="test")

    def test_all_modal_files_are_secret_free(self) -> None:
        modal_dir = _REPO_ROOT / "modal"
        scanned = 0
        for path in sorted(modal_dir.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in (".py", ".md", ".json", ".toml", ".yaml", ".yml"):
                continue
            text = path.read_text(encoding="utf-8")
            hits = scan_text_for_secrets(text)
            self.assertEqual(hits, (), f"Secret pattern {hits} found in {path}")
            scanned += 1
        self.assertGreaterEqual(scanned, 8)


if __name__ == "__main__":
    unittest.main()
