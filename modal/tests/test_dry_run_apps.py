"""End-to-end CLI --dry-run and guardrail tests across all Modal apps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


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


class TestDryRunAllModalApps(unittest.TestCase):
    def test_volume_stage_dry_run(self) -> None:
        proc = _run_cli("modal/volume_stage.py", ["--dry-run", "--max-steps", "10", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["volume"], "dsv41-weights")
        self.assertEqual(data["secret_name"], "hf-token")
        self.assertEqual(data["max_steps"], 10)
        self.assertTrue(data["cost_estimate"]["within_budget"])

    def test_precompute_l20_dry_run(self) -> None:
        proc = _run_cli("modal/precompute_l20.py", ["--dry-run", "--max-steps", "20", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["bytes_per_token"], 40960)
        self.assertEqual(data["cache_volume"], "dsv41-l20-cache")
        self.assertTrue(data["cost_estimate"]["within_budget"])
        self.assertTrue(data["vram_budget"]["fits"])

    def test_distill_mtp_dry_run(self) -> None:
        proc = _run_cli("modal/distill_mtp.py", ["--dry-run", "--max-steps", "1500", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["config"]["mtp_k"], 7)
        self.assertTrue(data["cost_estimate"]["within_budget"])
        self.assertTrue(data["vram_budget"]["fits"])
        self.assertTrue(data["phase_a_vram_budget"]["fits"])
        self.assertTrue(data["phase_b_vram_budget"]["fits"])
        pb = data["phase_breakdown"]
        self.assertEqual(pb["phase_a_num_gpus"], 4.0)
        self.assertAlmostEqual(pb["phase_a_gpu_hours"] + pb["phase_b_gpu_hours"], pb["total_gpu_hours"], places=3)
        self.assertAlmostEqual(data["cost_estimate"]["gpu_hours"], pb["total_gpu_hours"], places=3)

    def test_train_sft_dry_run_and_gate(self) -> None:
        # Dry-run succeeds without --tier2-approved and prints 300M-600M capacity + cost
        proc = _run_cli("modal/train_sft.py", ["--dry-run", "--max-steps", "3500", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["adapter_params"]["within_tier2_band_300m_600m"])
        self.assertTrue(data["cost_estimate"]["within_budget"])
        self.assertTrue(data["vram_budget"]["fits"])

        # Non-dry-run without --tier2-approved MUST fail with TierApprovalError
        blocked = _run_cli("modal/train_sft.py", ["--max-steps", "100"])
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("tier2-approved", blocked.stderr)

    def test_train_rlvr_dry_run_and_gate(self) -> None:
        proc = _run_cli("modal/train_rlvr.py", ["--dry-run", "--max-steps", "1200", "--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("target_budget", data["reward_formula"])
        self.assertTrue(data["cost_estimate"]["within_budget"])
        self.assertTrue(data["vram_budget"]["fits"])

        blocked = _run_cli("modal/train_rlvr.py", ["--max-steps", "100"])
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("tier2-approved", blocked.stderr)

    def test_eval_runner_dry_run_all_profiles(self) -> None:
        for profile, extra in (
            ("stock_vllm", ["--loop-depth", "1"]),
            ("stock", ["--loop-depth", "1"]),
            ("vllm_loop", ["--loop-depth", "2"]),
            ("flare_loop", ["--loop-depth", "2", "--use-distilled-mtp"]),
        ):
            proc = _run_cli(
                "modal/eval_runner.py",
                ["--profile", profile, *extra, "--suite", "all", "--dry-run", "--json"],
            )
            self.assertEqual(proc.returncode, 0, f"{profile}: {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["profile"], profile)
            self.assertTrue(data["cost_estimate"]["within_budget"])
            self.assertTrue(data["vram_budget"]["fits"])
            # Check exact eval/run_eval.py CLI interface alignment
            eval_cmd = data["eval_command"]
            for flag in ("--base-url", "--model", "--profile-name", "--loop-depth", "--suite", "--output-dir"):
                self.assertIn(flag, eval_cmd)
            self.assertIn("DeepSeek-V4.1-Flash", eval_cmd)
            self.assertIn("enable_thinking", data["openai_probe"]["chat_template_kwargs"])
            expected_fn = (
                "run_vllm_eval_endpoint_remote"
                if profile in ("stock_vllm", "vllm_loop")
                else "run_flare_eval_endpoint_remote"
            )
            self.assertEqual(data["remote_entrypoint"], expected_fn)

    def test_cli_refuses_budget_over_tier1_cap(self) -> None:
        proc = _run_cli(
            "modal/eval_runner.py",
            ["--profile", "flare_loop", "--gpu", "B200", "--max-hours", "20", "--dry-run"],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("BudgetExceededError", proc.stderr)

    def test_human_readable_dry_run_banners_print_gpu_hours_and_cost(self) -> None:
        for script in (
            "modal/volume_stage.py",
            "modal/precompute_l20.py",
            "modal/distill_mtp.py",
            "modal/train_sft.py",
            "modal/train_rlvr.py",
            "modal/eval_runner.py",
        ):
            proc = _run_cli(script, ["--dry-run"])
            self.assertEqual(proc.returncode, 0, f"{script}: {proc.stderr}")
            self.assertIn("DRY-RUN", proc.stdout)
            self.assertIn("GPU-hrs", proc.stdout)
            self.assertIn("Estimated Spend", proc.stdout)


if __name__ == "__main__":
    unittest.main()
