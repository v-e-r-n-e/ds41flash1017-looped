"""Unit tests for speed telemetry (C1/C4/C8), TTFT, and DSpark K=7 acceptance parsing."""

from __future__ import annotations

import unittest

from eval.client import OpenAICompatClient, parse_prometheus_mtp_metrics
from eval.mock_server import MockOpenAIServer
from eval.suites.speed import CONTEXT_BASELINES, run_speed_suite


class TestSpeedAndMTPTelemetry(unittest.TestCase):
    def test_parse_prometheus_mtp_metrics_flare_and_vllm(self) -> None:
        flare_prom = (
            "# HELP flare_mtp_draft_acceptance_rate DSpark acceptance\n"
            "flare_mtp_draft_acceptance_rate 0.6912\n"
            "flare_mtp_accepted_tokens_total 1382\n"
            "flare_mtp_drafted_tokens_total 2000\n"
        )
        parsed = parse_prometheus_mtp_metrics(flare_prom)
        self.assertAlmostEqual(parsed["acceptance_rate"], 0.6912, places=4)
        self.assertEqual(parsed["accepted_tokens"], 1382)
        self.assertEqual(parsed["drafted_tokens"], 2000)

        vllm_prom = (
            'vllm:spec_decode_num_accepted_tokens_total{model="DeepSeek-V4.1-Flash"} 750\n'
            'vllm:spec_decode_num_draft_tokens_total{model="DeepSeek-V4.1-Flash"} 1000\n'
        )
        parsed_v = parse_prometheus_mtp_metrics(vllm_prom)
        self.assertAlmostEqual(parsed_v["acceptance_rate"], 0.75, places=4)

    def test_context_baselines_match_docs(self) -> None:
        self.assertAlmostEqual(CONTEXT_BASELINES["c1_tetris_decode_tok_s"], 678.3, places=1)
        self.assertAlmostEqual(CONTEXT_BASELINES["c4_aggregate_decode_tok_s"], 935.9, places=1)
        self.assertAlmostEqual(CONTEXT_BASELINES["c8_aggregate_decode_tok_s"], 1195.5, places=1)

    def test_speed_suite_c1_c4_c8_and_dspark_against_mock(self) -> None:
        with MockOpenAIServer(
            profile="looped_flare_post_mtp", port=0, timing_scale=0.02
        ) as srv:
            client = OpenAICompatClient(
                base_url=srv.base_url,
                model="DeepSeek-V4.1-Flash",
                loop_depth=2,
            )
            res = run_speed_suite(
                client,
                concurrencies=(1, 4, 8),
                max_tokens=96,
                acceptance_max_tokens=48,
                lcb_wall_clock_s_per_solved=12.5,
            )

        summary = res["summary"]
        self.assertIn("C1", res["concurrency"])
        self.assertIn("C4", res["concurrency"])
        self.assertIn("C8", res["concurrency"])
        self.assertEqual(res["concurrency"]["C4"]["requests"], 4)
        self.assertEqual(res["concurrency"]["C8"]["requests"], 8)
        self.assertGreater(summary["c1_tetris_decode_tok_s"], 0.0)
        self.assertGreater(summary["c4_aggregate_decode_tok_s"], 0.0)
        self.assertGreater(summary["c8_aggregate_decode_tok_s"], 0.0)
        self.assertGreater(summary["c1_tetris_ttft_ms"], 0.0)
        self.assertGreater(summary["mean_think_tokens"], 0.0)
        self.assertEqual(summary["wall_clock_s_per_solved_problem"], 12.5)

        cats = res["dspark_k7_acceptance"]["categories"]
        self.assertAlmostEqual(cats["prose"]["acceptance_rate"], 0.17, places=2)
        self.assertAlmostEqual(cats["new_code"]["acceptance_rate"], 0.69, places=2)
        self.assertAlmostEqual(cats["rewriting"]["acceptance_rate"], 0.93, places=2)
        self.assertAlmostEqual(cats["json"]["acceptance_rate"], 0.42, places=2)


if __name__ == "__main__":
    unittest.main()
