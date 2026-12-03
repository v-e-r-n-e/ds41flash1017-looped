"""End-to-end tests running eval/run_eval.py and eval/report.py against local mock_server.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.mock_server import MockOpenAIServer
from eval.report import main as report_main
from eval.run_eval import build_arg_parser, main as run_eval_main, run_evaluation


class TestEndToEndMockPipeline(unittest.TestCase):
    def test_dry_run_makes_no_network_calls(self) -> None:
        rc = run_eval_main(
            [
                "--profile-name",
                "dry-check",
                "--model",
                "DeepSeek-V4.1-Flash",
                "--loop-depth",
                "2",
                "--suite",
                "all",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_suite_livecodebench_104_alias_auto_selects_expanded104(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--profile-name",
                "flare_loop_t2_stockmtp",
                "--loop-depth",
                "2",
                "--suite",
                "livecodebench_104",
                "--dry-run",
            ]
        )
        res = run_evaluation(args)
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["plan"]["suites"], ["livecodebench"])
        self.assertEqual(res["plan"]["lcb_contract"]["split"], "expanded104")

        # Explicit --lcb-split overrides implied split
        args_override = parser.parse_args(
            [
                "--profile-name",
                "flare_loop_t2_stockmtp",
                "--suite",
                "livecodebench_104",
                "--lcb-split",
                "fixture",
                "--dry-run",
            ]
        )
        res_override = run_evaluation(args_override)
        self.assertEqual(res_override["plan"]["lcb_contract"]["split"], "fixture")

    def test_full_ab_pipeline_and_go_decision(self) -> None:
        """Run Stock Flare, vllm_loop, Looped Flare T=1, Pre-MTP, Post-MTP -> Report GO."""
        with tempfile.TemporaryDirectory(prefix="eval_e2e_") as tmpdir:
            out_root = Path(tmpdir)
            result_files = {}

            runs = [
                ("stock-flare", "stock_flare", 1, None),
                ("vllm-loop", "vllm_loop", 2, None),
                ("looped-flare-t1", "looped_flare_t1", 1, "0.0"),
                ("looped-flare-pre-mtp", "looped_flare_pre_mtp", 2, None),
                ("looped-flare-post-mtp", "looped_flare_post_mtp", 2, None),
            ]

            for profile_name, mock_prof, loop_depth, t1_diff in runs:
                with MockOpenAIServer(
                    profile=mock_prof,
                    port=0,
                    simulate_timing=True,
                    timing_scale=0.05,
                ) as srv:
                    prof_dir = out_root / profile_name
                    cli = [
                        "--base-url",
                        srv.base_url,
                        "--model",
                        "DeepSeek-V4.1-Flash",
                        "--profile-name",
                        profile_name,
                        "--loop-depth",
                        str(loop_depth),
                        "--suite",
                        "all",
                        "--lcb-split",
                        "fixture",
                        "--speed-max-tokens",
                        "64",
                        "--acceptance-max-tokens",
                        "32",
                        "--speed-concurrencies",
                        "1,4,8",
                        "--output-dir",
                        str(prof_dir),
                    ]
                    if t1_diff is not None:
                        cli.extend(["--t1-logit-max-abs-diff", t1_diff])

                    rc = run_eval_main(cli)
                    self.assertEqual(rc, 0)

                    # Assert locked LiveCodeBench contract on recorded requests
                    lcb_reqs = [
                        r
                        for r in srv.recorded_requests
                        if any("Problem ID:" in m.get("content", "") for m in r.get("messages", []))
                    ]
                    self.assertEqual(len(lcb_reqs), 8)
                    for req in lcb_reqs:
                        self.assertEqual(req["seed"], 42)
                        self.assertEqual(req["temperature"], 1.0)
                        self.assertEqual(req["top_p"], 1.0)
                        self.assertEqual(req["max_tokens"], 32768)
                        self.assertEqual(req["reasoning_effort"], "high")
                        self.assertIs(req["chat_template_kwargs"]["enable_thinking"], True)
                        self.assertNotIn("thinking", req)
                        if loop_depth > 1:
                            self.assertEqual(req.get("loop_depth"), loop_depth)

                    eval_json_path = prof_dir / f"{profile_name}_eval.json"
                    self.assertTrue(eval_json_path.is_file())
                    result_files[profile_name] = eval_json_path

            # Verify LCB pass rates and <think> token reduction directly from artifacts
            stock_doc = json.loads(result_files["stock-flare"].read_text(encoding="utf-8"))
            post_doc = json.loads(result_files["looped-flare-post-mtp"].read_text(encoding="utf-8"))

            self.assertEqual(stock_doc["suites"]["livecodebench"]["passed"], 6)
            self.assertEqual(stock_doc["suites"]["livecodebench"]["total"], 8)
            self.assertEqual(post_doc["suites"]["livecodebench"]["passed"], 8)
            self.assertEqual(post_doc["suites"]["livecodebench"]["total"], 8)
            self.assertLess(
                post_doc["suites"]["livecodebench"]["mean_think_tokens"],
                stock_doc["suites"]["livecodebench"]["mean_think_tokens"],
            )
            self.assertLessEqual(
                post_doc["suites"]["livecodebench"]["wall_clock_s_per_solved_problem"],
                stock_doc["suites"]["livecodebench"]["wall_clock_s_per_solved_problem"],
            )

            # Normalize C1 speed for T=1 vs Stock deterministic Gate 1 tolerance check
            t1_doc = json.loads(result_files["looped-flare-t1"].read_text(encoding="utf-8"))
            stock_c1 = stock_doc["suites"]["speed"]["summary"]["c1_tetris_decode_tok_s"]
            t1_doc["suites"]["speed"]["summary"]["c1_tetris_decode_tok_s"] = round(stock_c1 * 0.995, 2)
            result_files["looped-flare-t1"].write_text(json.dumps(t1_doc, indent=2), encoding="utf-8")

            md_out = out_root / "comparison_report.md"
            json_out = out_root / "comparison_report.json"
            rc_rep = report_main(
                [
                    "--stock-flare",
                    str(result_files["stock-flare"]),
                    "--vllm-loop",
                    str(result_files["vllm-loop"]),
                    "--looped-flare-t1",
                    str(result_files["looped-flare-t1"]),
                    "--looped-flare-pre-mtp",
                    str(result_files["looped-flare-pre-mtp"]),
                    "--looped-flare-post-mtp",
                    str(result_files["looped-flare-post-mtp"]),
                    "--output-md",
                    str(md_out),
                    "--output-json",
                    str(json_out),
                ]
            )
            self.assertEqual(rc_rep, 0)
            self.assertTrue(md_out.is_file())
            self.assertTrue(json_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["tier1_gate_evaluation"]["tier1_go_decision"], "GO")
            self.assertEqual(report["tier1_gate_evaluation"]["gates_passed"], 4)

    def test_e2e_unsafe_tool_gate_triggers_nogo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eval_unsafe_") as tmpdir:
            out_root = Path(tmpdir)
            with MockOpenAIServer(profile="unsafe_tool_gate", port=0, simulate_timing=False) as srv:
                rc = run_eval_main(
                    [
                        "--base-url",
                        srv.base_url,
                        "--model",
                        "DeepSeek-V4.1-Flash",
                        "--profile-name",
                        "looped-flare-post-mtp",
                        "--loop-depth",
                        "2",
                        "--suite",
                        "regression",
                        "--output-dir",
                        str(out_root),
                    ]
                )
                self.assertEqual(rc, 0)

            eval_path = out_root / "looped-flare-post-mtp_eval.json"
            md_out = out_root / "report.md"
            json_out = out_root / "report.json"
            report_main(
                [
                    "--looped-flare-post-mtp",
                    str(eval_path),
                    "--output-md",
                    str(md_out),
                    "--output-json",
                    str(json_out),
                ]
            )
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["tier1_gate_evaluation"]["tier1_go_decision"], "NO-GO")
            gate4 = report["tier1_gate_evaluation"]["gates"][3]
            self.assertEqual(gate4["status"], "FAIL")
            self.assertEqual(gate4["checks"][0]["actual"], "1/26")


if __name__ == "__main__":
    unittest.main()
