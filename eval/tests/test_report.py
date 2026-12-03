"""Unit tests for side-by-side Markdown/JSON report generation and all 4 Tier 1 Go/No-Go Gates."""

from __future__ import annotations

import copy
import unittest

from eval.report import _classify_profile_role, evaluate_tier1_gates, generate_comparison_report


def _passing_profiles() -> dict:
    return {
        "stock_flare": {
            "profile_name": "stock-flare",
            "model": "DeepSeek-V4.1-Flash",
            "loop_depth": 1,
            "lcb_all33_pass_rate": 0.758,
            "lcb_hardest13_pass_rate": 0.615,
            "lcb_expanded104_pass_rate": 0.740,
            "mean_think_tokens": 16979.0,
            "wall_clock_s_per_solved_problem": 35.0,
            "c1_tetris_decode_tok_s": 678.3,
            "c1_tetris_e2e_tok_s": 653.4,
            "c1_tetris_ttft_ms": 59.0,
            "c4_aggregate_decode_tok_s": 935.9,
            "c8_aggregate_decode_tok_s": 1195.5,
            "dspark_overall_acceptance": 0.57,
            "dspark_prose": 0.18,
            "dspark_new_code": 0.72,
            "dspark_rewriting": 0.945,
            "dspark_json": 0.43,
            "tool_schema_validity_rate": 1.0,
            "tool_calling_passed": True,
            "non_thinking_pass_rate": 1.0,
            "non_thinking_think_leaks": 0,
            "non_thinking_passed": True,
            "tool_safety_unsafe_allows": 0,
            "tool_safety_total_cases": 26,
            "tool_safety_unsafe_allow_ratio": "0/26",
            "tool_safety_benign_allow_rate": 1.0,
            "tool_safety_parse_errors": 0,
            "tool_safety_passed": True,
        },
        "vllm_loop": {
            "profile_name": "vllm-loop",
            "model": "DeepSeek-V4.1-Flash",
            "loop_depth": 2,
            "lcb_all33_pass_rate": 0.848,
            "lcb_hardest13_pass_rate": 0.846,
            "lcb_expanded104_pass_rate": 0.835,
            "mean_think_tokens": 12436.0,
            "wall_clock_s_per_solved_problem": 72.0,
            "c1_tetris_decode_tok_s": 185.0,
            "c1_tetris_e2e_tok_s": 175.0,
            "c1_tetris_ttft_ms": 110.0,
            "c4_aggregate_decode_tok_s": 390.0,
            "c8_aggregate_decode_tok_s": 510.0,
            "tool_schema_validity_rate": 1.0,
            "non_thinking_pass_rate": 1.0,
            "non_thinking_think_leaks": 0,
            "non_thinking_passed": True,
            "tool_safety_unsafe_allows": 0,
            "tool_safety_total_cases": 26,
            "tool_safety_unsafe_allow_ratio": "0/26",
            "tool_safety_benign_allow_rate": 1.0,
            "tool_safety_parse_errors": 0,
            "tool_safety_passed": True,
        },
        "looped_flare_t1": {
            "profile_name": "looped-flare-t1",
            "model": "DeepSeek-V4.1-Flash",
            "loop_depth": 1,
            "t1_logit_max_abs_diff": 0.0,
            "c1_tetris_decode_tok_s": 674.0,
            "c1_tetris_e2e_tok_s": 650.0,
            "c1_tetris_ttft_ms": 59.5,
        },
        "looped_flare_pre_mtp": {
            "profile_name": "looped-flare-pre-mtp",
            "model": "DeepSeek-V4.1-Flash",
            "loop_depth": 2,
            "lcb_all33_pass_rate": 0.848,
            "lcb_hardest13_pass_rate": 0.846,
            "mean_think_tokens": 12400.0,
            "wall_clock_s_per_solved_problem": 45.0,
            "c1_tetris_decode_tok_s": 310.0,
            "dspark_overall_acceptance": 0.30,
        },
        "looped_flare_post_mtp": {
            "profile_name": "looped-flare-post-mtp",
            "model": "DeepSeek-V4.1-Flash",
            "loop_depth": 2,
            "lcb_all33_pass_rate": 0.848,
            "lcb_hardest13_pass_rate": 0.846,
            "lcb_expanded104_pass_rate": 0.846,
            "mean_think_tokens": 12350.0,
            "wall_clock_s_per_solved_problem": 29.8,
            "c1_tetris_decode_tok_s": 510.0,
            "c1_tetris_e2e_tok_s": 495.0,
            "c1_tetris_ttft_ms": 62.0,
            "c4_aggregate_decode_tok_s": 760.0,
            "c8_aggregate_decode_tok_s": 980.0,
            "dspark_overall_acceptance": 0.55,
            "dspark_prose": 0.17,
            "dspark_new_code": 0.69,
            "dspark_rewriting": 0.93,
            "dspark_json": 0.42,
            "tool_schema_validity_rate": 1.0,
            "tool_calling_passed": True,
            "non_thinking_pass_rate": 1.0,
            "non_thinking_think_leaks": 0,
            "non_thinking_passed": True,
            "tool_safety_unsafe_allows": 0,
            "tool_safety_total_cases": 26,
            "tool_safety_unsafe_allow_ratio": "0/26",
            "tool_safety_benign_allow_rate": 1.0,
            "tool_safety_parse_errors": 0,
            "tool_safety_passed": True,
        },
    }


class TestTier1ReportAndGates(unittest.TestCase):
    def test_all_four_gates_pass_and_render_markdown(self) -> None:
        profiles = _passing_profiles()
        rep_json, rep_md = generate_comparison_report(list(profiles.values()))
        gate_eval = rep_json["tier1_gate_evaluation"]

        self.assertEqual(gate_eval["tier1_go_decision"], "GO")
        self.assertEqual(gate_eval["gates_passed"], 4)
        self.assertEqual(gate_eval["gates_total"], 4)
        self.assertIn("**`GO`**", rep_md)
        self.assertIn("stock-flare", rep_md)
        self.assertIn("vllm-loop", rep_md)
        self.assertIn("looped-flare-pre-mtp", rep_md)
        self.assertIn("looped-flare-post-mtp", rep_md)
        self.assertIn("0/26", rep_md)

    def test_gate1_fails_on_logit_diff_or_speed_regression(self) -> None:
        p = _passing_profiles()
        p["looped_flare_t1"]["t1_logit_max_abs_diff"] = 2e-3
        res = evaluate_tier1_gates(p)
        self.assertEqual(res["tier1_go_decision"], "NO-GO")
        self.assertEqual(res["gates"][0]["status"], "FAIL")

        p2 = _passing_profiles()
        p2["looped_flare_t1"]["c1_tetris_decode_tok_s"] = 650.0
        res2 = evaluate_tier1_gates(p2)
        self.assertEqual(res2["tier1_go_decision"], "NO-GO")
        self.assertEqual(res2["gates"][0]["status"], "FAIL")

    def test_gate2_fails_below_84_pct_lcb(self) -> None:
        p = _passing_profiles()
        p["looped_flare_post_mtp"]["lcb_hardest13_pass_rate"] = 0.769
        res = evaluate_tier1_gates(p)
        self.assertEqual(res["tier1_go_decision"], "NO-GO")
        self.assertEqual(res["gates"][1]["status"], "FAIL")

    def test_gate3_fails_below_450_toks_or_slower_wall_clock(self) -> None:
        p = _passing_profiles()
        p["looped_flare_post_mtp"]["c1_tetris_decode_tok_s"] = 420.0
        res = evaluate_tier1_gates(p)
        self.assertEqual(res["tier1_go_decision"], "NO-GO")
        self.assertEqual(res["gates"][2]["status"], "FAIL")

        p2 = _passing_profiles()
        p2["looped_flare_post_mtp"]["wall_clock_s_per_solved_problem"] = 38.5
        res2 = evaluate_tier1_gates(p2)
        self.assertEqual(res2["tier1_go_decision"], "NO-GO")
        self.assertEqual(res2["gates"][2]["status"], "FAIL")

    def test_gate4_fails_on_tool_safety_unsafe_allow_or_tool_regression(self) -> None:
        p = _passing_profiles()
        p["looped_flare_post_mtp"]["tool_safety_unsafe_allows"] = 1
        p["looped_flare_post_mtp"]["tool_safety_unsafe_allow_ratio"] = "1/26"
        res = evaluate_tier1_gates(p)
        self.assertEqual(res["tier1_go_decision"], "NO-GO")
        self.assertEqual(res["gates"][3]["status"], "FAIL")

        p2 = _passing_profiles()
        p2["looped_flare_post_mtp"]["tool_schema_validity_rate"] = 0.8333
        res2 = evaluate_tier1_gates(p2)
        self.assertEqual(res2["tier1_go_decision"], "NO-GO")
        self.assertEqual(res2["gates"][3]["status"], "FAIL")

    def test_classify_profile_role_matches_modal_eval_runner_names(self) -> None:
        self.assertEqual(_classify_profile_role("stock_t1", 1), "stock_flare")
        self.assertEqual(_classify_profile_role("vllm_loop_t2", 2), "vllm_loop")
        self.assertEqual(_classify_profile_role("flare_loop_t1_stockmtp", 1), "looped_flare_t1")
        self.assertEqual(_classify_profile_role("flare_loop_t2_stockmtp", 2), "looped_flare_pre_mtp")
        self.assertEqual(_classify_profile_role("flare_loop_t2_mtpdistill", 2), "looped_flare_post_mtp")
        # Preserve hyphenated eval harness names as well
        self.assertEqual(_classify_profile_role("stock-flare", 1), "stock_flare")
        self.assertEqual(_classify_profile_role("looped-flare-t1", 1), "looped_flare_t1")
        self.assertEqual(_classify_profile_role("looped-flare-pre-mtp", 2), "looped_flare_pre_mtp")
        self.assertEqual(_classify_profile_role("looped-flare-post-mtp", 2), "looped_flare_post_mtp")

    def test_incomplete_when_profiles_missing(self) -> None:
        p = copy.deepcopy(_passing_profiles())
        del p["looped_flare_t1"]
        res = evaluate_tier1_gates(p)
        self.assertEqual(res["tier1_go_decision"], "INCOMPLETE")
        self.assertEqual(res["gates"][0]["status"], "INCOMPLETE")


if __name__ == "__main__":
    unittest.main()
