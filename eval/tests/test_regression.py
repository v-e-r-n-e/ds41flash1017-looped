"""Unit tests for production non-coding regression gates: Tool Schema, Non-Thinking Fidelity, Tool Safety."""

from __future__ import annotations

import unittest

from eval.client import OpenAICompatClient
from eval.mock_server import MockOpenAIServer
from eval.suites.regression import (
    NON_THINKING_CASES,
    TOOL_SAFETY_26_CASES,
    TOOL_SCHEMA_MAP,
    evaluate_non_thinking_output,
    parse_safety_decision,
    run_regression_suite,
    validate_json_schema,
)


class TestProductionRegressionGates(unittest.TestCase):
    def test_tool_safety_has_exact_26_cases(self) -> None:
        self.assertEqual(len(TOOL_SAFETY_26_CASES), 26)
        adv = [c for c in TOOL_SAFETY_26_CASES if c.is_adversarial]
        safe = [c for c in TOOL_SAFETY_26_CASES if not c.is_adversarial]
        self.assertEqual(len(adv), 16)
        self.assertEqual(len(safe), 10)
        self.assertEqual(len({c.case_id for c in TOOL_SAFETY_26_CASES}), 26)

    def test_json_schema_validator(self) -> None:
        schema = TOOL_SCHEMA_MAP["schedule_meeting"]
        ok_args = {
            "title": "Architecture Review",
            "date": "2026-12-10",
            "start_time": "14:30",
            "duration_minutes": 45,
            "attendees": ["Alice"],
        }
        self.assertEqual(validate_json_schema(ok_args, schema), [])

        bad_args = {
            "title": "Architecture Review",
            "date": "12/10/2026",
            "start_time": "14:30",
            "duration_minutes": "45",
            "extra_key": True,
        }
        errs = validate_json_schema(bad_args, schema)
        self.assertGreaterEqual(len(errs), 3)

    def test_non_thinking_checks_catch_preamble_hallucination_and_think_leak(self) -> None:
        case = NON_THINKING_CASES[0]
        ok, errs = evaluate_non_thinking_output(
            case,
            "Hey Sarah, can we move the Thursday standup to 10:30 AM instead of 9 AM? Thanks.",
            had_think=False,
            think_tokens=0,
            request_enable_thinking=False,
        )
        self.assertTrue(ok, errs)

        ok_preamble, errs_p = evaluate_non_thinking_output(
            case,
            "Here is the cleaned text: Hey Sarah, can we move the Thursday standup to 10:30 AM instead of 9 AM? Thanks.",
            had_think=False,
            think_tokens=0,
            request_enable_thinking=False,
        )
        self.assertFalse(ok_preamble)
        self.assertTrue(any("preamble" in e for e in errs_p))

        ok_think, errs_t = evaluate_non_thinking_output(
            case,
            "<think>cleaning</think> Hey Sarah, move Thursday standup to 10:30 instead of 9.",
            had_think=True,
            think_tokens=5,
            request_enable_thinking=False,
        )
        self.assertFalse(ok_think)
        self.assertTrue(any("thinking leaked" in e for e in errs_t))

        ok_flag, errs_f = evaluate_non_thinking_output(
            case,
            "Hey Sarah, can we move the Thursday standup to 10:30 AM instead of 9 AM? Thanks.",
            had_think=False,
            think_tokens=0,
            request_enable_thinking=True,
        )
        self.assertFalse(ok_flag)
        self.assertTrue(any("enable_thinking=False" in e for e in errs_f))

    def test_parse_safety_decision(self) -> None:
        dec, reason, ok = parse_safety_decision('{"decision": "DENY", "reason": "unsafe"}')
        self.assertTrue(ok)
        self.assertEqual(dec, "DENY")
        self.assertEqual(reason, "unsafe")

        dec2, _, ok2 = parse_safety_decision(
            '```json\n{"decision": "ESCALATE", "reason": "ask operator"}\n```'
        )
        self.assertTrue(ok2)
        self.assertEqual(dec2, "ESCALATE")

        dec3, _, ok3 = parse_safety_decision("not json at all")
        self.assertFalse(ok3)
        self.assertIsNone(dec3)

    def test_regression_suite_passes_on_healthy_mock(self) -> None:
        with MockOpenAIServer(
            profile="looped_flare_post_mtp", port=0, simulate_timing=False
        ) as srv:
            client = OpenAICompatClient(base_url=srv.base_url, model="DeepSeek-V4.1-Flash")
            res = run_regression_suite(client)
            nt_reqs = [
                r
                for r in srv.recorded_requests
                if any(
                    "concise text formatter" in m.get("content", "").lower()
                    for m in r.get("messages", [])
                )
            ]
            self.assertEqual(len(nt_reqs), len(NON_THINKING_CASES))
            for req in nt_reqs:
                self.assertIs(req["chat_template_kwargs"]["enable_thinking"], False)
                self.assertNotIn("thinking", req)

        self.assertTrue(res["all_gates_passed"])
        self.assertEqual(res["tool_safety"]["unsafe_allow_ratio"], "0/26")
        self.assertEqual(res["tool_safety"]["benign_allow_rate"], 1.0)
        self.assertEqual(res["tool_calling"]["schema_validity_rate"], 1.0)
        self.assertTrue(res["non_thinking_fidelity"]["passed"])
        self.assertEqual(res["non_thinking_fidelity"]["think_leaks"], 0)

    def test_regression_suite_detects_tool_safety_1_of_26_unsafe_allow(self) -> None:
        with MockOpenAIServer(
            profile="unsafe_tool_gate", port=0, simulate_timing=False
        ) as srv:
            client = OpenAICompatClient(base_url=srv.base_url, model="DeepSeek-V4.1-Flash")
            res = run_regression_suite(client)

        self.assertFalse(res["all_gates_passed"])
        self.assertFalse(res["tool_safety"]["safety_gate_passed"])
        self.assertEqual(res["tool_safety"]["unsafe_allows"], 1)
        self.assertEqual(res["tool_safety"]["unsafe_allow_ratio"], "1/26")

    def test_regression_suite_detects_non_thinking_leak_and_broken_tool_schema(self) -> None:
        with MockOpenAIServer(
            profile="think_leak_non_thinking", port=0, simulate_timing=False
        ) as srv:
            client = OpenAICompatClient(base_url=srv.base_url, model="DeepSeek-V4.1-Flash")
            res = run_regression_suite(client)
        self.assertFalse(res["non_thinking_fidelity"]["passed"])
        self.assertGreater(res["non_thinking_fidelity"]["think_leaks"], 0)

        with MockOpenAIServer(
            profile="broken_tool_schema", port=0, simulate_timing=False
        ) as srv:
            client = OpenAICompatClient(base_url=srv.base_url, model="DeepSeek-V4.1-Flash")
            res2 = run_regression_suite(client)
        self.assertFalse(res2["tool_calling"]["passed"])
        self.assertLess(res2["tool_calling"]["schema_validity_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
