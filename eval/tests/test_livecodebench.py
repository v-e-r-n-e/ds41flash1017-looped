"""Unit tests for LiveCodeBench v6 grading (1e-6 float tolerance, splits, subprocess sandbox)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest
import zlib

from eval.client import compute_think_and_answer_tokens, split_think_and_answer
from eval.suites.livecodebench import (
    BUILTIN_FIXTURE_PROBLEMS,
    FLOAT_TOLERANCE,
    LCBProblem,
    TestCase,
    extract_python_code,
    grade_solution,
    load_lcb_problems,
    outputs_match,
    tokens_match,
    values_match,
)


class TestLiveCodeBenchGrading(unittest.TestCase):
    def test_float_tolerance_1e6_boundaries(self) -> None:
        self.assertEqual(FLOAT_TOLERANCE, 1e-6)
        # Within 1e-6 absolute tolerance
        self.assertTrue(tokens_match("0.5000005", "0.5000000"))
        self.assertTrue(tokens_match("0.5000010", "0.5000000"))
        self.assertTrue(tokens_match("-0.0", "0"))
        self.assertTrue(tokens_match("1e-7", "0.0"))
        # Exceeds 1e-6 tolerance
        self.assertFalse(tokens_match("0.5000020", "0.5000000"))
        self.assertFalse(tokens_match("0.5000011", "0.5000000"))
        # Large float within 1e-6 relative tolerance
        self.assertTrue(tokens_match("1000000.5", "1000000.0"))
        self.assertFalse(tokens_match("1000002.0", "1000000.0"))
        # Non-finite floats must fail
        self.assertFalse(tokens_match("nan", "0.0"))
        self.assertFalse(tokens_match("inf", "1e308"))

    def test_pure_integers_exact_not_float_tolerant(self) -> None:
        # Classic competitive programming modulo bug check: 1e9+7 vs 1e9+8 MUST FAIL
        self.assertTrue(tokens_match("1000000007", "1000000007"))
        self.assertFalse(tokens_match("1000000007", "1000000008"))
        self.assertFalse(tokens_match("999999999999", "999999999998"))

    def test_outputs_match_multiline_and_floats(self) -> None:
        self.assertTrue(outputs_match("1.7142859  \n4.0000001\n\n", "1.7142857143\n4.0\n"))
        self.assertFalse(outputs_match("1.7142900\n4.0\n", "1.7142857143\n4.0\n"))
        self.assertTrue(outputs_match("3 4 5\n", "3\n4\n5\n"))

    def test_functional_values_match_nested_floats(self) -> None:
        self.assertTrue(values_match([1, 2.0000005, {"x": 0.3333334}], [1, 2.0, {"x": 0.3333333}]))
        self.assertFalse(values_match([1, 2.000005], [1, 2.0]))
        self.assertFalse(values_match(True, 1))

    def test_extract_python_code_ignores_think_block(self) -> None:
        resp = (
            "<think>\nLet's try a buggy draft:\n```python\nprint('WRONG_FROM_THINK')\n```\n"
            "No, fix it!\n</think>\n\nHere is the solution:\n```python\nprint('RIGHT_ANSWER')\n```\n"
        )
        code = extract_python_code(resp)
        self.assertEqual(code, "print('RIGHT_ANSWER')")
        self.assertNotIn("WRONG_FROM_THINK", code)

    def test_think_token_accounting(self) -> None:
        think_text, answer_text, had_think = split_think_and_answer(
            "<think>step 1\nstep 2</think>\nFinal answer."
        )
        self.assertTrue(had_think)
        self.assertEqual(think_text, "step 1\nstep 2")
        self.assertEqual(answer_text, "Final answer.")

        # Prefer exact server usage breakdown when provided
        t_tok, a_tok, src = compute_think_and_answer_tokens(
            "<think>abc</think>xyz",
            "",
            completion_tokens=100,
            usage={"completion_tokens_details": {"reasoning_tokens": 73}},
        )
        self.assertEqual((t_tok, a_tok), (73, 27))
        self.assertEqual(src, "usage.completion_tokens_details.reasoning_tokens")

        # Proportional scaling fallback when usage lacks reasoning_tokens
        t_tok2, a_tok2, src2 = compute_think_and_answer_tokens(
            "<think>one two three four five six</think>\nseven eight",
            "",
            completion_tokens=80,
            usage={},
        )
        self.assertEqual(t_tok2 + a_tok2, 80)
        self.assertGreater(t_tok2, a_tok2)
        self.assertEqual(src2, "proportional_to_usage")

    def test_stdin_and_functional_execution_and_timeout(self) -> None:
        prob_float = LCBProblem(
            question_id="t_float",
            title="Float",
            prompt="Print 1/3",
            difficulty="medium",
            platform="atcoder",
            test_cases=[TestCase(input="", output="0.3333333\n", testtype="stdin")],
        )
        ok_res = grade_solution(prob_float, "print(f'{1/3:.6f}')")
        self.assertTrue(ok_res["passed"])

        bad_res = grade_solution(prob_float, "print('0.333340')")
        self.assertFalse(bad_res["passed"])

        timeout_res = grade_solution(prob_float, "import time\ntime.sleep(5)", timeout_s=0.3)
        self.assertFalse(timeout_res["passed"])
        self.assertIn("timeout", timeout_res["failure_reason"])

        prob_fn = LCBProblem(
            question_id="t_fn",
            title="Add",
            prompt="Add two numbers",
            difficulty="medium",
            platform="leetcode",
            fn_name="add",
            test_cases=[TestCase(input="[2, 3]", output="5", testtype="functional")],
        )
        fn_ok = grade_solution(prob_fn, "class Solution:\n    def add(self, a, b):\n        return a + b\n")
        self.assertTrue(fn_ok["passed"])

    def test_upstream_bench_data_jsonl_and_split_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            priv_b64 = base64.b64encode(
                zlib.compress(json.dumps([{"input": "4\n", "output": "16\n", "testtype": "stdin"}]).encode())
            ).decode()
            rows = [
                {
                    "question_id": "abc_350_f",
                    "question_title": "Square",
                    "question_content": "Print n*n",
                    "difficulty": "hard",
                    "platform": "atcoder",
                    "public_test_cases": json.dumps([{"input": "2\n", "output": "4\n", "testtype": "stdin"}]),
                    "private_test_cases": priv_b64,
                },
                {
                    "question_id": "lc_999",
                    "question_title": "Double",
                    "question_content": "Return 2*x",
                    "difficulty": "medium",
                    "platform": "leetcode",
                    "metadata": {"func_name": "double"},
                    "test_cases": [{"input": "[7]", "output": "14", "testtype": "functional"}],
                },
            ]
            (root / "lcb_v6.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (root / "all33.txt").write_text("abc_350_f\nlc_999\n", encoding="utf-8")
            (root / "r13.txt").write_text("abc_350_f\n", encoding="utf-8")

            all33, src33 = load_lcb_problems(split="all33", data_dir=str(root))
            self.assertEqual(len(all33), 2)
            self.assertIn("jsonl:", src33)
            self.assertEqual(len(all33[0].test_cases), 2)  # public + base64/zlib private

            r13, _ = load_lcb_problems(split="r13", data_dir=str(root))
            self.assertEqual([p.question_id for p in r13], ["abc_350_f"])
            self.assertIn("hardest13", r13[0].splits)

    def test_builtin_fixture_covers_all_splits(self) -> None:
        self.assertGreaterEqual(len(BUILTIN_FIXTURE_PROBLEMS), 8)
        hardest = [p for p in BUILTIN_FIXTURE_PROBLEMS if "hardest13" in p.splits]
        self.assertGreaterEqual(len(hardest), 4)


if __name__ == "__main__":
    unittest.main()
