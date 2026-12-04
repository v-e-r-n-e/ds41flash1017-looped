"""LiveCodeBench v6 coding evaluation suite matching jasontitus/dsv41-loop-eval.

Apples-to-apples grading contract:
- Locked sampling defaults: seed=42, temperature=1.0, top_p=1.0, max_tokens=32768,
  effort="high", chat_template_kwargs.enable_thinking=True.
- Exact 1e-6 float tolerance (absolute or relative <= 1e-6 for floats; strict
  arbitrary-precision integer equality for pure integer tokens).
- Splits: `all33` (33 Med+Hard), `hardest13` (`r13`), `expanded104` (104-problem
  expanded split), and `fixture` (built-in deterministic offline dataset).
- Sandboxed subprocess execution with per-test timeouts and isolated temp dirs.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import zlib

from eval import LCB_LOCKED_DEFAULTS
from eval.client import OpenAICompatClient, split_think_and_answer

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX
    resource = None  # type: ignore

FLOAT_TOLERANCE = 1e-6
_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")
_CODE_FENCE_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


@dataclass
class TestCase:
    input: str
    output: str
    testtype: str = "stdin"  # "stdin" or "functional"


@dataclass
class LCBProblem:
    question_id: str
    title: str
    prompt: str
    difficulty: str
    platform: str
    test_cases: List[TestCase]
    starter_code: str = ""
    fn_name: Optional[str] = None
    splits: List[str] = field(default_factory=list)


# Deterministic offline fixture dataset exercising stdin, float 1e-6, functional,
# AtCoder Hard, and LeetCode Hard splits.
BUILTIN_FIXTURE_PROBLEMS: List[LCBProblem] = [
    LCBProblem(
        question_id="lcb_fix_01_sum_squares",
        title="Sum of Squares",
        prompt=(
            "Read a single integer N from standard input and print the sum "
            "1^2 + 2^2 + ... + N^2."
        ),
        difficulty="medium",
        platform="codeforces",
        test_cases=[
            TestCase(input="3\n", output="14\n", testtype="stdin"),
            TestCase(input="10\n", output="385\n", testtype="stdin"),
            TestCase(input="100000\n", output="333338333350000\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_02_harmonic_mean",
        title="Weighted Harmonic Mean",
        prompt=(
            "Read N on the first line, followed by N space-separated positive floats "
            "on the second line. Print their harmonic mean with at least 6 decimal "
            "places (accepted within 1e-6 tolerance)."
        ),
        difficulty="medium",
        platform="atcoder",
        test_cases=[
            TestCase(input="3\n1.0 2.0 4.0\n", output="1.7142857143\n", testtype="stdin"),
            TestCase(input="2\n3.0 6.0\n", output="4.000000\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_03_circle_area",
        title="Annulus Area",
        prompt=(
            "Read two floats R and r (R >= r >= 0) on one line. Print the area of "
            "the annulus pi * (R^2 - r^2) within 1e-6 tolerance."
        ),
        difficulty="medium",
        platform="atcoder",
        test_cases=[
            TestCase(input="2.0 1.0\n", output="9.4247779608\n", testtype="stdin"),
            TestCase(input="5.5 2.5\n", output="75.3982236862\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_04_lis_length",
        title="Longest Strictly Increasing Subsequence",
        prompt=(
            "Given an integer array nums, implement Solution.lengthOfLIS(self, nums) "
            "returning the length of the longest strictly increasing subsequence."
        ),
        difficulty="medium",
        platform="leetcode",
        starter_code="class Solution:\n    def lengthOfLIS(self, nums: list[int]) -> int:\n        pass\n",
        fn_name="lengthOfLIS",
        test_cases=[
            TestCase(input="[[10, 9, 2, 5, 3, 7, 101, 18]]", output="4", testtype="functional"),
            TestCase(input="[[0, 1, 0, 3, 2, 3]]", output="4", testtype="functional"),
            TestCase(input="[[7, 7, 7, 7]]", output="1", testtype="functional"),
        ],
        splits=["fixture", "all33", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_05_hard_mod_fib",
        title="Fast Doubling Fibonacci Mod 1e9+7",
        prompt=(
            "Read a non-negative integer N (up to 10^18) and print F(N) mod 1000000007 "
            "where F(0)=0, F(1)=1."
        ),
        difficulty="hard",
        platform="atcoder",
        test_cases=[
            TestCase(input="0\n", output="0\n", testtype="stdin"),
            TestCase(input="10\n", output="55\n", testtype="stdin"),
            TestCase(input="1000000000000\n", output="730695249\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "hardest13", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_06_hard_edit_distance",
        title="Minimum Edit Distance",
        prompt=(
            "Implement Solution.minDistance(self, word1, word2) returning the minimum "
            "number of single-character insertions, deletions, or replacements to "
            "convert word1 into word2."
        ),
        difficulty="hard",
        platform="leetcode",
        starter_code="class Solution:\n    def minDistance(self, word1: str, word2: str) -> int:\n        pass\n",
        fn_name="minDistance",
        test_cases=[
            TestCase(input='["horse", "ros"]', output="3", testtype="functional"),
            TestCase(input='["intention", "execution"]', output="5", testtype="functional"),
            TestCase(input='["", "abc"]', output="3", testtype="functional"),
        ],
        splits=["fixture", "all33", "hardest13", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_07_hard_shortest_path",
        title="Weighted DAG Shortest Path",
        prompt=(
            "Read N M on the first line (vertices 1..N), followed by M lines of u v w "
            "(directed edge u -> v with non-negative weight w). Print the shortest "
            "distance from 1 to N, or -1 if unreachable."
        ),
        difficulty="hard",
        platform="atcoder",
        test_cases=[
            TestCase(input="4 4\n1 2 2\n2 4 3\n1 3 10\n3 4 1\n", output="5\n", testtype="stdin"),
            TestCase(input="3 1\n1 2 5\n", output="-1\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "hardest13", "expanded104"],
    ),
    LCBProblem(
        question_id="lcb_fix_08_hard_expected_steps",
        title="Expected Coin Flips for Two Consecutive Heads",
        prompt=(
            "Read a float p (0 < p <= 1) representing the probability of heads. "
            "Print the expected number of flips until two consecutive heads occur: "
            "(1 + p) / p^2, within 1e-6 tolerance."
        ),
        difficulty="hard",
        platform="atcoder",
        test_cases=[
            TestCase(input="0.5\n", output="6.000000\n", testtype="stdin"),
            TestCase(input="0.25\n", output="20.000000\n", testtype="stdin"),
            TestCase(input="0.7\n", output="3.4693877551\n", testtype="stdin"),
        ],
        splits=["fixture", "all33", "hardest13", "expanded104"],
    ),
]


def _normalize_split_name(split: str) -> str:
    s = split.strip().lower()
    aliases = {
        "r13": "hardest13",
        "hard13": "hardest13",
        "hardest-13": "hardest13",
        "hardest_13": "hardest13",
        "all104": "expanded104",
        "lcb104": "expanded104",
        "104": "expanded104",
        "33": "all33",
        "lcb33": "all33",
        "smoke": "fixture",
    }
    return aliases.get(s, s)


class _RestrictedUnpickler(pickle.Unpickler):
    """Restricted unpickler forbidding all global/class imports (primitives only)."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Global '{module}.{name}' is forbidden")


def _decode_test_cases(raw: Any) -> List[TestCase]:
    """Safely decode LiveCodeBench test_cases (JSON list, JSON string, or base64+zlib+[restricted-pickle] JSON)."""
    if raw is None:
        return []
    parsed = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            # Official LiveCodeBench `private_test_cases` uses base64 -> zlib -> (UTF-8 JSON or primitive-only pickled JSON string)
            try:
                blob = base64.b64decode(stripped)
                try:
                    blob = zlib.decompress(blob)
                except zlib.error:
                    pass
                try:
                    parsed = json.loads(blob.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    unpickled = _RestrictedUnpickler(io.BytesIO(blob)).load()
                    parsed = json.loads(unpickled) if isinstance(unpickled, str) else unpickled
            except Exception as exc:
                raise ValueError(f"Unsupported test_cases encoding: {exc}") from exc

    cases: List[TestCase] = []
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            cases.append(
                TestCase(
                    input=str(item.get("input", "")),
                    output=str(item.get("output", "")),
                    testtype=str(item.get("testtype", "stdin")).lower(),
                )
            )
    return cases


def _read_split_id_file(path: Path) -> List[str]:
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if token and not token.startswith("#"):
            ids.append(token)
    return ids


def load_lcb_problems(
    split: str = "all33",
    data_dir: Optional[str] = None,
    use_fixture: bool = False,
) -> Tuple[List[LCBProblem], str]:
    """Load LiveCodeBench problems from upstream `bench_data/` JSONL or built-in fixture.

    Returns:
        (problems, source_description)
    """
    norm_split = _normalize_split_name(split)
    if use_fixture or norm_split == "fixture" or not data_dir:
        filtered = [p for p in BUILTIN_FIXTURE_PROBLEMS if norm_split in p.splits]
        if not filtered:
            filtered = list(BUILTIN_FIXTURE_PROBLEMS)
        return filtered, f"builtin_fixture:{norm_split}"

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"LiveCodeBench data path does not exist: {root}")

    jsonl_files: List[Path] = []
    if root.is_file():
        jsonl_files = [root]
        base_dir = root.parent
    else:
        base_dir = root
        jsonl_files = sorted(root.glob("*.jsonl"))
        if not jsonl_files:
            raise FileNotFoundError(f"No .jsonl files found in {root}")

    # Load optional split membership files (matching jasontitus/dsv41-loop-eval bench_data/)
    split_files_map = {
        "all33": ["all33.txt", "lcb33.txt"],
        "hardest13": ["r13.txt", "hardest13.txt"],
        "expanded104": ["expanded104.txt", "lcb104.txt", "all104.txt"],
    }
    split_sets: Dict[str, set] = {}
    for canonical, candidates in split_files_map.items():
        for name in candidates:
            fp = base_dir / name
            if fp.is_file():
                split_sets[canonical] = set(_read_split_id_file(fp))
                break

    problems: List[LCBProblem] = []
    seen_ids: set = set()
    for jf in jsonl_files:
        for line in jf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(
                row.get("question_id")
                or row.get("id")
                or row.get("task_id")
                or f"row_{len(problems)}"
            )
            if qid in seen_ids:
                continue
            seen_ids.add(qid)

            cases = _decode_test_cases(row.get("test_cases"))
            if not cases:
                cases = _decode_test_cases(row.get("public_test_cases")) + _decode_test_cases(
                    row.get("private_test_cases")
                )

            metadata = row.get("metadata") or {}
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            fn_name = row.get("fn_name") or (
                metadata.get("func_name") if isinstance(metadata, dict) else None
            )

            row_splits: List[str] = []
            raw_splits = row.get("splits")
            if isinstance(raw_splits, list):
                row_splits = [_normalize_split_name(str(s)) for s in raw_splits]
            for sname, id_set in split_sets.items():
                if qid in id_set and sname not in row_splits:
                    row_splits.append(sname)

            problems.append(
                LCBProblem(
                    question_id=qid,
                    title=str(row.get("question_title") or row.get("title") or qid),
                    prompt=str(row.get("question_content") or row.get("prompt") or ""),
                    difficulty=str(row.get("difficulty") or "unknown").lower(),
                    platform=str(row.get("platform") or "unknown").lower(),
                    test_cases=cases,
                    starter_code=str(row.get("starter_code") or ""),
                    fn_name=str(fn_name) if fn_name else None,
                    splits=row_splits,
                )
            )

    if norm_split in split_sets:
        wanted = split_sets[norm_split]
        problems = [p for p in problems if p.question_id in wanted]
    elif any(norm_split in p.splits for p in problems):
        problems = [p for p in problems if norm_split in p.splits]

    return problems, f"jsonl:{root}:{norm_split}"


def extract_python_code(response_text: str, reasoning_content: str = "") -> str:
    """Extract executable Python code from model answer, strictly ignoring `<think>` blocks."""
    _, answer, _ = split_think_and_answer(response_text, reasoning_content)
    if not answer:
        return ""
    matches = _CODE_FENCE_RE.findall(answer)
    if matches:
        return matches[-1].strip()
    any_matches = _ANY_FENCE_RE.findall(answer)
    if any_matches:
        return any_matches[-1].strip()
    return answer.strip()


def _parse_float_strict(token: str) -> Optional[float]:
    try:
        val = float(token)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def tokens_match(
    actual: str,
    expected: str,
    *,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> bool:
    """Compare two output tokens with exact int matching and LiveCodeBench 1e-6 float tolerance."""
    if actual == expected:
        return True

    # Pure integer literals must match strictly (prevents rel_tol false positives on 1e9+7)
    if _INT_TOKEN_RE.match(actual) and _INT_TOKEN_RE.match(expected):
        return int(actual) == int(expected)

    # Decimal arithmetic avoids IEEE-754 boundary jitter at exact 1e-6 (e.g. 0.500001 - 0.5)
    try:
        dec_a = Decimal(actual)
        dec_e = Decimal(expected)
        if not (dec_a.is_finite() and dec_e.is_finite()):
            return False
        if dec_a == dec_e:
            return True
        tol_abs = Decimal(str(float_tol))
        tol_rel = Decimal(str(rel_tol))
        return abs(dec_a - dec_e) <= max(tol_abs, tol_rel * abs(dec_e))
    except InvalidOperation:
        pass

    fa = _parse_float_strict(actual)
    fe = _parse_float_strict(expected)
    if fa is None or fe is None:
        return False

    diff = abs(fa - fe)
    threshold = max(float_tol, rel_tol * abs(fe))
    return diff <= threshold


def outputs_match(
    actual_stdout: str,
    expected_stdout: str,
    *,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> bool:
    """Compare stdout outputs line-by-line and token-by-token with 1e-6 float tolerance."""
    act_lines = [ln.rstrip() for ln in actual_stdout.replace("\r\n", "\n").splitlines()]
    exp_lines = [ln.rstrip() for ln in expected_stdout.replace("\r\n", "\n").splitlines()]

    while act_lines and act_lines[-1] == "":
        act_lines.pop()
    while exp_lines and exp_lines[-1] == "":
        exp_lines.pop()

    if act_lines == exp_lines:
        return True

    if len(act_lines) != len(exp_lines):
        # Fallback: whitespace-tokenized comparison if single-vs-multi-line formatting differs
        act_toks = actual_stdout.split()
        exp_toks = expected_stdout.split()
        if len(act_toks) != len(exp_toks):
            return False
        return all(
            tokens_match(a, e, float_tol=float_tol, rel_tol=rel_tol)
            for a, e in zip(act_toks, exp_toks)
        )

    for al, el in zip(act_lines, exp_lines):
        if al == el:
            continue
        atoks = al.split()
        etoks = el.split()
        if len(atoks) != len(etoks):
            return False
        if not all(
            tokens_match(a, e, float_tol=float_tol, rel_tol=rel_tol)
            for a, e in zip(atoks, etoks)
        ):
            return False
    return True


def values_match(
    actual: Any,
    expected: Any,
    *,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> bool:
    """Recursive comparison for functional (LeetCode) return values with 1e-6 float tolerance."""
    if type(actual) is bool or type(expected) is bool:
        return bool(actual) is bool(expected) and type(actual) is type(expected)
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        fa = float(actual)
        fe = float(expected)
        if not (math.isfinite(fa) and math.isfinite(fe)):
            return False
        return abs(fa - fe) <= max(float_tol, rel_tol * abs(fe))
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(
            values_match(a, e, float_tol=float_tol, rel_tol=rel_tol)
            for a, e in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            values_match(actual[k], expected[k], float_tol=float_tol, rel_tol=rel_tol)
            for k in expected
        )
    return actual == expected


def _sandbox_preexec(cpu_limit_s: int) -> None:  # pragma: no cover - child process only
    if resource is not None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s + 1))
        except (OSError, ValueError):
            pass


def _minimal_subprocess_env() -> Dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
    }
    return env


def run_stdin_test(
    code: str,
    test_case: TestCase,
    *,
    timeout_s: float = 5.0,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> Tuple[bool, str]:
    """Execute stdin/stdout solution in an isolated subprocess with timeout."""
    with tempfile.TemporaryDirectory(prefix="lcb_stdin_") as tmpdir:
        script_path = Path(tmpdir) / "solution.py"
        script_path.write_text(code, encoding="utf-8")
        cpu_lim = max(1, int(math.ceil(timeout_s)))
        preexec = (lambda: _sandbox_preexec(cpu_lim)) if resource is not None else None
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                input=test_case.input,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env=_minimal_subprocess_env(),
                timeout=timeout_s,
                preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s}s"
        except Exception as exc:
            return False, f"execution error: {exc}"

        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()
            tail = err[-1] if err else f"exit code {proc.returncode}"
            return False, f"runtime error: {tail}"

        if outputs_match(proc.stdout, test_case.output, float_tol=float_tol, rel_tol=rel_tol):
            return True, "ok"
        return False, f"wrong answer: got={proc.stdout.strip()!r}, expected={test_case.output.strip()!r}"


def run_functional_test(
    code: str,
    fn_name: str,
    test_case: TestCase,
    *,
    timeout_s: float = 5.0,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> Tuple[bool, str]:
    """Execute functional (LeetCode Solution/function) test in an isolated subprocess."""
    harness = (
        "import json, sys\n"
        "from solution import *\n"
        "payload = json.loads(sys.stdin.read())\n"
        "fn_name = payload['fn_name']\n"
        "args = payload['args']\n"
        "if 'Solution' in globals() and hasattr(Solution, fn_name):\n"
        "    target = getattr(Solution(), fn_name)\n"
        "elif fn_name in globals():\n"
        "    target = globals()[fn_name]\n"
        "else:\n"
        "    raise AttributeError(f'Missing function {fn_name}')\n"
        "res = target(*args)\n"
        "print(json.dumps({'result': res}))\n"
    )
    try:
        parsed_args = json.loads(test_case.input)
        if not isinstance(parsed_args, list):
            parsed_args = [parsed_args]
    except json.JSONDecodeError:
        lines = [ln for ln in test_case.input.splitlines() if ln.strip()]
        parsed_args = [json.loads(ln) for ln in lines]

    try:
        expected_val = json.loads(test_case.output)
    except json.JSONDecodeError:
        expected_val = test_case.output.strip()

    with tempfile.TemporaryDirectory(prefix="lcb_fn_") as tmpdir:
        (Path(tmpdir) / "solution.py").write_text(code, encoding="utf-8")
        runner = Path(tmpdir) / "runner.py"
        runner.write_text(harness, encoding="utf-8")
        cpu_lim = max(1, int(math.ceil(timeout_s)))
        preexec = (lambda: _sandbox_preexec(cpu_lim)) if resource is not None else None
        try:
            proc = subprocess.run(
                [sys.executable, str(runner)],
                input=json.dumps({"fn_name": fn_name, "args": parsed_args}),
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env=_minimal_subprocess_env(),
                timeout=timeout_s,
                preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s}s"
        except Exception as exc:
            return False, f"execution error: {exc}"

        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()
            tail = err[-1] if err else f"exit code {proc.returncode}"
            return False, f"runtime error: {tail}"

        try:
            out_obj = json.loads(proc.stdout.strip().splitlines()[-1])
            actual_val = out_obj["result"]
        except Exception as exc:
            return False, f"invalid harness output: {exc}"

        if values_match(actual_val, expected_val, float_tol=float_tol, rel_tol=rel_tol):
            return True, "ok"
        return False, f"wrong answer: got={actual_val!r}, expected={expected_val!r}"


def grade_solution(
    problem: LCBProblem,
    code: str,
    *,
    timeout_s: float = 5.0,
    float_tol: float = FLOAT_TOLERANCE,
    rel_tol: float = FLOAT_TOLERANCE,
) -> Dict[str, Any]:
    """Grade extracted code against all test cases for a problem."""
    if not code.strip():
        return {
            "passed": False,
            "passed_cases": 0,
            "total_cases": len(problem.test_cases),
            "failure_reason": "empty code block",
        }

    passed_cases = 0
    failure_reason = ""
    for idx, tc in enumerate(problem.test_cases):
        if tc.testtype == "functional" and problem.fn_name:
            ok, reason = run_functional_test(
                code,
                problem.fn_name,
                tc,
                timeout_s=timeout_s,
                float_tol=float_tol,
                rel_tol=rel_tol,
            )
        else:
            ok, reason = run_stdin_test(
                code,
                tc,
                timeout_s=timeout_s,
                float_tol=float_tol,
                rel_tol=rel_tol,
            )
        if ok:
            passed_cases += 1
        else:
            failure_reason = f"case {idx}: {reason}"
            break

    total_cases = len(problem.test_cases)
    return {
        "passed": total_cases > 0 and passed_cases == total_cases,
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "failure_reason": failure_reason,
    }


def _build_lcb_messages(problem: LCBProblem) -> List[Dict[str, str]]:
    sys_msg = (
        "You are an expert competitive programmer. Solve the problem in Python 3. "
        "Return your final runnable code inside a single ```python``` code block."
    )
    user_parts = [
        f"Problem ID: {problem.question_id}",
        f"Title: {problem.title}",
        f"Platform: {problem.platform} | Difficulty: {problem.difficulty}",
        "",
        problem.prompt,
    ]
    if problem.starter_code:
        user_parts.extend(["", "Starter code:", "```python", problem.starter_code, "```"])
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _summarize_split(records: Sequence[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
    subset = [r for r in records if split_name in r.get("splits", [])]
    total = len(subset)
    passed = sum(1 for r in subset if r["passed"])
    think_toks = [r["think_tokens"] for r in subset]
    wall_s = sum(r["wall_clock_s"] for r in subset)
    return {
        "split": split_name,
        "passed": passed,
        "total": total,
        "pass_rate": (passed / total) if total > 0 else None,
        "mean_think_tokens": statistics.mean(think_toks) if think_toks else None,
        "total_wall_clock_s": round(wall_s, 4),
        "wall_clock_s_per_solved_problem": round(wall_s / passed, 4) if passed > 0 else None,
    }


def run_livecodebench_suite(
    client: OpenAICompatClient,
    *,
    split: str = "all33",
    data_dir: Optional[str] = None,
    use_fixture: bool = False,
    seed: int = LCB_LOCKED_DEFAULTS["seed"],
    temperature: float = LCB_LOCKED_DEFAULTS["temperature"],
    top_p: float = LCB_LOCKED_DEFAULTS["top_p"],
    max_tokens: int = LCB_LOCKED_DEFAULTS["max_tokens"],
    effort: str = LCB_LOCKED_DEFAULTS["effort"],
    float_tol: float = FLOAT_TOLERANCE,
    exec_timeout_s: float = 5.0,
    stream: bool = True,
    concurrency: int = 1,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute the LiveCodeBench v6 suite and return structured accuracy & wall-clock metrics."""
    problems, dataset_source = load_lcb_problems(
        split=split, data_dir=data_dir, use_fixture=use_fixture
    )
    total_probs = len(problems)
    suite_start = time.perf_counter()
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    ckpt_lock = threading.Lock()

    def _save_partial(ordered: List[Optional[Dict[str, Any]]], done_n: int) -> None:
        if ckpt_file is None:
            return
        done_recs = [r for r in ordered if r is not None]
        passed_n = sum(1 for r in done_recs if r["passed"])
        payload = {
            "completed": done_n,
            "total": total_probs,
            "passed": passed_n,
            "elapsed_s": round(time.perf_counter() - suite_start, 2),
            "problems": done_recs,
        }
        tmp = ckpt_file.with_suffix(".tmp")
        with ckpt_lock:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(ckpt_file)

    def _eval_one(idx_prob: Tuple[int, LCBProblem]) -> Tuple[int, Dict[str, Any]]:
        idx, prob = idx_prob
        messages = _build_lcb_messages(prob)
        res = client.chat_completion(
            messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            enable_thinking=True,
            reasoning_effort=effort,
            stream=stream,
        )
        code = extract_python_code(res.content, res.reasoning_content)
        grade = grade_solution(prob, code, timeout_s=exec_timeout_s, float_tol=float_tol)
        rec = {
            "question_id": prob.question_id,
            "title": prob.title,
            "difficulty": prob.difficulty,
            "platform": prob.platform,
            "splits": list(prob.splits),
            "passed": grade["passed"],
            "passed_cases": grade["passed_cases"],
            "total_cases": grade["total_cases"],
            "failure_reason": grade["failure_reason"],
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "think_tokens": res.think_tokens,
            "answer_tokens": res.answer_tokens,
            "think_token_source": res.think_token_source,
            "hit_max_tokens": res.hit_max_tokens,
            "ttft_s": round(res.ttft_s, 6),
            "wall_clock_s": round(res.e2e_s, 6),
            "decode_tok_s": round(res.decode_tok_s, 3),
            "e2e_tok_s": round(res.e2e_tok_s, 3),
            "mtp_acceptance_rate": res.mtp_acceptance_rate,
        }
        return idx, rec

    workers = max(1, int(concurrency))
    ordered_records: List[Optional[Dict[str, Any]]] = [None] * total_probs
    completed_count = 0
    if workers == 1 or total_probs <= 1:
        for idx, prob in enumerate(problems):
            _, rec = _eval_one((idx, prob))
            ordered_records[idx] = rec
            completed_count += 1
            _save_partial(ordered_records, completed_count)
            status = "PASS" if rec["passed"] else "FAIL"
            print(
                f"[lcb] {completed_count}/{total_probs} {rec['question_id']}: {status} "
                f"(think={rec['think_tokens']} tok, wall={rec['wall_clock_s']:.1f}s, "
                f"decode={rec['decode_tok_s']:.1f} tok/s)",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_one, (idx, prob)) for idx, prob in enumerate(problems)]
            for fut in as_completed(futs):
                idx, rec = fut.result()
                ordered_records[idx] = rec
                completed_count += 1
                _save_partial(ordered_records, completed_count)
                status = "PASS" if rec["passed"] else "FAIL"
                print(
                    f"[lcb] {completed_count}/{total_probs} {rec['question_id']}: {status} "
                    f"(think={rec['think_tokens']} tok, wall={rec['wall_clock_s']:.1f}s, "
                    f"decode={rec['decode_tok_s']:.1f} tok/s)",
                    flush=True,
                )

    records: List[Dict[str, Any]] = [r for r in ordered_records if r is not None]

    total_suite_wall_s = time.perf_counter() - suite_start
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    total_inference_wall_s = sum(r["wall_clock_s"] for r in records)
    think_list = [r["think_tokens"] for r in records]
    comp_list = [r["completion_tokens"] for r in records]
    decode_rates = [r["decode_tok_s"] for r in records if r["decode_tok_s"] > 0]
    e2e_rates = [r["e2e_tok_s"] for r in records if r["e2e_tok_s"] > 0]
    truncated = sum(1 for r in records if r["hit_max_tokens"])

    splits_summary = {
        "all33": _summarize_split(records, "all33"),
        "hardest13": _summarize_split(records, "hardest13"),
        "expanded104": _summarize_split(records, "expanded104"),
    }

    return {
        "suite": "livecodebench_v6",
        "dataset_source": dataset_source,
        "grading_contract": {
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "effort": effort,
            "float_tol": float_tol,
            "enable_thinking": True,
        },
        "total": total,
        "passed": passed,
        "pass_at_1": (passed / total) if total > 0 else 0.0,
        "truncated_count": truncated,
        "truncation_rate": (truncated / total) if total > 0 else 0.0,
        "mean_think_tokens": round(statistics.mean(think_list), 2) if think_list else 0.0,
        "median_think_tokens": round(statistics.median(think_list), 2) if think_list else 0.0,
        "mean_completion_tokens": round(statistics.mean(comp_list), 2) if comp_list else 0.0,
        "mean_decode_tok_s": round(statistics.mean(decode_rates), 2) if decode_rates else 0.0,
        "mean_e2e_tok_s": round(statistics.mean(e2e_rates), 2) if e2e_rates else 0.0,
        "total_inference_wall_clock_s": round(total_inference_wall_s, 4),
        "total_suite_wall_clock_s": round(total_suite_wall_s, 4),
        "mean_wall_clock_s_per_problem": (
            round(total_inference_wall_s / total, 4) if total > 0 else None
        ),
        "wall_clock_s_per_solved_problem": (
            round(total_inference_wall_s / passed, 4) if passed > 0 else None
        ),
        "splits": splits_summary,
        "problems": records,
    }
