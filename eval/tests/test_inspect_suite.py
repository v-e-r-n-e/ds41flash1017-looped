"""Unit tests for inspect_suite, --suite standard wiring, Standard Benchmarks reporting, and fetch_lcb_data."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error
import zipfile

from eval.fetch_lcb_data import fetch_lcb_data, main as fetch_main, verify_bench_data
from eval.report import generate_comparison_report
from eval.run_eval import build_arg_parser, main as run_eval_main, run_evaluation
from eval.suites.inspect_suite import (
    CANONICAL_INSPECT_TASKS,
    PUBLISHED_REFERENCE_ANCHORS,
    build_inspect_eval_command,
    normalize_openai_base_url,
    parse_inspect_log,
    parse_inspect_log_dir,
    resolve_inspect_prefix,
    run_inspect_suite,
)


def _write_synthetic_eval_zip(
    path: Path,
    *,
    task: str,
    model: str = "openai/DeepSeek-V4.1-Flash",
    accuracy: float = 0.75,
    stderr: float = 0.05,
    metric_name: str = "accuracy",
    started_at: str = "2026-12-03T12:00:00+00:00",
    completed_at: str = "2026-12-03T12:01:00+00:00",
    sample_specs: list | None = None,
    include_samples_dir: bool = True,
    include_reductions: bool = True,
    agg_reasoning_tokens: int | None = None,
    agg_total_tokens: int | None = None,
) -> Path:
    """Create a realistic UK AISI Inspect `.eval` ZIP archive on disk."""
    if sample_specs is None:
        sample_specs = [
            {"id": 1, "value": 1.0, "reasoning_tokens": 1200, "total_tokens": 1600, "total_time": 12.0},
            {"id": 2, "value": 1.0, "reasoning_tokens": 1000, "total_tokens": 1400, "total_time": 10.0},
            {"id": 3, "value": 1.0, "reasoning_tokens": 1400, "total_tokens": 1800, "total_time": 18.0},
            {"id": 4, "value": 0.0, "reasoning_tokens": 1600, "total_tokens": 2000, "total_time": 20.0},
        ]

    total_reasoning = (
        agg_reasoning_tokens
        if agg_reasoning_tokens is not None
        else sum(s["reasoning_tokens"] for s in sample_specs)
    )
    total_tokens = (
        agg_total_tokens
        if agg_total_tokens is not None
        else sum(s["total_tokens"] for s in sample_specs)
    )

    header = {
        "version": 2,
        "status": "success",
        "eval": {
            "task": task,
            "model": model,
            "dataset": {"samples": len(sample_specs)},
            "config": {"seed": 42},
        },
        "results": {
            "total_samples": len(sample_specs),
            "completed_samples": len(sample_specs),
            "scores": [
                {
                    "name": "choice",
                    "scorer": "choice",
                    "metrics": {
                        metric_name: {"name": metric_name, "value": accuracy},
                        "stderr": {"name": "stderr", "value": stderr},
                    },
                }
            ],
        },
        "stats": {
            "started_at": started_at,
            "completed_at": completed_at,
            "model_usage": {
                model: {
                    "input_tokens": max(0, total_tokens - total_reasoning),
                    "output_tokens": total_reasoning,
                    "total_tokens": total_tokens,
                    "reasoning_tokens": total_reasoning,
                }
            },
        },
    }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("header.json", json.dumps(header, indent=2))
        if include_reductions:
            reductions = [
                {
                    "scorer": "choice",
                    "samples": [{"id": s["id"], "value": s["value"]} for s in sample_specs],
                }
            ]
            zf.writestr("reductions.json", json.dumps(reductions, indent=2))
        if include_samples_dir:
            for s in sample_specs:
                sample_doc = {
                    "id": s["id"],
                    "epoch": 1,
                    "total_time": s.get("total_time", 15.0),
                    "scores": {"choice": {"value": s["value"]}},
                    "model_usage": {
                        model: {
                            "input_tokens": max(0, s["total_tokens"] - s["reasoning_tokens"]),
                            "output_tokens": s["reasoning_tokens"],
                            "total_tokens": s["total_tokens"],
                            "reasoning_tokens": s["reasoning_tokens"],
                        }
                    },
                }
                zf.writestr(f"samples/{s['id']}_epoch_1.json", json.dumps(sample_doc))
    return path


class TestInspectCommandBuilder(unittest.TestCase):
    def test_default_command_with_inspect_on_path_thinking_enabled(self) -> None:
        fake_which = lambda name: "/usr/local/bin/inspect" if name == "inspect" else None
        cmd, cfg = build_inspect_eval_command(
            base_url="http://127.0.0.1:8000",
            model="DeepSeek-V4.1-Flash",
            log_dir="/tmp/inspect_logs",
            which_fn=fake_which,
        )
        self.assertEqual(cmd[0], "/usr/local/bin/inspect")
        self.assertEqual(cmd[1], "eval")
        self.assertEqual(tuple(cmd[2:7]), CANONICAL_INSPECT_TASKS)
        self.assertIn("--model", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "openai/DeepSeek-V4.1-Flash")
        self.assertEqual(cmd[cmd.index("--model-base-url") + 1], "http://127.0.0.1:8000/v1")
        self.assertEqual(cmd[cmd.index("-M") + 1], "responses_api=false")
        self.assertEqual(
            cmd[cmd.index("--extra-body") + 1],
            '{"chat_template_kwargs": {"enable_thinking": true}}',
        )
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "32768")
        self.assertEqual(cmd[cmd.index("--temperature") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--seed") + 1], "42")
        self.assertEqual(cmd[cmd.index("--max-connections") + 1], "16")
        self.assertEqual(cmd[cmd.index("--log-format") + 1], "json")
        self.assertEqual(cmd[cmd.index("--log-dir") + 1], "/tmp/inspect_logs")
        self.assertEqual(cfg["log_format"], "json")
        self.assertTrue(cfg["binary_available"])
        self.assertTrue(cfg["enable_thinking"])

    def test_uvx_fallback_and_non_thinking_mode_with_limit_and_epochs(self) -> None:
        fake_which = lambda name: "/usr/local/bin/uvx" if name == "uvx" else None
        cmd, cfg = build_inspect_eval_command(
            base_url="http://127.0.0.1:8000/v1/",
            model="DeepSeek-V4.1-Flash",
            tasks="ifeval,bfcl",
            enable_thinking=False,
            max_tokens=4096,
            limit=100,
            epochs=4,
            max_connections=8,
            log_dir="results/nonthink",
            which_fn=fake_which,
        )
        self.assertEqual(
            cmd[:10],
            [
                "/usr/local/bin/uvx",
                "--from",
                "inspect-ai",
                "--with",
                "inspect-evals",
                "--with",
                "git+https://github.com/josejg/instruction_following_eval",
                "--with",
                "openai",
                "inspect",
            ],
        )
        self.assertEqual(cmd[10], "eval")
        self.assertEqual(cmd[11:13], ["inspect_evals/ifeval", "inspect_evals/bfcl"])
        self.assertEqual(cmd[cmd.index("--model-base-url") + 1], "http://127.0.0.1:8000/v1")
        self.assertEqual(
            cmd[cmd.index("--extra-body") + 1],
            '{"chat_template_kwargs": {"enable_thinking": false}}',
        )
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "4096")
        self.assertEqual(cmd[cmd.index("--log-format") + 1], "json")
        self.assertEqual(cmd[cmd.index("--limit") + 1], "100")
        self.assertEqual(cmd[cmd.index("--epochs") + 1], "4")
        self.assertEqual(cmd[cmd.index("--max-connections") + 1], "8")
        self.assertFalse(cfg["enable_thinking"])
        self.assertEqual(cfg["log_format"], "json")
        self.assertTrue(cfg["binary_available"])

    def test_resolve_prefix_when_neither_installed_allows_dry_run(self) -> None:
        prefix, available = resolve_inspect_prefix(which_fn=lambda _: None)
        self.assertEqual(
            prefix,
            [
                "uvx",
                "--from",
                "inspect-ai",
                "--with",
                "inspect-evals",
                "--with",
                "git+https://github.com/josejg/instruction_following_eval",
                "--with",
                "openai",
                "inspect",
            ],
        )
        self.assertFalse(available)

        self.assertEqual(normalize_openai_base_url("http://host:8000"), "http://host:8000/v1")
        self.assertEqual(normalize_openai_base_url("http://host:8000/v1/"), "http://host:8000/v1")
        self.assertEqual(normalize_openai_base_url(""), "")


class TestInspectLogParsing(unittest.TestCase):
    def test_parse_eval_zip_with_header_reductions_and_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="inspect_zip_") as tmpdir:
            log_file = Path(tmpdir) / "2026-12-03_gpqa_diamond.eval"
            _write_synthetic_eval_zip(
                log_file,
                task="inspect_evals/gpqa_diamond",
                accuracy=0.75,
                started_at="2026-12-03T12:00:00Z",
                completed_at="2026-12-03T12:01:00Z",
            )
            parsed = parse_inspect_log(log_file)
            self.assertEqual(parsed["task"], "inspect_evals/gpqa_diamond")
            self.assertEqual(parsed["task_key"], "gpqa_diamond")
            self.assertEqual(parsed["status"], "success")
            self.assertAlmostEqual(parsed["accuracy"], 0.75, places=6)
            self.assertEqual(parsed["samples"], 4)
            self.assertAlmostEqual(parsed["solved"], 3.0, places=4)
            # mean of [1200, 1000, 1400, 1600] = 1300; [1600, 1400, 1800, 2000] = 1700
            self.assertAlmostEqual(parsed["mean_reasoning_tokens"], 1300.0, places=2)
            self.assertAlmostEqual(parsed["mean_total_tokens"], 1700.0, places=2)
            self.assertAlmostEqual(parsed["wall_clock_seconds"], 60.0, places=4)
            self.assertAlmostEqual(parsed["seconds_per_solved"], 20.0, places=4)

    def test_parse_eval_zip_header_only_ifeval_metric(self) -> None:
        with tempfile.TemporaryDirectory(prefix="inspect_ifeval_") as tmpdir:
            log_file = Path(tmpdir) / "ifeval_run.eval"
            _write_synthetic_eval_zip(
                log_file,
                task="inspect_evals/ifeval",
                accuracy=0.875,
                metric_name="final_acc",
                started_at="2026-12-03T12:00:00+00:00",
                completed_at="2026-12-03T12:00:35+00:00",
                include_samples_dir=False,
                include_reductions=False,
                agg_reasoning_tokens=3200,
                agg_total_tokens=4800,
            )
            parsed = parse_inspect_log(log_file)
            self.assertEqual(parsed["task_key"], "ifeval")
            self.assertAlmostEqual(parsed["accuracy"], 0.875, places=6)
            self.assertEqual(parsed["samples"], 4)
            self.assertAlmostEqual(parsed["solved"], 3.5, places=4)
            self.assertAlmostEqual(parsed["mean_reasoning_tokens"], 800.0, places=2)
            self.assertAlmostEqual(parsed["mean_total_tokens"], 1200.0, places=2)
            self.assertAlmostEqual(parsed["wall_clock_seconds"], 35.0, places=4)
            self.assertAlmostEqual(parsed["seconds_per_solved"], 10.0, places=4)

    def test_parse_plain_json_inspect_log_with_think_fallback_and_letter_scores(self) -> None:
        with tempfile.TemporaryDirectory(prefix="inspect_json_") as tmpdir:
            json_log = Path(tmpdir) / "aime2025.json"
            doc = {
                "version": 2,
                "status": "success",
                "eval": {
                    "task": "inspect_evals/aime2025",
                    "model": "openai/DeepSeek-V4.1-Flash",
                    "dataset": {"samples": 2},
                },
                "results": {
                    "total_samples": 2,
                    "completed_samples": 2,
                    "scores": [],
                },
                "stats": {},
                "samples": [
                    {
                        "id": 1,
                        "total_time": 14.0,
                        "scores": {"match": {"value": "C"}},
                        "output": {
                            "usage": {"input_tokens": 200, "output_tokens": 600, "total_tokens": 800},
                            "choices": [
                                {
                                    "message": {
                                        "content": "<think>" + ("a" * 400) + "</think>\n42"
                                    }
                                }
                            ],
                        },
                    },
                    {
                        "id": 2,
                        "total_time": 16.0,
                        "scores": {"match": {"value": "I"}},
                        "output": {
                            "usage": {"input_tokens": 200, "output_tokens": 400, "total_tokens": 600},
                            "choices": [
                                {
                                    "message": {
                                        "content": "<think>" + ("b" * 200) + "</think>\n99"
                                    }
                                }
                            ],
                        },
                    },
                ],
            }
            json_log.write_text(json.dumps(doc), encoding="utf-8")
            parsed = parse_inspect_log(json_log)
            self.assertEqual(parsed["task_key"], "aime2025")
            self.assertAlmostEqual(parsed["accuracy"], 0.5, places=6)
            self.assertEqual(parsed["samples"], 2)
            self.assertAlmostEqual(parsed["solved"], 1.0, places=4)
            # Estimated reasoning tokens: 400/4=100 and 200/4=50 -> mean 75.0
            self.assertAlmostEqual(parsed["mean_reasoning_tokens"], 75.0, places=2)
            self.assertAlmostEqual(parsed["mean_total_tokens"], 700.0, places=2)
            self.assertAlmostEqual(parsed["wall_clock_seconds"], 30.0, places=4)
            self.assertAlmostEqual(parsed["seconds_per_solved"], 30.0, places=4)

            dir_map = parse_inspect_log_dir(tmpdir)
            self.assertIn("aime2025", dir_map)


class TestRunInspectAndRunEvalWiring(unittest.TestCase):
    def test_run_eval_standard_and_inspect_alias_dry_run(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--profile-name",
                "looped-flare-post-mtp",
                "--base-url",
                "http://127.0.0.1:8000",
                "--loop-depth",
                "2",
                "--suite",
                "standard",
                "--inspect-limit",
                "50",
                "--inspect-epochs",
                "2",
                "--enable-thinking",
                "false",
                "--dry-run",
            ]
        )
        res = run_evaluation(args)
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["plan"]["suites"], ["standard"])
        std_cfg = res["plan"]["standard_config"]
        self.assertIn("eval", std_cfg["command"])
        self.assertIn("inspect_evals/gpqa_diamond", std_cfg["command"])
        self.assertIn("inspect_evals/mmlu_pro", std_cfg["command"])
        self.assertIn('{"chat_template_kwargs": {"enable_thinking": false}}', std_cfg["command"])
        self.assertIn("--log-format", std_cfg["command"])
        self.assertEqual(std_cfg["command"][std_cfg["command"].index("--log-format") + 1], "json")
        self.assertIn("--limit", std_cfg["command"])
        self.assertIn("50", std_cfg["command"])
        self.assertIn("--epochs", std_cfg["command"])
        self.assertIn("2", std_cfg["command"])

        # Alias `inspect` -> `standard`
        args_alias = parser.parse_args(
            ["--profile-name", "p", "--suite", "inspect", "--dry-run"]
        )
        self.assertEqual(run_evaluation(args_alias)["plan"]["suites"], ["standard"])

        # `--suite all` remains stdlib-only; `--suite full` and `--include-standard` include standard
        args_all = parser.parse_args(["--profile-name", "p", "--suite", "all", "--dry-run"])
        self.assertEqual(
            run_evaluation(args_all)["plan"]["suites"],
            ["livecodebench", "speed", "regression"],
        )
        args_full = parser.parse_args(["--profile-name", "p", "--suite", "full", "--dry-run"])
        self.assertEqual(
            run_evaluation(args_full)["plan"]["suites"],
            ["livecodebench", "speed", "regression", "standard"],
        )
        args_inc = parser.parse_args(
            ["--profile-name", "p", "--suite", "all", "--include-standard", "--dry-run"]
        )
        self.assertEqual(
            run_evaluation(args_inc)["plan"]["suites"],
            ["livecodebench", "speed", "regression", "standard"],
        )

    def test_mocked_subprocess_run_inspect_and_run_eval(self) -> None:
        with tempfile.TemporaryDirectory(prefix="inspect_exec_") as tmpdir:
            out_dir = Path(tmpdir) / "out"
            log_dir = Path(tmpdir) / "logs"
            captured_calls = []

            def fake_run(cmd, env=None, capture_output=True, text=True, timeout=None, check=False):
                captured_calls.append({"cmd": list(cmd), "env": dict(env or {})})
                ld = Path(cmd[cmd.index("--log-dir") + 1])
                ld.mkdir(parents=True, exist_ok=True)
                _write_synthetic_eval_zip(
                    ld / "gpqa_diamond.eval",
                    task="inspect_evals/gpqa_diamond",
                    accuracy=0.80,
                    started_at="2026-12-03T12:00:00Z",
                    completed_at="2026-12-03T12:00:40Z",
                )
                _write_synthetic_eval_zip(
                    ld / "bfcl.eval",
                    task="inspect_evals/bfcl",
                    accuracy=0.75,
                    started_at="2026-12-03T12:01:00Z",
                    completed_at="2026-12-03T12:01:30Z",
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            res = run_inspect_suite(
                base_url="http://127.0.0.1:8000",
                model="DeepSeek-V4.1-Flash",
                tasks="gpqa_diamond,bfcl",
                log_dir=str(log_dir),
                which_fn=lambda name: "/usr/bin/inspect" if name == "inspect" else None,
                runner_fn=fake_run,
            )
            self.assertFalse(res["dry_run"])
            self.assertEqual(len(captured_calls), 1)
            self.assertEqual(captured_calls[0]["env"]["OPENAI_BASE_URL"], "http://127.0.0.1:8000/v1")
            self.assertTrue(bool(captured_calls[0]["env"]["OPENAI_API_KEY"]))
            self.assertEqual(res["summary"]["tasks_requested"], 2)
            self.assertEqual(res["summary"]["tasks_completed"], 2)
            self.assertAlmostEqual(res["tasks"]["gpqa_diamond"]["accuracy"], 0.80, places=6)
            self.assertAlmostEqual(res["tasks"]["bfcl"]["accuracy"], 0.75, places=6)

            # Now test end-to-end through eval/run_eval.py CLI with mocked subprocess.run + shutil.which
            with mock.patch("eval.suites.inspect_suite.shutil.which", side_effect=lambda n: "/usr/bin/inspect" if n == "inspect" else None), \
                 mock.patch("eval.suites.inspect_suite.subprocess.run", side_effect=fake_run):
                rc = run_eval_main(
                    [
                        "--base-url",
                        "http://127.0.0.1:8000",
                        "--profile-name",
                        "looped-flare-post-mtp",
                        "--loop-depth",
                        "2",
                        "--suite",
                        "standard",
                        "--inspect-tasks",
                        "gpqa_diamond,bfcl",
                        "--output-dir",
                        str(out_dir),
                    ]
                )
                self.assertEqual(rc, 0)
                std_json = json.loads(
                    (out_dir / "looped-flare-post-mtp_standard.json").read_text(encoding="utf-8")
                )
                eval_json = json.loads(
                    (out_dir / "looped-flare-post-mtp_eval.json").read_text(encoding="utf-8")
                )
                self.assertIn("gpqa_diamond", std_json["tasks"])
                self.assertIn("bfcl", eval_json["suites"]["standard"]["tasks"])

    def test_nonzero_inspect_exit_raises_runtime_error(self) -> None:
        def failing_run(cmd, **_kwargs):
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="connection refused")

        with tempfile.TemporaryDirectory(prefix="inspect_fail_") as tmpdir:
            with self.assertRaises(RuntimeError) as ctx:
                run_inspect_suite(
                    base_url="http://127.0.0.1:8000",
                    log_dir=tmpdir,
                    which_fn=lambda n: "/usr/bin/inspect" if n == "inspect" else None,
                    runner_fn=failing_run,
                )
            self.assertIn("exited with code 2", str(ctx.exception))


class TestStandardBenchmarksReporting(unittest.TestCase):
    def _make_profile_doc(self, name: str, loop_depth: int, acc_shift: float, think_scale: float, sps_scale: float) -> dict:
        base_tasks = {
            "gpqa_diamond": (0.720, 4800.0, 2.40),
            "aime2025": (0.767, 9200.0, 6.10),
            "ifeval": (0.835, 950.0, 0.45),
            "bfcl": (0.640, 1100.0, 0.70),
            "mmlu_pro": (0.820, 2100.0, 1.15),
        }
        tasks = {}
        for k, (acc, th, sps) in base_tasks.items():
            tasks[k] = {
                "task": f"inspect_evals/{k}",
                "task_key": k,
                "status": "success",
                "accuracy": round(min(1.0, acc + acc_shift), 4),
                "samples": 50,
                "mean_reasoning_tokens": round(th * think_scale, 1),
                "mean_total_tokens": round(th * think_scale + 400.0, 1),
                "wall_clock_seconds": round(sps * sps_scale * 40.0, 2),
                "seconds_per_solved": round(sps * sps_scale, 3),
            }
        return {
            "metadata": {
                "profile_name": name,
                "model": "DeepSeek-V4.1-Flash",
                "loop_depth": loop_depth,
            },
            "suites": {
                "standard": {
                    "suite": "standard",
                    "harness": "inspect_ai",
                    "tasks": tasks,
                }
            },
        }

    def test_report_renders_standard_benchmarks_table_with_anchors(self) -> None:
        docs = [
            self._make_profile_doc("stock-flare", 1, 0.0, 1.0, 1.0),
            self._make_profile_doc("vllm-loop", 2, 0.06, 0.74, 1.85),
            self._make_profile_doc("looped-flare-post-mtp", 2, 0.065, 0.73, 0.88),
        ]
        rep_json, rep_md = generate_comparison_report(docs)

        self.assertIn("standard_benchmarks", rep_json)
        sb = rep_json["standard_benchmarks"]
        self.assertEqual(
            sb["benchmarks"],
            ["gpqa_diamond", "aime2025", "ifeval", "bfcl", "mmlu_pro"],
        )
        self.assertEqual(sb["profiles"], ["stock-flare", "vllm-loop", "looped-flare-post-mtp"])
        self.assertIn("gpqa_diamond", sb["by_benchmark"])
        self.assertEqual(
            sb["by_benchmark"]["gpqa_diamond"]["reference_anchors"]["deepseek_r1"],
            PUBLISHED_REFERENCE_ANCHORS["gpqa_diamond"]["deepseek_r1"],
        )

        # Markdown assertions
        self.assertIn("## 5. Standard Benchmarks (`inspect_evals`)", rep_md)
        self.assertIn("DeepSeek-R1 / R1-0528 / Qwen3-235B", rep_md)
        self.assertIn("**GPQA Diamond** (`gpqa_diamond`)", rep_md)
        self.assertIn("**AIME 2025** (`aime2025`)", rep_md)
        self.assertIn("**IFEval** (`ifeval`)", rep_md)
        self.assertIn("**BFCL** (`bfcl`)", rep_md)
        self.assertIn("**MMLU-Pro** (`mmlu_pro`)", rep_md)
        self.assertIn("**Macro Mean**", rep_md)
        self.assertIn("stock-flare (T=1)", rep_md)
        self.assertIn("vllm-loop (T=2)", rep_md)
        self.assertIn("looped-flare-post-mtp (T=2)", rep_md)
        self.assertIn("R1 71.5% / R1-0528 ~81.0% / Qwen3-235B ~81.1%", rep_md)

    def test_report_omits_standard_benchmarks_when_absent(self) -> None:
        rep_json, rep_md = generate_comparison_report(
            [{"profile_name": "stock-flare", "loop_depth": 1, "c1_tetris_decode_tok_s": 678.3}]
        )
        self.assertNotIn("standard_benchmarks", rep_json)
        self.assertNotIn("Standard Benchmarks (`inspect_evals`)", rep_md)


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class TestFetchLcbData(unittest.TestCase):
    def test_fetch_lcb_data_dry_run_makes_no_network_calls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fetch_dry_") as tmpdir:
            res = fetch_lcb_data(output_dir=tmpdir, dry_run=True)
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["repo"], "jasontitus/dsv41-loop-eval")
            self.assertIn("api.github.com/repos/jasontitus/dsv41-loop-eval/contents/bench_data", res["discovery_api_url"])
            names = [f["name"] for f in res["expected_files"]]
            self.assertIn("all33.txt", names)
            self.assertIn("r13.txt", names)
            self.assertEqual(fetch_main(["--output-dir", tmpdir, "--dry-run"]), 0)

    def test_fetch_lcb_data_mocked_download_and_verify_only(self) -> None:
        jsonl_payload = "\n".join(
            [
                json.dumps(
                    {
                        "question_id": "abc_350_f",
                        "question_title": "Sample Hard",
                        "question_content": "Print input",
                        "difficulty": "hard",
                        "platform": "atcoder",
                        "public_test_cases": [{"input": "1\n", "output": "1\n", "testtype": "stdin"}],
                    }
                ),
                json.dumps(
                    {
                        "question_id": "lc_1001",
                        "question_title": "Sample Medium",
                        "question_content": "Print 2",
                        "difficulty": "medium",
                        "platform": "leetcode",
                        "public_test_cases": [{"input": "2\n", "output": "2\n", "testtype": "stdin"}],
                    }
                ),
            ]
        ) + "\n"

        contents_listing = [
            {
                "type": "file",
                "name": "all33.txt",
                "download_url": "https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/bench_data/all33.txt",
            },
            {
                "type": "file",
                "name": "r13.txt",
                "download_url": "https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/bench_data/r13.txt",
            },
            {
                "type": "file",
                "name": "lcb_v6.jsonl",
                "download_url": "https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/bench_data/lcb_v6.jsonl",
            },
        ]
        url_map = {
            "https://api.github.com/repos/jasontitus/dsv41-loop-eval/contents/bench_data?ref=main": json.dumps(
                contents_listing
            ).encode("utf-8"),
            contents_listing[0]["download_url"]: b"abc_350_f\nlc_1001\n",
            contents_listing[1]["download_url"]: b"abc_350_f\n",
            contents_listing[2]["download_url"]: jsonl_payload.encode("utf-8"),
        }

        def fake_urlopen(req, timeout=30.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url not in url_map:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return _FakeHTTPResponse(url_map[url])

        with tempfile.TemporaryDirectory(prefix="fetch_ok_") as tmpdir:
            res = fetch_lcb_data(output_dir=tmpdir, opener=fake_urlopen)
            self.assertFalse(res["dry_run"])
            self.assertEqual(res["discovery_mode"], "github_contents_api")
            self.assertTrue(res["verification"]["valid"])
            self.assertEqual(res["verification"]["loader_counts"]["all33"], 2)
            self.assertEqual(res["verification"]["loader_counts"]["hardest13"], 1)
            self.assertTrue((Path(tmpdir) / "manifest.json").is_file())

            # Offline verify-only should also succeed
            ver = verify_bench_data(tmpdir)
            self.assertTrue(ver["valid"])
            self.assertEqual(fetch_main(["--output-dir", tmpdir, "--verify-only"]), 0)

    def test_verify_bench_data_detects_missing_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fetch_empty_") as tmpdir:
            ver = verify_bench_data(tmpdir)
            self.assertFalse(ver["valid"])
            self.assertTrue(any("all33.txt" in e for e in ver["errors"]))
            self.assertTrue(any(".jsonl" in e for e in ver["errors"]))


if __name__ == "__main__":
    unittest.main()
