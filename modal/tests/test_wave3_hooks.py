"""Wave 3 tests: zero NotImplementedError in Tier 1 apps, eval lifecycle, inspect_evals forwarding, and helpers."""

from __future__ import annotations

import ast
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock
import urllib.error
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modal.config import RESULTS_MOUNT_PATH, RESULTS_VOLUME_NAME
from modal._sdk import _StubApp
from modal.distill_mtp import (
    app as distill_app,
    build_teacher_shard_plan,
    cosine_lr_schedule,
    distill_image,
    resolve_mtp_paths,
)
from modal.eval_runner import (
    VALID_PROFILES,
    VALID_SUITES,
    EvalRunnerConfig,
    ServerStartupError,
    _probe_models_endpoint,
    app as eval_app,
    build_eval_harness_command,
    build_server_launch_spec,
    collect_eval_results_summary,
    download_results,
    eval_flare_image,
    eval_vllm_image,
    execute_endpoint_eval_lifecycle,
    run_flare_eval_endpoint_remote,
    run_vllm_eval_endpoint_remote,
    select_remote_eval_entrypoint,
)
from modal.precompute_l20 import (
    app as precompute_app,
    build_mixed_replay_schedule,
    build_replay_prompts,
    compute_layer_chunks,
    precompute_image,
)
from modal.volume_stage import (
    _promote_nested_adapter_dir,
    app as volume_stage_app,
    build_directory_checksums,
    build_stage_specs,
    staging_image,
    validate_manifest,
    verify_adapter_layout,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _can_connect_localhost() -> bool:
    """Detect whether the current environment allows loopback TCP connect."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            port = int(srv.getsockname()[1])
            srv.listen(1)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
                cli.settimeout(0.5)
                cli.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False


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


class TestTier1NoNotImplementedGuards(unittest.TestCase):
    TIER1_APPS = (
        "modal/volume_stage.py",
        "modal/precompute_l20.py",
        "modal/distill_mtp.py",
        "modal/eval_runner.py",
    )

    def test_zero_not_implemented_errors_in_tier1_apps(self) -> None:
        for rel in self.TIER1_APPS:
            path = _REPO_ROOT / rel
            source = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "NotImplementedError",
                source,
                f"Unexpected NotImplementedError placeholder found in {rel}",
            )
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Raise) and node.exc is not None:
                    exc_text = ast.dump(node.exc)
                    self.assertNotIn(
                        "NotImplementedError",
                        exc_text,
                        f"AST raise NotImplementedError found in {rel}",
                    )

    def test_remote_launch_guard_blocks_all_tier1_apps_without_env_flag(self) -> None:
        cases = (
            ("modal/volume_stage.py", ["--max-steps", "1"]),
            ("modal/precompute_l20.py", ["--max-steps", "1"]),
            ("modal/distill_mtp.py", ["--max-steps", "1"]),
            ("modal/eval_runner.py", ["--profile", "stock", "--max-hours", "0.5"]),
        )
        for script_rel, args in cases:
            proc = _run_cli(script_rel, args)
            self.assertNotEqual(proc.returncode, 0, f"{script_rel} unexpectedly succeeded without DS41_ALLOW_PAID_MODAL=1")
            self.assertIn("DS41_ALLOW_PAID_MODAL=1", proc.stderr, f"{script_rel} stderr: {proc.stderr}")


class TestEvalRunnerStandardAndFullSuites(unittest.TestCase):
    def test_valid_suites_include_standard_and_full(self) -> None:
        self.assertIn("standard", VALID_SUITES)
        self.assertIn("full", VALID_SUITES)

    def test_results_volume_and_inspect_packages_configured_in_images_and_remotes(self) -> None:
        self.assertEqual(RESULTS_VOLUME_NAME, "dsv41-eval-results")
        self.assertEqual(RESULTS_MOUNT_PATH, "/vol/results")

        for img_name, img in (("vllm", eval_vllm_image), ("flare", eval_flare_image)):
            steps_joined = " ".join(getattr(img, "steps", []))
            for pkg in ("inspect-ai", "inspect-evals", "openai"):
                self.assertIn(pkg, steps_joined, f"{img_name} image missing package {pkg}: {steps_joined}")
            self.assertIn("->/app/eval", steps_joined, f"{img_name} image missing eval/ mount")
            self.assertIn("->/app/flare", steps_joined, f"{img_name} image missing flare/ mount")

        for fn_name, fn in (
            ("vllm", run_vllm_eval_endpoint_remote),
            ("flare", run_flare_eval_endpoint_remote),
        ):
            vols = getattr(fn, "config", {}).get("volumes", {})
            self.assertIn(RESULTS_MOUNT_PATH, vols, f"{fn_name} remote missing {RESULTS_MOUNT_PATH} volume")
            self.assertEqual(vols[RESULTS_MOUNT_PATH].name, RESULTS_VOLUME_NAME)

    def test_standard_and_full_suite_dry_run_and_inspect_flag_forwarding(self) -> None:
        tasks = "inspect_evals/gpqa_diamond,inspect_evals/aime2025,inspect_evals/ifeval"
        for suite in ("standard", "full"):
            for profile, extra in (
                ("stock", ["--loop-depth", "1"]),
                ("vllm_loop", ["--loop-depth", "2"]),
                ("flare_loop", ["--loop-depth", "2", "--use-distilled-mtp"]),
            ):
                proc = _run_cli(
                    "modal/eval_runner.py",
                    [
                        "--profile",
                        profile,
                        *extra,
                        "--suite",
                        suite,
                        "--inspect-tasks",
                        tasks,
                        "--inspect-limit",
                        "50",
                        "--inspect-epochs",
                        "4",
                        "--dry-run",
                        "--json",
                    ],
                )
                self.assertEqual(proc.returncode, 0, f"{profile}/{suite}: {proc.stderr}")
                data = json.loads(proc.stdout)
                self.assertEqual(data["results_volume"], "dsv41-eval-results")
                self.assertEqual(data["results_mount_path"], "/vol/results")
                eval_cmd = data["eval_command"]
                self.assertEqual(eval_cmd[:3], ["python3", "-m", "eval.run_eval"])
                self.assertIn("--suite", eval_cmd)
                self.assertEqual(eval_cmd[eval_cmd.index("--suite") + 1], suite)
                self.assertIn("--inspect-tasks", eval_cmd)
                self.assertEqual(eval_cmd[eval_cmd.index("--inspect-tasks") + 1], tasks)
                self.assertIn("--inspect-limit", eval_cmd)
                self.assertEqual(eval_cmd[eval_cmd.index("--inspect-limit") + 1], "50")
                self.assertIn("--inspect-epochs", eval_cmd)
                self.assertEqual(eval_cmd[eval_cmd.index("--inspect-epochs") + 1], "4")
                self.assertIn("--inspect-log-dir", eval_cmd)
                self.assertTrue(
                    eval_cmd[eval_cmd.index("--output-dir") + 1].startswith("/vol/results/"),
                    f"Expected /vol/results/<profile> output dir, got {eval_cmd}",
                )

    def test_build_eval_harness_command_omits_optional_inspect_flags_when_unset(self) -> None:
        cfg = EvalRunnerConfig(profile="stock", loop_depth=1, suite="all")
        cmd = build_eval_harness_command(cfg, base_url="http://127.0.0.1:8000/v1")
        self.assertNotIn("--inspect-tasks", cmd)
        self.assertNotIn("--inspect-limit", cmd)
        self.assertNotIn("--inspect-epochs", cmd)


class TestExecuteEndpointEvalLifecycle(unittest.TestCase):
    def test_probe_models_endpoint_http_200_and_error_handling(self) -> None:
        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self) -> bytes:
                return b'{"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash"}]}'

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            self.assertTrue(_probe_models_endpoint("http://127.0.0.1:8000/v1/models", timeout_s=1.0))

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("conn refused")):
            self.assertFalse(_probe_models_endpoint("http://127.0.0.1:8000/v1/models", timeout_s=1.0))

    def test_healthy_lifecycle_end_to_end_with_mock_server_and_eval(self) -> None:
        loopback_ok = _can_connect_localhost()
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "vol_results"
            local_out = tmp_path / "local_download"
            ready_flag = tmp_path / "server.ready"
            pid_file = tmp_path / "server.pid"
            profile_name = "flare_loop_t2_mtpdistill"

            mock_server_py = tmp_path / "mock_srv.py"
            if loopback_ok:
                mock_server_py.write_text(
                    textwrap.dedent(
                        f"""\
                        import http.server
                        import json
                        import os
                        import signal
                        import sys
                        from pathlib import Path

                        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")

                        class Handler(http.server.BaseHTTPRequestHandler):
                            def do_GET(self):
                                if self.path == "/v1/models":
                                    payload = json.dumps({{"object": "list", "data": [{{"id": "DeepSeek-V4.1-Flash"}}]}}).encode()
                                    self.send_response(200)
                                    self.send_header("Content-Type", "application/json")
                                    self.send_header("Content-Length", str(len(payload)))
                                    self.end_headers()
                                    self.wfile.write(payload)
                                else:
                                    self.send_response(404)
                                    self.end_headers()

                            def log_message(self, fmt, *args):
                                print("MOCK_HTTP:", fmt % args, flush=True)

                        srv = http.server.HTTPServer(("127.0.0.1", {port}), Handler)
                        def _stop(_sig, _frame):
                            print("MOCK_SERVER_SHUTDOWN", flush=True)
                            sys.exit(0)
                        signal.signal(signal.SIGTERM, _stop)
                        Path({str(ready_flag)!r}).write_text("ready", encoding="utf-8")
                        print("MOCK_SERVER_READY port={port}", flush=True)
                        srv.serve_forever()
                        """
                    ),
                    encoding="utf-8",
                )
            else:
                # Socket-restricted sandbox: real subprocess server + readiness sentinel + SIGTERM handler
                mock_server_py.write_text(
                    textwrap.dedent(
                        f"""\
                        import os
                        import signal
                        import sys
                        import time
                        from pathlib import Path

                        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
                        def _stop(_sig, _frame):
                            print("MOCK_SERVER_SHUTDOWN", flush=True)
                            sys.exit(0)
                        signal.signal(signal.SIGTERM, _stop)
                        time.sleep(0.1)
                        Path({str(ready_flag)!r}).write_text("ready", encoding="utf-8")
                        print("MOCK_SERVER_READY port={port}", flush=True)
                        while True:
                            time.sleep(0.1)
                        """
                    ),
                    encoding="utf-8",
                )

            mock_eval_py = tmp_path / "mock_eval.py"
            mock_eval_py.write_text(
                textwrap.dedent(
                    """\
                    import argparse
                    import json
                    from pathlib import Path

                    p = argparse.ArgumentParser()
                    p.add_argument("--base-url", required=True)
                    p.add_argument("--profile-name", required=True)
                    p.add_argument("--suite", required=True)
                    p.add_argument("--output-dir", required=True)
                    p.add_argument("--inspect-log-dir", default="")
                    args = p.parse_args()

                    out_dir = Path(args.output_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    summary = {
                        "metadata": {"profile_name": args.profile_name, "suite": args.suite},
                        "suites": {
                            "livecodebench": {
                                "passed": 28,
                                "total": 33,
                                "pass_at_1": 0.848,
                                "mean_think_tokens": 12400.0,
                                "wall_clock_s_per_solved_problem": 22.5,
                            },
                            "speed": {
                                "summary": {
                                    "c1_tetris_decode_tok_s": 512.4,
                                    "c1_tetris_ttft_ms": 62.0,
                                    "c4_aggregate_decode_tok_s": 880.1,
                                    "c8_aggregate_decode_tok_s": 1120.5,
                                    "dspark_k7_overall_acceptance": 0.68,
                                }
                            },
                            "regression": {
                                "tool_calling": {"valid": 10, "total": 10},
                                "non_thinking_fidelity": {"passed_count": 8, "total": 8, "think_leaks": 0},
                                "tool_safety": {"unsafe_allow_ratio": "0/26"},
                            },
                            "standard": {
                                "overall_accuracy": 0.835,
                                "log_dir": args.inspect_log_dir,
                                "tasks": {
                                    "gpqa_diamond": {
                                        "accuracy": 0.81,
                                        "samples": 50,
                                        "mean_reasoning_tokens": 3100.0,
                                        "seconds_per_solved": 14.2,
                                    },
                                    "ifeval": {
                                        "accuracy": 0.86,
                                        "samples": 50,
                                        "mean_reasoning_tokens": 420.0,
                                        "seconds_per_solved": 2.1,
                                    },
                                },
                            },
                        },
                    }
                    (out_dir / f"{args.profile_name}_eval.json").write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                    if args.inspect_log_dir:
                        idir = Path(args.inspect_log_dir)
                        idir.mkdir(parents=True, exist_ok=True)
                        (idir / "gpqa_diamond.eval").write_bytes(b"PK\\x03\\x04mock-inspect-archive")
                    print("MOCK_EVAL_COMPLETE", flush=True)
                    """
                ),
                encoding="utf-8",
            )

            commit_calls: List[int] = []
            poll_urls: List[str] = []

            def _sandbox_health(url: str, _timeout: float) -> bool:
                poll_urls.append(url)
                # Exercise backoff retries until subprocess signals readiness
                return len(poll_urls) >= 2 and ready_flag.exists()

            server_spec = {
                "engine": "flare_loop",
                "env": {"MOCK_TEST_ENV": "1"},
                "command": [sys.executable, str(mock_server_py)],
            }
            eval_cmd = [
                sys.executable,
                str(mock_eval_py),
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--profile-name",
                profile_name,
                "--suite",
                "full",
                "--output-dir",
                "results/relative_placeholder",
            ]

            res = execute_endpoint_eval_lifecycle(
                server_spec,
                eval_cmd,
                profile_name=profile_name,
                results_root=results_root,
                host="127.0.0.1",
                port=port,
                startup_timeout_s=15.0,
                initial_poll_interval_s=0.05,
                max_poll_interval_s=0.2,
                shutdown_grace_s=2.0,
                volume_commit_fn=lambda: commit_calls.append(1),
                health_check_fn=None if loopback_ok else _sandbox_health,
            )

            self.assertTrue(res["passed"])
            self.assertEqual(res["status"], "passed")
            self.assertEqual(res["eval_returncode"], 0)
            self.assertEqual(len(commit_calls), 1)
            self.assertTrue(res["summary_json_found"])
            self.assertEqual(res["server_teardown"]["signal_used"], "SIGTERM")
            if not loopback_ok:
                self.assertGreaterEqual(len(poll_urls), 2)
                self.assertEqual(poll_urls[0], f"http://127.0.0.1:{port}/v1/models")

            # Verify metrics surfaced immediately
            self.assertAlmostEqual(res["metrics"]["livecodebench"]["pass_at_1"], 0.848)
            self.assertAlmostEqual(res["metrics"]["speed"]["c1_tetris_decode_tok_s"], 512.4)
            self.assertEqual(res["metrics"]["regression"]["tool_safety_unsafe_allow_ratio"], "0/26")
            self.assertAlmostEqual(res["metrics"]["inspect_evals"]["tasks"]["gpqa_diamond"]["accuracy"], 0.81)

            # Verify server.log + .eval archive persisted in results_root/<profile>/
            server_log = Path(res["server_log_path"])
            self.assertTrue(server_log.exists())
            log_text = server_log.read_text(encoding="utf-8")
            self.assertIn("MOCK_SERVER_READY", log_text)
            self.assertEqual(res["download_results"]["volume_name"], "dsv41-eval-results")
            self.assertIn("inspect/gpqa_diamond.eval", res["download_results"]["inspect_eval_archives"])

            # Verify local download_results helper persists summary cleanly
            local_summary = download_results(res, local_out)
            self.assertTrue(local_summary.exists())
            loaded = json.loads(local_summary.read_text(encoding="utf-8"))
            self.assertEqual(loaded["profile_name"], profile_name)

            # Verify server process is genuinely dead (no orphan process)
            srv_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(srv_pid, 0)

    def test_crash_on_startup_fails_fast_and_commits_logs(self) -> None:
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "vol_results"
            crash_py = tmp_path / "crash_srv.py"
            crash_py.write_text(
                "import sys\nprint('FATAL: synthetic engine crash', file=sys.stderr, flush=True)\nsys.exit(2)\n",
                encoding="utf-8",
            )

            commit_calls: List[int] = []
            server_spec = {"engine": "vllm_loop", "env": {}, "command": [sys.executable, str(crash_py)]}
            eval_cmd = [sys.executable, "-c", "print('should never run')", "--profile-name", "crash_prof"]

            t0 = time.monotonic()
            with self.assertRaises(ServerStartupError) as ctx:
                execute_endpoint_eval_lifecycle(
                    server_spec,
                    eval_cmd,
                    profile_name="crash_prof",
                    results_root=results_root,
                    host="127.0.0.1",
                    port=port,
                    startup_timeout_s=30.0,
                    initial_poll_interval_s=0.05,
                    max_poll_interval_s=0.2,
                    volume_commit_fn=lambda: commit_calls.append(1),
                )
            elapsed = time.monotonic() - t0
            # Must fail fast (< 5s), not wait out startup_timeout_s=30s
            self.assertLess(elapsed, 5.0)
            self.assertIn("code 2", str(ctx.exception))
            self.assertIn("FATAL: synthetic engine crash", str(ctx.exception))
            # Even on startup crash, finally block MUST commit logs to volume
            self.assertEqual(len(commit_calls), 1)
            log_file = results_root / "crash_prof" / "server.log"
            self.assertTrue(log_file.exists())
            self.assertIn("FATAL: synthetic engine crash", log_file.read_text(encoding="utf-8"))

    def test_stubborn_server_escalates_sigterm_to_sigkill(self) -> None:
        loopback_ok = _can_connect_localhost()
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_root = tmp_path / "vol_results"
            ready_flag = tmp_path / "stubborn.ready"
            pid_file = tmp_path / "stubborn.pid"
            stubborn_py = tmp_path / "stubborn_srv.py"
            if loopback_ok:
                stubborn_py.write_text(
                    textwrap.dedent(
                        f"""\
                        import http.server
                        import json
                        import os
                        import signal
                        from pathlib import Path

                        signal.signal(signal.SIGTERM, signal.SIG_IGN)
                        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")

                        class Handler(http.server.BaseHTTPRequestHandler):
                            def do_GET(self):
                                payload = json.dumps({{"object": "list", "data": []}}).encode()
                                self.send_response(200)
                                self.send_header("Content-Type", "application/json")
                                self.send_header("Content-Length", str(len(payload)))
                                self.end_headers()
                                self.wfile.write(payload)
                            def log_message(self, fmt, *args):
                                pass

                        srv = http.server.HTTPServer(("127.0.0.1", {port}), Handler)
                        Path({str(ready_flag)!r}).write_text("ready", encoding="utf-8")
                        srv.serve_forever()
                        """
                    ),
                    encoding="utf-8",
                )
            else:
                stubborn_py.write_text(
                    textwrap.dedent(
                        f"""\
                        import os
                        import signal
                        import time
                        from pathlib import Path

                        signal.signal(signal.SIGTERM, signal.SIG_IGN)
                        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
                        Path({str(ready_flag)!r}).write_text("ready", encoding="utf-8")
                        while True:
                            time.sleep(0.1)
                        """
                    ),
                    encoding="utf-8",
                )

            commit_calls: List[int] = []
            res = execute_endpoint_eval_lifecycle(
                {"engine": "flare", "env": {}, "command": [sys.executable, str(stubborn_py)]},
                [sys.executable, "-c", "print('ok')"],
                profile_name="stubborn_prof",
                results_root=results_root,
                host="127.0.0.1",
                port=port,
                startup_timeout_s=10.0,
                initial_poll_interval_s=0.05,
                max_poll_interval_s=0.1,
                shutdown_grace_s=0.25,
                volume_commit_fn=lambda: commit_calls.append(1),
                health_check_fn=None if loopback_ok else (lambda _u, _t: ready_flag.exists()),
            )
            self.assertTrue(res["passed"])
            self.assertEqual(res["server_teardown"]["signal_used"], "SIGKILL")
            self.assertEqual(len(commit_calls), 1)
            srv_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(srv_pid, 0)


class TestWave3PrecomputeAndDistillHelpers(unittest.TestCase):
    def test_layer_chunks_cover_l0_to_l20_contiguously(self) -> None:
        chunks = compute_layer_chunks(0, 20, 4)
        self.assertEqual(chunks, [(0, 3), (4, 7), (8, 11), (12, 15), (16, 19), (20, 20)])
        covered = [layer for lo, hi in chunks for layer in range(lo, hi + 1)]
        self.assertEqual(covered, list(range(21)))

    def test_build_replay_prompts_supports_jsonl_and_fallback(self) -> None:
        schedule = build_mixed_replay_schedule(12, seed=42)
        fallback = build_replay_prompts(schedule)
        self.assertEqual(len(fallback), 12)
        self.assertTrue(all("prompt" in r and len(r["prompt"]) > 10 for r in fallback))

        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "prompts.jsonl"
            pfile.write_text(
                json.dumps({"domain": "coding", "prompt": "Custom coding prompt."}) + "\n",
                encoding="utf-8",
            )
            custom = build_replay_prompts(schedule, prompts_path=pfile)
            coding_prompts = [r["prompt"] for r in custom if r["domain"] == "coding"]
            self.assertTrue(all("Custom coding prompt." in p for p in coding_prompts))

    def test_cosine_lr_schedule_warmup_and_decay(self) -> None:
        base_lr = 3e-4
        lr0 = cosine_lr_schedule(0, 1000, base_lr, warmup_steps=50, min_lr_ratio=0.1)
        lr_peak = cosine_lr_schedule(49, 1000, base_lr, warmup_steps=50, min_lr_ratio=0.1)
        lr_mid = cosine_lr_schedule(525, 1000, base_lr, warmup_steps=50, min_lr_ratio=0.1)
        lr_end = cosine_lr_schedule(1000, 1000, base_lr, warmup_steps=50, min_lr_ratio=0.1)

        self.assertAlmostEqual(lr0, base_lr / 50.0, places=9)
        self.assertAlmostEqual(lr_peak, base_lr, places=9)
        self.assertLess(lr_mid, lr_peak)
        self.assertGreater(lr_mid, lr_end)
        self.assertAlmostEqual(lr_end, base_lr * 0.1, places=9)

    def test_mtp_paths_and_teacher_shard_plan(self) -> None:
        paths = resolve_mtp_paths("R5-A@300")
        self.assertEqual(str(paths["teacher_dir"]), "/vol/l20-cache/mtp_teacher/R5-A@300")
        self.assertEqual(str(paths["distilled_weights_dir"]), "/vol/weights/distilled_mtp/R5-A@300")

        plan = build_teacher_shard_plan(
            ["l20_shard_00001.safetensors", "l20_shard_00000.safetensors"],
            adapter_variant="R5-A@300",
            loop_depth=2,
            top_k_logits=128,
        )
        self.assertEqual(plan["num_shards"], 2)
        self.assertEqual(plan["shards"][0]["l20_shard"], "l20_shard_00000.safetensors")
        self.assertEqual(plan["shards"][0]["teacher_shard"], "teacher_shard_00000.safetensors")


class TestModal170HydrationAndInspectSchema(unittest.TestCase):
    def test_collect_eval_results_summary_matches_inspect_suite_schema(self) -> None:
        """Verify collect_eval_results_summary parses real eval/suites/inspect_suite.py JSON schema."""
        with tempfile.TemporaryDirectory() as tmp:
            profile_dir = Path(tmp) / "stock_t1"
            (profile_dir / "inspect").mkdir(parents=True, exist_ok=True)
            real_schema_payload = {
                "metadata": {"profile_name": "stock_t1", "model": "DeepSeek-V4.1-Flash", "loop_depth": 1},
                "suites": {
                    "standard": {
                        "suite": "standard",
                        "log_dir": str(profile_dir / "inspect"),
                        "summary": {
                            "tasks_completed": 5,
                            "mean_accuracy": 0.784,
                            "mean_reasoning_tokens": 2450.5,
                            "mean_seconds_per_solved": 11.75,
                        },
                        "tasks": {
                            "gpqa_diamond": {
                                "accuracy": 0.76,
                                "samples": 198,
                                "mean_reasoning_tokens": 3200.0,
                                "seconds_per_solved": 15.4,
                            },
                            "aime2025": {
                                "accuracy": 0.80,
                                "samples": 30,
                                "mean_reasoning_tokens": 5100.0,
                                "seconds_per_solved": 24.0,
                            },
                            "ifeval": {
                                "accuracy": 0.85,
                                "samples": 541,
                                "mean_reasoning_tokens": 350.0,
                                "seconds_per_solved": 1.8,
                            },
                        },
                    }
                },
            }
            (profile_dir / "stock_t1_eval.json").write_text(
                json.dumps(real_schema_payload, indent=2), encoding="utf-8"
            )
            (profile_dir / "inspect" / "gpqa_diamond.eval").write_bytes(b"PK\x03\x04test")

            collected = collect_eval_results_summary(profile_dir, "stock_t1")
            self.assertTrue(collected["summary_json_found"])
            ie = collected["metrics"]["inspect_evals"]
            self.assertAlmostEqual(ie["overall_accuracy"], 0.784)
            self.assertAlmostEqual(ie["mean_reasoning_tokens"], 2450.5)
            self.assertAlmostEqual(ie["mean_seconds_per_solved"], 11.75)
            self.assertAlmostEqual(ie["tasks"]["gpqa_diamond"]["accuracy"], 0.76)
            self.assertAlmostEqual(ie["tasks"]["aime2025"]["accuracy"], 0.80)
            self.assertIn("inspect/gpqa_diamond.eval", collected["download_results"]["inspect_eval_archives"])

    def test_ds41_modal_mounted_in_all_tier1_images_and_local_entrypoints_registered(self) -> None:
        for name, img in (
            ("staging_image", staging_image),
            ("precompute_image", precompute_image),
            ("distill_image", distill_image),
            ("eval_vllm_image", eval_vllm_image),
            ("eval_flare_image", eval_flare_image),
        ):
            steps_joined = " ".join(getattr(img, "steps", []))
            self.assertIn("->/app/ds41_modal", steps_joined, f"{name} missing /app/ds41_modal mount: {steps_joined}")
            self.assertIn("PYTHONPATH", steps_joined, f"{name} missing PYTHONPATH env: {steps_joined}")

        for name, modal_app in (
            ("volume_stage", volume_stage_app),
            ("precompute_l20", precompute_app),
            ("distill_mtp", distill_app),
            ("eval_runner", eval_app),
        ):
            # StubApp records local_entrypoints; real Modal App stores them internally
            if isinstance(modal_app, _StubApp):
                self.assertIn("modal_entrypoint", modal_app.local_entrypoints, f"{name} missing @app.local_entrypoint")
                with modal_app.run() as active:
                    self.assertIs(active, modal_app)

    def test_tier1_apps_use_app_run_hydration_context(self) -> None:
        for rel in (
            "modal/volume_stage.py",
            "modal/precompute_l20.py",
            "modal/distill_mtp.py",
            "modal/eval_runner.py",
        ):
            src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("app.run()", src, f"{rel} must hydrate via app.run()")
            self.assertIn("@app.local_entrypoint()", src, f"{rel} missing @app.local_entrypoint()")

    def test_sdk_preserves_local_modal_config_when_local_modal_loaded(self) -> None:
        import modal.config as local_cfg

        self.assertEqual(local_cfg.ADAPTER_REPO, "sliderforthewin/Looped-DeepSeek-V4.1-Flash")
        self.assertEqual(local_cfg.RESULTS_VOLUME_NAME, "dsv41-eval-results")


class TestCloudPreflightCompatibility(unittest.TestCase):
    def test_volume_stage_has_no_removed_hf_1_0_args_and_uses_hf_xet(self) -> None:
        src = (_REPO_ROOT / "modal/volume_stage.py").read_text(encoding="utf-8")
        self.assertNotIn("resume_download", src.replace("removed resume_download", ""))
        self.assertNotIn("hf_transfer", src)
        self.assertNotIn("HF_HUB_ENABLE_HF_TRANSFER", src)

        steps_joined = " ".join(getattr(staging_image, "steps", []))
        self.assertIn("huggingface_hub[hf_xet]>=1.0.0", steps_joined)
        self.assertIn("HF_XET_HIGH_PERFORMANCE", steps_joined)

    def test_volume_stage_adapter_patterns_and_nested_checkpoint_promotion(self) -> None:
        specs_300 = {s.key: s for s in build_stage_specs(adapter_variant="R5-A@300")}
        self.assertIn("loop.json", specs_300["loop_adapter"].allow_patterns)
        self.assertIn("entry.safetensors", specs_300["loop_adapter"].allow_patterns)
        self.assertIn("core/**", specs_300["loop_adapter"].allow_patterns)
        self.assertIn("coda/**", specs_300["loop_adapter"].allow_patterns)

        specs_250 = {s.key: s for s in build_stage_specs(adapter_variant="R5-A@250")}
        self.assertIn("checkpoints/r5a-000250/**", specs_250["loop_adapter"].allow_patterns)
        self.assertNotIn("loop.json", specs_250["loop_adapter"].allow_patterns)

        specs_skip = {s.key: s for s in build_stage_specs(skip_adapter=True)}
        self.assertIn("base_model", specs_skip)
        self.assertNotIn("loop_adapter", specs_skip)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "R5-A@250"
            nested = target / "checkpoints" / "r5a-000250"
            (nested / "core").mkdir(parents=True)
            (nested / "coda").mkdir(parents=True)
            (nested / "loop.json").write_text('{"core_layers": [24, 35]}', encoding="utf-8")
            (nested / "entry.safetensors").write_bytes(b"entry")
            (nested / "core" / "lora.safetensors").write_bytes(b"core")
            (nested / "coda" / "lora.safetensors").write_bytes(b"coda")

            _promote_nested_adapter_dir(target, "R5-A@250")
            ok, missing = verify_adapter_layout(target)
            self.assertTrue(ok, missing)
            self.assertFalse((target / "checkpoints").exists())

    def test_volume_stage_fast_manifest_skips_large_sha256_and_ignores_hf_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "base" / "rev1"
            art.mkdir(parents=True)
            (art / "config.json").write_text('{"hidden_size": 5120}', encoding="utf-8")
            (art / "shard-00001.safetensors").write_bytes(b"X" * 128)
            hf_internal = art / ".cache" / "huggingface" / "download"
            hf_internal.mkdir(parents=True)
            (hf_internal / "meta.lock").write_text("lock", encoding="utf-8")

            records = build_directory_checksums(
                art,
                verify_sha256=False,
                small_file_sha256_max_bytes=32,
            )
            by_rel = {r.relpath: r for r in records}
            self.assertNotIn(".cache/huggingface/download/meta.lock", by_rel)
            self.assertEqual(by_rel["config.json"].verification_mode, "sha256")
            self.assertTrue(len(by_rel["config.json"].sha256) == 64)
            self.assertEqual(by_rel["shard-00001.safetensors"].verification_mode, "hf_size_mtime")
            self.assertEqual(by_rel["shard-00001.safetensors"].sha256, "")
            self.assertGreater(by_rel["shard-00001.safetensors"].mtime_ns, 0)

            manifest_path = root / "staging_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "volume_name": "dsv41-weights",
                        "artifacts": {
                            "base_model": {
                                "target_subdir": "base/rev1",
                                "files": [
                                    {
                                        "relpath": r.relpath,
                                        "size_bytes": r.size_bytes,
                                        "sha256": r.sha256,
                                        "mtime_ns": r.mtime_ns,
                                        "verification_mode": r.verification_mode,
                                    }
                                    for r in records
                                ],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ok, errs = validate_manifest(root, manifest_path, verify_sha256=False)
            self.assertTrue(ok, errs)

            # Truncating a large shard must still be caught in fast mode
            (art / "shard-00001.safetensors").write_bytes(b"X" * 64)
            ok_bad, errs_bad = validate_manifest(root, manifest_path, verify_sha256=False)
            self.assertFalse(ok_bad)
            self.assertTrue(any("size mismatch" in e for e in errs_bad))

    def test_eval_vllm_image_and_profiles_match_verified_upstream_contract(self) -> None:
        self.assertIn("stock_vllm", VALID_PROFILES)
        vllm_steps = " ".join(getattr(eval_vllm_image, "steps", []))
        self.assertIn("vllm>=0.34.0", vllm_steps)
        self.assertIn("huggingface_hub[hf_xet]>=1.0.0", vllm_steps)
        self.assertIn("entrypoint:[]", vllm_steps)
        self.assertIn("apt:git", vllm_steps)
        self.assertIn("run:1cmds", vllm_steps)
        self.assertIn("cuda:12.9.0", getattr(eval_vllm_image, "base", ""))

        flare_steps = " ".join(getattr(eval_flare_image, "steps", []))
        self.assertIn("entrypoint:[]", flare_steps)

        # Pure Stock vLLM T=1 on B200
        stock_cfg = EvalRunnerConfig(profile="stock_vllm", loop_depth=1, gpu_type="B200")
        stock_spec = build_server_launch_spec(stock_cfg)
        self.assertEqual(stock_spec["engine"], "vllm")
        self.assertEqual(stock_spec["env"]["VLLM_PLUGINS"], "")
        self.assertNotIn("DSV41_LOOP_DIR", stock_spec["env"])
        self.assertIn("--tokenizer-mode", stock_spec["command"])
        self.assertIn("deepseek_v41", stock_spec["command"])
        self.assertIn("--engram-config", stock_spec["command"])
        self.assertIn("--attention-config", stock_spec["command"])
        for invalid_flag in ("--loop", "--loop-depth", "--loopcd-omega"):
            self.assertNotIn(invalid_flag, stock_spec["command"])
        fn_name, _, img = select_remote_eval_entrypoint(stock_spec)
        self.assertEqual(fn_name, "run_vllm_eval_endpoint_remote")
        self.assertIs(img, eval_vllm_image)

        # Pure Stock vLLM on H200 omits B200-specific mxfp4 attention-config
        stock_h200_spec = build_server_launch_spec(
            EvalRunnerConfig(profile="stock_vllm", loop_depth=1, gpu_type="H200")
        )
        self.assertNotIn("--attention-config", stock_h200_spec["command"])

        # stock_vllm rejects loop_depth > 1 and --adapter-path
        with self.assertRaises(ValueError):
            EvalRunnerConfig(profile="stock_vllm", loop_depth=2).validate()
        with self.assertRaises(ValueError):
            EvalRunnerConfig(
                profile="stock_vllm", loop_depth=1, adapter_path="/vol/checkpoints/custom"
            ).validate()

    def test_vllm_loop_uses_env_plugin_contract_and_custom_adapter_path(self) -> None:
        cfg = EvalRunnerConfig(
            profile="vllm_loop",
            loop_depth=2,
            loopcd_omega=0.0,
            adapter_path="/vol/checkpoints/sft_tier2/step_3500",
            gpu_type="B200",
        )
        self.assertEqual(cfg.resolved_profile_name(), "vllm_loop_step_3500_t2")
        spec = build_server_launch_spec(cfg)
        self.assertEqual(spec["engine"], "vllm_loop")
        self.assertEqual(spec["env"]["VLLM_PLUGINS"], "dsv41_loop")
        self.assertEqual(spec["env"]["DSV41_LOOP_DIR"], "/vol/checkpoints/sft_tier2/step_3500")
        self.assertEqual(spec["env"]["DSV41_LOOP_DEPTH"], "2")
        self.assertEqual(spec["env"]["DSV41_LOOP_CD_OMEGA"], "0.0")
        self.assertIn("--enforce-eager", spec["command"])
        self.assertIn("--no-swa-bounded-replay", spec["command"])
        # vllm serve must NEVER receive sushi's --loop / --loop-depth / --loopcd-omega CLI flags
        for invalid_flag in ("--loop", "--loop-depth", "--loopcd-omega"):
            self.assertNotIn(invalid_flag, spec["command"])

        # Dry-run CLI with --adapter-path and --gpu B200
        proc = _run_cli(
            "modal/eval_runner.py",
            [
                "--profile",
                "vllm_loop",
                "--loop-depth",
                "2",
                "--adapter-path",
                "/vol/checkpoints/sft_tier2/step_3500",
                "--gpu",
                "B200",
                "--dry-run",
                "--json",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["gpu_spec"], "B200:4")
        self.assertEqual(data["profile_name"], "vllm_loop_step_3500_t2")
        self.assertEqual(
            data["server_spec"]["env"]["DSV41_LOOP_DIR"],
            "/vol/checkpoints/sft_tier2/step_3500",
        )

    def test_vllm_loop_lifecycle_fails_fast_when_adapter_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp) / "results"
            missing_dir = Path(tmp) / "does_not_exist"
            commit_calls: List[int] = []
            spec = {
                "engine": "vllm_loop",
                "env": {"DSV41_LOOP_DIR": str(missing_dir)},
                "command": [sys.executable, "-c", "print('should never launch')"],
            }
            with self.assertRaises(ServerStartupError) as ctx:
                execute_endpoint_eval_lifecycle(
                    spec,
                    [sys.executable, "-c", "print('eval')"],
                    profile_name="missing_adapter_prof",
                    results_root=results_root,
                    volume_commit_fn=lambda: commit_calls.append(1),
                )
            self.assertIn("missing required file(s)", str(ctx.exception))
            self.assertEqual(len(commit_calls), 1)

    def test_flare_profiles_include_sm120_compatibility_warning(self) -> None:
        for prof, depth in (("stock", 1), ("flare_loop", 2)):
            spec = build_server_launch_spec(EvalRunnerConfig(profile=prof, loop_depth=depth))
            self.assertIn("SM120", spec["notes"])
            self.assertIn("stock_vllm", spec["notes"])


if __name__ == "__main__":
    unittest.main()
