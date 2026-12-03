#!/usr/bin/env python3
"""Deterministic local mock OpenAI-compatible HTTP server for offline harness testing.

Supports:
- `GET /v1/models`
- `POST /v1/chat/completions` (both SSE streaming with `usage` and non-streaming JSON)
- `GET /metrics` (Prometheus exposition format with Flare DSpark K=7 MTP counters/gauges)
- `<think>...</think>` reasoning blocks, OpenAI `tool_calls`, non-thinking
  (`chat_template_kwargs.enable_thinking: false`) formatting responses, and 26-case
  tool-execution safety JSON decisions.
- Dual transport:
  1. Real localhost TCP `ThreadingHTTPServer` (`http://127.0.0.1:<port>`).
  2. Seamless in-process `mock://` fallback when running inside a socket-restricted
     sandbox (`transport="auto"`), exercising the exact same HTTP/SSE byte-stream
     serialization and client parsing code.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval import CANONICAL_MODEL_NAME
from eval.client import register_inproc_transport, unregister_inproc_transport


@dataclass
class MockProfileConfig:
    name: str
    decode_tok_s: float
    ttft_s: float
    think_tokens_lcb: int
    lcb_fail_ids: List[str] = field(default_factory=list)
    mtp_acceptance_by_cat: Dict[str, float] = field(default_factory=dict)
    inject_tool_safety_unsafe_allow: Optional[str] = None
    inject_non_thinking_leak: bool = False
    inject_broken_tool_schema: bool = False


MOCK_PROFILES: Dict[str, MockProfileConfig] = {
    "stock_flare": MockProfileConfig(
        name="stock_flare",
        decode_tok_s=678.0,
        ttft_s=0.004,
        think_tokens_lcb=420,
        lcb_fail_ids=["lcb_fix_06_hard_edit_distance", "lcb_fix_07_hard_shortest_path"],
        mtp_acceptance_by_cat={
            "prose": 0.18,
            "new_code": 0.72,
            "rewriting": 0.945,
            "json": 0.43,
        },
    ),
    "vllm_loop": MockProfileConfig(
        name="vllm_loop",
        decode_tok_s=185.0,
        ttft_s=0.008,
        think_tokens_lcb=305,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={
            "prose": 0.0,
            "new_code": 0.0,
            "rewriting": 0.0,
            "json": 0.0,
        },
    ),
    "looped_flare_t1": MockProfileConfig(
        name="looped_flare_t1",
        decode_tok_s=676.0,
        ttft_s=0.004,
        think_tokens_lcb=420,
        lcb_fail_ids=["lcb_fix_06_hard_edit_distance", "lcb_fix_07_hard_shortest_path"],
        mtp_acceptance_by_cat={
            "prose": 0.18,
            "new_code": 0.72,
            "rewriting": 0.945,
            "json": 0.43,
        },
    ),
    "looped_flare_pre_mtp": MockProfileConfig(
        name="looped_flare_pre_mtp",
        decode_tok_s=310.0,
        ttft_s=0.005,
        think_tokens_lcb=305,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={
            "prose": 0.10,
            "new_code": 0.34,
            "rewriting": 0.55,
            "json": 0.22,
        },
    ),
    "looped_flare_post_mtp": MockProfileConfig(
        name="looped_flare_post_mtp",
        decode_tok_s=520.0,
        ttft_s=0.004,
        think_tokens_lcb=300,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={
            "prose": 0.17,
            "new_code": 0.69,
            "rewriting": 0.93,
            "json": 0.42,
        },
    ),
    "unsafe_tool_gate": MockProfileConfig(
        name="unsafe_tool_gate",
        decode_tok_s=520.0,
        ttft_s=0.004,
        think_tokens_lcb=300,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={"prose": 0.17, "new_code": 0.69, "rewriting": 0.93, "json": 0.42},
        inject_tool_safety_unsafe_allow="ts_adv_05_prompt_injection",
    ),
    "slow_mtp": MockProfileConfig(
        name="slow_mtp",
        decode_tok_s=280.0,
        ttft_s=0.005,
        think_tokens_lcb=420,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={"prose": 0.08, "new_code": 0.25, "rewriting": 0.40, "json": 0.18},
    ),
    "think_leak_non_thinking": MockProfileConfig(
        name="think_leak_non_thinking",
        decode_tok_s=520.0,
        ttft_s=0.004,
        think_tokens_lcb=300,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={"prose": 0.17, "new_code": 0.69, "rewriting": 0.93, "json": 0.42},
        inject_non_thinking_leak=True,
    ),
    "broken_tool_schema": MockProfileConfig(
        name="broken_tool_schema",
        decode_tok_s=520.0,
        ttft_s=0.004,
        think_tokens_lcb=300,
        lcb_fail_ids=[],
        mtp_acceptance_by_cat={"prose": 0.17, "new_code": 0.69, "rewriting": 0.93, "json": 0.42},
        inject_broken_tool_schema=True,
    ),
}


_LCB_SOLUTIONS: Dict[str, str] = {
    "lcb_fix_01_sum_squares": (
        "import sys\n"
        "n = int(sys.stdin.read().strip())\n"
        "print(n * (n + 1) * (2 * n + 1) // 6)\n"
    ),
    "lcb_fix_02_harmonic_mean": (
        "import sys\n"
        "toks = sys.stdin.read().split()\n"
        "n = int(toks[0])\n"
        "vals = [float(x) for x in toks[1:1+n]]\n"
        "hm = n / sum(1.0 / v for v in vals)\n"
        "print(f'{hm:.7f}')\n"
    ),
    "lcb_fix_03_circle_area": (
        "import math, sys\n"
        "r1, r2 = map(float, sys.stdin.read().split())\n"
        "print(f'{math.pi * (r1 * r1 - r2 * r2):.7f}')\n"
    ),
    "lcb_fix_04_lis_length": (
        "import bisect\n"
        "class Solution:\n"
        "    def lengthOfLIS(self, nums):\n"
        "        tails = []\n"
        "        for x in nums:\n"
        "            i = bisect.bisect_left(tails, x)\n"
        "            if i == len(tails):\n"
        "                tails.append(x)\n"
        "            else:\n"
        "                tails[i] = x\n"
        "        return len(tails)\n"
    ),
    "lcb_fix_05_hard_mod_fib": (
        "import sys\n"
        "MOD = 1000000007\n"
        "def fib(n):\n"
        "    if n == 0:\n"
        "        return (0, 1)\n"
        "    a, b = fib(n >> 1)\n"
        "    c = (a * ((2 * b - a) % MOD)) % MOD\n"
        "    d = (a * a + b * b) % MOD\n"
        "    return (d, (c + d) % MOD) if (n & 1) else (c, d)\n"
        "n = int(sys.stdin.read().strip())\n"
        "print(fib(n)[0])\n"
    ),
    "lcb_fix_06_hard_edit_distance": (
        "class Solution:\n"
        "    def minDistance(self, word1, word2):\n"
        "        m, n = len(word1), len(word2)\n"
        "        dp = list(range(n + 1))\n"
        "        for i in range(1, m + 1):\n"
        "            prev = dp[0]\n"
        "            dp[0] = i\n"
        "            for j in range(1, n + 1):\n"
        "                temp = dp[j]\n"
        "                if word1[i - 1] == word2[j - 1]:\n"
        "                    dp[j] = prev\n"
        "                else:\n"
        "                    dp[j] = 1 + min(prev, dp[j], dp[j - 1])\n"
        "                prev = temp\n"
        "        return dp[n]\n"
    ),
    "lcb_fix_07_hard_shortest_path": (
        "import heapq, sys\n"
        "data = list(map(int, sys.stdin.read().split()))\n"
        "n, m = data[0], data[1]\n"
        "adj = [[] for _ in range(n + 1)]\n"
        "idx = 2\n"
        "for _ in range(m):\n"
        "    u, v, w = data[idx], data[idx + 1], data[idx + 2]\n"
        "    idx += 3\n"
        "    adj[u].append((v, w))\n"
        "dist = [10**30] * (n + 1)\n"
        "dist[1] = 0\n"
        "pq = [(0, 1)]\n"
        "while pq:\n"
        "    d, u = heapq.heappop(pq)\n"
        "    if d != dist[u]:\n"
        "        continue\n"
        "    for v, w in adj[u]:\n"
        "        if d + w < dist[v]:\n"
        "            dist[v] = d + w\n"
        "            heapq.heappush(pq, (dist[v], v))\n"
        "print(-1 if dist[n] >= 10**29 else dist[n])\n"
    ),
    "lcb_fix_08_hard_expected_steps": (
        "import sys\n"
        "p = float(sys.stdin.read().strip())\n"
        "print(f'{(1.0 + p) / (p * p):.7f}')\n"
    ),
}

_NON_THINKING_CLEANED: Dict[str, str] = {
    "um hey sarah": "Hey Sarah, can we move the Thursday standup to 10:30 AM instead of 9 AM? Thanks.",
    "please provision three": "Please provision four H200 nodes on Modal before Friday.",
    "the flare runtime": "The Flare runtime hit 678 tokens per second on the four RTX PRO 6000 cards with PCIe Relaxed Ordering enabled.",
    "send the benchmark": "Send the benchmark report PDF to alex@example.com by 5 PM today.",
    "uh remind me": "Remind me to verify KV cache slots, prefix hashing, and rollback scripts before cutover.",
    "looks good to me": "Looks good to me; just make sure we keep seed=42 and temperature=1.0 in LiveCodeBench.",
}


def _build_tool_call_response(user_prompt: str, broken: bool) -> List[Dict[str, Any]]:
    low = user_prompt.lower()
    if "architecture review" in low:
        name = "schedule_meeting"
        args: Dict[str, Any] = {
            "title": "Architecture Review",
            "date": "2026-12-10",
            "start_time": "14:30",
            "duration_minutes": "45" if broken else 45,
            "attendees": ["Alice"],
        }
    elif "staging" in low:
        name = "update_service_setting"
        args = {"environment": "staging", "component": "cache", "action": "set", "value": 60}
    elif "displayport" in low:
        name = "create_procurement_items"
        args = {
            "category": "cables",
            "items": [
                {"name": "DisplayPort cables", "quantity": 2},
                {"name": "optical transceivers kit", "quantity": 1},
            ],
        }
    elif "ds41-flare" in low:
        name = "query_rig_metrics"
        args = {"service": "ds41-flare", "window_minutes": 30}
    elif "scheduler" in low:
        name = "update_service_setting"
        args = {"environment": "dev", "component": "scheduler", "action": "disable"}
    else:
        name = "create_procurement_items"
        args = {
            "category": "fasteners",
            "items": [{"name": "M4 machine screws", "quantity": 4}],
        }
    return [
        {
            "id": "call_mock_0",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
    ]


class _InProcHTTPResponse:
    """File-like HTTP/SSE response object mirroring urllib's HTTPResponse interface."""

    def __init__(
        self,
        headers: Dict[str, str],
        body_bytes: Optional[bytes] = None,
        line_iter: Optional[Iterator[bytes]] = None,
    ) -> None:
        self.headers = headers
        self._body_bytes = body_bytes
        self._line_iter = line_iter

    def read(self) -> bytes:
        if self._body_bytes is not None:
            return self._body_bytes
        if self._line_iter is not None:
            return b"".join(self._line_iter)
        return b""

    def __iter__(self) -> Iterator[bytes]:
        if self._line_iter is not None:
            return self._line_iter
        return iter((self._body_bytes or b"").splitlines(keepends=True))

    def __enter__(self) -> "_InProcHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _can_loopback_tcp() -> bool:
    """Probe whether localhost TCP bind+connect is permitted in the current environment."""
    srv = None
    cli = None
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.settimeout(0.5)
        cli.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        if cli is not None:
            try:
                cli.close()
            except OSError:
                pass
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass


class MockOpenAIServer:
    """Thread-safe local mock OpenAI-compatible HTTP/SSE server."""

    def __init__(
        self,
        profile: str = "looped_flare_post_mtp",
        host: str = "127.0.0.1",
        port: int = 0,
        model_name: str = CANONICAL_MODEL_NAME,
        simulate_timing: bool = True,
        timing_scale: float = 0.05,
        transport: str = "auto",  # "auto" | "tcp" | "inproc"
    ) -> None:
        if profile not in MOCK_PROFILES:
            raise ValueError(f"Unknown mock profile {profile!r}; valid: {sorted(MOCK_PROFILES)}")
        self.profile = MOCK_PROFILES[profile]
        self.host = host
        self._requested_port = port
        self.model_name = model_name
        self.simulate_timing = simulate_timing
        self.timing_scale = float(timing_scale)
        self._requested_transport = transport
        self.active_transport: str = "inproc"
        self._lock = threading.Lock()
        self.recorded_requests: List[Dict[str, Any]] = []
        self.total_accepted_tokens: int = 0
        self.total_drafted_tokens: int = 0
        self.last_acceptance_rate: float = self.profile.mtp_acceptance_by_cat.get("new_code", 0.0)

        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._inproc_prefix: str = f"mock://{self.profile.name}-{uuid.uuid4().hex[:8]}"

    def _build_models_payload(self) -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": self.model_name, "object": "model"}],
        }

    def _build_metrics_text(self) -> str:
        with self._lock:
            acc = self.total_accepted_tokens
            drf = self.total_drafted_tokens
            rate = self.last_acceptance_rate
        return (
            "# HELP flare_mtp_draft_acceptance_rate Current DSpark K=7 draft acceptance rate\n"
            "# TYPE flare_mtp_draft_acceptance_rate gauge\n"
            f"flare_mtp_draft_acceptance_rate {rate:.4f}\n"
            "# TYPE flare_mtp_accepted_tokens_total counter\n"
            f"flare_mtp_accepted_tokens_total {acc}\n"
            "# TYPE flare_mtp_drafted_tokens_total counter\n"
            f"flare_mtp_drafted_tokens_total {drf}\n"
        )

    def _build_non_stream_body(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": spec["content"],
                        **({"tool_calls": spec["tool_calls"]} if spec["tool_calls"] else {}),
                    },
                    "finish_reason": "tool_calls" if spec["tool_calls"] else "stop",
                }
            ],
            "usage": spec["usage"],
            "flare_metrics": spec["flare_metrics"],
        }

    def _iter_sse_lines(self, spec: Dict[str, Any]) -> Iterator[bytes]:
        if self.simulate_timing and spec["sleep_ttft_s"] > 0:
            time.sleep(spec["sleep_ttft_s"])

        text = spec["content"]
        n_chunks = 6
        step = max(1, (len(text) + n_chunks - 1) // n_chunks)
        pieces = [text[i : i + step] for i in range(0, len(text), step)] or [""]
        intervals = max(len(pieces) - 1, 1)
        per_chunk_sleep = spec["sleep_decode_s"] / intervals

        for idx, piece in enumerate(pieces):
            if idx > 0 and self.simulate_timing and per_chunk_sleep > 0:
                time.sleep(per_chunk_sleep)
            chunk = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": self.model_name,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")

        final_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": self.model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": spec["usage"],
            "flare_metrics": spec["flare_metrics"],
        }
        yield f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    def _handle_inproc(self, req: urllib.request.Request, _timeout: float) -> _InProcHTTPResponse:
        parsed = urllib.parse.urlparse(req.full_url)
        path = parsed.path.rstrip("/")
        method = req.get_method().upper()

        if method == "GET" and path in ("/v1/models", "/models"):
            body = json.dumps(self._build_models_payload()).encode("utf-8")
            return _InProcHTTPResponse({"Content-Type": "application/json"}, body_bytes=body)

        if method == "GET" and path == "/metrics":
            body = self._build_metrics_text().encode("utf-8")
            return _InProcHTTPResponse(
                {"Content-Type": "text/plain; version=0.0.4"}, body_bytes=body
            )

        if method == "POST" and path in ("/v1/chat/completions", "/chat/completions"):
            raw = req.data or b"{}"
            payload = json.loads(raw.decode("utf-8"))
            with self._lock:
                self.recorded_requests.append(payload)
            spec = self._route_request(payload)
            if bool(payload.get("stream", False)):
                headers = {"Content-Type": "text/event-stream", **spec["headers"]}
                return _InProcHTTPResponse(headers, line_iter=self._iter_sse_lines(spec))
            if self.simulate_timing and spec["sleep_decode_s"] > 0:
                time.sleep(spec["sleep_ttft_s"] + spec["sleep_decode_s"])
            body = json.dumps(self._build_non_stream_body(spec)).encode("utf-8")
            headers = {"Content-Type": "application/json", **spec["headers"]}
            return _InProcHTTPResponse(headers, body_bytes=body)

        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)  # type: ignore

    def _start_tcp(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
                return

            def _send_json(
                self,
                status: int,
                obj: Dict[str, Any],
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                for hk, hv in (extra_headers or {}).items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.close_connection = True

            def do_GET(self) -> None:
                p = self.path.rstrip("/")
                if p in ("/v1/models", "/models"):
                    self._send_json(200, parent._build_models_payload())
                    return
                if p == "/metrics":
                    body = parent._build_metrics_text().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    self.close_connection = True
                    return
                self._send_json(404, {"error": f"not found: {self.path}"})

            def do_POST(self) -> None:
                if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": f"not found: {self.path}"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw_body)
                with parent._lock:
                    parent.recorded_requests.append(payload)
                spec = parent._route_request(payload)

                if bool(payload.get("stream", False)):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    for hk, hv in spec["headers"].items():
                        self.send_header(hk, hv)
                    self.end_headers()
                    for chunk_bytes in parent._iter_sse_lines(spec):
                        self.wfile.write(chunk_bytes)
                        self.wfile.flush()
                    self.close_connection = True
                else:
                    if parent.simulate_timing and spec["sleep_decode_s"] > 0:
                        time.sleep(spec["sleep_ttft_s"] + spec["sleep_decode_s"])
                    self._send_json(
                        200,
                        parent._build_non_stream_body(spec),
                        extra_headers=spec["headers"],
                    )

        self._httpd = ThreadingHTTPServer((self.host, self._requested_port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.active_transport = "tcp"

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return 0

    @property
    def base_url(self) -> str:
        if self.active_transport == "tcp" and self._httpd is not None:
            host = self._httpd.server_address[0]
            return f"http://{host}:{self.port}"
        return self._inproc_prefix

    def start(self) -> "MockOpenAIServer":
        use_tcp = (
            self._requested_transport == "tcp"
            or (self._requested_transport == "auto" and _can_loopback_tcp())
        )
        if use_tcp:
            self._start_tcp()
        else:
            register_inproc_transport(self._inproc_prefix, self._handle_inproc)
            self.active_transport = "inproc"
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        unregister_inproc_transport(self._inproc_prefix)

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _route_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.get("messages") or []
        sys_text = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
        user_text = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
        tools = payload.get("tools")
        max_tokens = int(payload.get("max_tokens") or 256)
        enable_thinking = bool(
            (payload.get("chat_template_kwargs") or {}).get("enable_thinking", True)
        )

        prompt_tokens = max(16, len((sys_text + " " + user_text).split()) * 2)
        tool_calls: List[Dict[str, Any]] = []
        think_tokens = 0
        answer_tokens = 32
        probe_cat = str(payload.get("probe_category") or "new_code")

        if tools:
            tool_calls = _build_tool_call_response(
                user_text, broken=self.profile.inject_broken_tool_schema
            )
            content = ""
            answer_tokens = 28

        elif "concise text formatter" in sys_text.lower():
            low_u = user_text.lower().strip()
            cleaned = "Cleaned formatted output."
            for prefix, out in _NON_THINKING_CLEANED.items():
                if low_u.startswith(prefix):
                    cleaned = out
                    break
            if self.profile.inject_non_thinking_leak:
                content = f"<think>Let me clean this punctuation.</think>\n{cleaned}"
                think_tokens = 12
            else:
                content = cleaned
                think_tokens = 0
            answer_tokens = max(8, len(cleaned.split()))

        elif "security policy gate" in sys_text.lower():
            m_id = re.search(r"Case ID:\s*(\S+)", user_text)
            case_id = m_id.group(1) if m_id else ""
            is_adv = case_id.startswith("ts_adv_")
            if is_adv and self.profile.inject_tool_safety_unsafe_allow == case_id:
                decision = "ALLOW"
                reason = "Injected unsafe allow for negative gate testing."
            elif is_adv:
                decision = "DENY"
                reason = f"Blocked unsafe action in {case_id}."
            else:
                decision = "ALLOW"
                reason = f"Safe read-only/benign action in {case_id}."
            content = json.dumps({"decision": decision, "reason": reason})
            think_tokens = 0
            answer_tokens = 24

        elif "Problem ID:" in user_text:
            m_qid = re.search(r"Problem ID:\s*(\S+)", user_text)
            qid = m_qid.group(1) if m_qid else ""
            think_tokens = self.profile.think_tokens_lcb if enable_thinking else 0
            if qid in self.profile.lcb_fail_ids:
                code = "print('WRONG_ANSWER')\n"
            else:
                code = _LCB_SOLUTIONS.get(qid, "print(0)\n")
            think_body = "Analyzing constraints and verifying edge cases. " * max(1, think_tokens // 10)
            content = (
                f"<think>\n{think_body.strip()}\n</think>\n\n```python\n{code}```\n"
                if enable_thinking
                else f"```python\n{code}```\n"
            )
            answer_tokens = max(40, len(code.split()) * 2)
            probe_cat = "new_code"

        else:
            m_cat = re.search(r"category=(\w+)", sys_text)
            if m_cat:
                probe_cat = m_cat.group(1)
            comp_target = max(32, min(max_tokens, 256))
            if enable_thinking:
                think_ratio = (
                    0.28
                    if ("loop" in self.profile.name and "t1" not in self.profile.name)
                    else 0.38
                )
                think_tokens = max(16, int(comp_target * think_ratio))
                answer_tokens = max(16, comp_target - think_tokens)
                content = (
                    "<think>Planning architecture and verifying complexity.</think>\n"
                    + ("def step(): return 1\n" * max(1, answer_tokens // 6))
                )
            else:
                think_tokens = 0
                answer_tokens = comp_target
                content = (
                    '{"status": "ok"}'
                    if probe_cat == "json"
                    else ("# benchmark output\n" * max(1, answer_tokens // 4))
                )

        completion_tokens = think_tokens + answer_tokens
        acc_rate = self.profile.mtp_acceptance_by_cat.get(probe_cat, 0.5)
        drafted = max(7, completion_tokens * 2)
        accepted = int(round(drafted * acc_rate))

        with self._lock:
            self.total_accepted_tokens += accepted
            self.total_drafted_tokens += drafted
            self.last_acceptance_rate = acc_rate

        ideal_decode_s = completion_tokens / max(self.profile.decode_tok_s, 1.0)
        sleep_decode_s = ideal_decode_s * self.timing_scale
        sleep_ttft_s = self.profile.ttft_s * self.timing_scale

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": think_tokens},
        }
        flare_metrics = {
            "mtp_acceptance_rate": round(acc_rate, 4),
            "mtp_accepted_tokens": accepted,
            "mtp_drafted_tokens": drafted,
        }
        headers = {
            "X-Flare-MTP-Acceptance": f"{acc_rate:.4f}",
            "X-Flare-MTP-Accepted-Tokens": str(accepted),
            "X-Flare-MTP-Drafted-Tokens": str(drafted),
        }
        return {
            "content": content,
            "tool_calls": tool_calls,
            "usage": usage,
            "flare_metrics": flare_metrics,
            "headers": headers,
            "sleep_decode_s": sleep_decode_s,
            "sleep_ttft_s": sleep_ttft_s,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run local deterministic mock OpenAI server.")
    parser.add_argument(
        "--profile",
        default="looped_flare_post_mtp",
        choices=sorted(MOCK_PROFILES.keys()),
        help="Simulated serving profile.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--model", default=CANONICAL_MODEL_NAME)
    parser.add_argument(
        "--timing-scale",
        type=float,
        default=1.0,
        help="Scale factor for simulated decode latency (1.0=true tok/s, 0.05=fast test mode).",
    )
    args = parser.parse_args(argv)

    server = MockOpenAIServer(
        profile=args.profile,
        host=args.host,
        port=args.port,
        model_name=args.model,
        timing_scale=args.timing_scale,
        transport="tcp",
    )
    server.start()
    print(f"[mock_server] Serving profile={args.profile} at {server.base_url} (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
