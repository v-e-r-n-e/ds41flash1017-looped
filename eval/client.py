"""Stdlib-only OpenAI-compatible HTTP/SSE client with Flare telemetry support.

Preserves DeepSeek-V4.1-Flash API compatibility:
- Always uses `chat_template_kwargs.enable_thinking` (never `thinking`).
- Measures TTFT, decode duration, e2e wall-clock, `<think>` token accounting,
  tool calls, and optional Flare/vLLM DSpark K=7 MTP acceptance metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

# Optional registry for in-process mock:// transport (used in socket-restricted sandboxes)
_INPROC_TRANSPORTS: Dict[str, Callable[[urllib.request.Request, float], Any]] = {}


def register_inproc_transport(
    prefix: str, handler: Callable[[urllib.request.Request, float], Any]
) -> None:
    _INPROC_TRANSPORTS[prefix.rstrip("/")] = handler


def unregister_inproc_transport(prefix: str) -> None:
    _INPROC_TRANSPORTS.pop(prefix.rstrip("/"), None)


def _open_request(req: urllib.request.Request, timeout: float) -> Any:
    url = req.full_url
    if url.startswith("mock://"):
        for prefix, handler in list(_INPROC_TRANSPORTS.items()):
            if url == prefix or url.startswith(prefix + "/"):
                return handler(req, timeout)
        raise urllib.error.URLError(f"No in-process mock server registered for {url}")
    return urllib.request.urlopen(req, timeout=timeout)

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover - optional speedup when installed
    tiktoken = None  # type: ignore

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)


def estimate_token_count(text: str) -> int:
    """Deterministic token count fallback when server does not break down reasoning tokens."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text, disallowed_special=()))
        except Exception:
            pass
    # Deterministic regex-based BPE-like approximation (~4 chars / subword token)
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return max(1, len(pieces))


def split_think_and_answer(
    content: str,
    reasoning_content: str = "",
) -> Tuple[str, str, bool]:
    """Separate `<think>...</think>` reasoning from the visible answer.

    Returns:
        (think_text, answer_text, had_think_tags)
    """
    content = content or ""
    reasoning_content = reasoning_content or ""
    think_parts: List[str] = []
    if reasoning_content:
        think_parts.append(reasoning_content)

    had_tags = False
    matches = _THINK_BLOCK_RE.findall(content)
    if matches:
        had_tags = True
        think_parts.extend(matches)
        answer = _THINK_BLOCK_RE.sub("", content).strip()
    else:
        open_match = _OPEN_THINK_RE.search(content)
        if open_match:
            # Truncated inside <think> (e.g. hit 32,768 max_tokens cap)
            had_tags = True
            think_parts.append(open_match.group(1))
            answer = content[: open_match.start()].strip()
        else:
            answer = content.strip()

    think_text = "\n".join(p.strip() for p in think_parts if p and p.strip())
    return think_text, answer, had_tags or bool(reasoning_content)


def compute_think_and_answer_tokens(
    content: str,
    reasoning_content: str,
    completion_tokens: int,
    usage: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int, str]:
    """Return `(think_tokens, answer_tokens, source)` with exact accounting when available."""
    usage = usage or {}
    details = usage.get("completion_tokens_details") or {}
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        r_tok = max(0, int(details["reasoning_tokens"]))
        total = max(completion_tokens, r_tok)
        return r_tok, max(0, total - r_tok), "usage.completion_tokens_details.reasoning_tokens"

    if usage.get("reasoning_tokens") is not None:
        r_tok = max(0, int(usage["reasoning_tokens"]))
        total = max(completion_tokens, r_tok)
        return r_tok, max(0, total - r_tok), "usage.reasoning_tokens"

    think_text, answer_text, had_think = split_think_and_answer(content, reasoning_content)
    if not had_think or not think_text:
        total = completion_tokens if completion_tokens > 0 else estimate_token_count(answer_text)
        return 0, total, "no_think_block"

    est_think = estimate_token_count(think_text)
    est_answer = estimate_token_count(answer_text)
    est_total = est_think + est_answer
    if completion_tokens > 0 and est_total > 0:
        # Scale proportionally to server-reported completion_tokens so sum matches usage exactly
        think_tok = int(round(completion_tokens * (est_think / float(est_total))))
        think_tok = max(0, min(completion_tokens, think_tok))
        return think_tok, completion_tokens - think_tok, "proportional_to_usage"

    return est_think, est_answer, "estimated_text"


@dataclass
class ChatCompletionResult:
    content: str
    reasoning_content: str
    think_text: str
    answer_text: str
    had_think: bool
    tool_calls: List[Dict[str, Any]]
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    think_tokens: int
    answer_tokens: int
    think_token_source: str
    ttft_s: float
    e2e_s: float
    decode_s: float
    decode_tok_s: float
    e2e_tok_s: float
    mtp_acceptance_rate: Optional[float] = None
    mtp_accepted_tokens: Optional[int] = None
    mtp_drafted_tokens: Optional[int] = None
    raw_usage: Dict[str, Any] = field(default_factory=dict)
    response_headers: Dict[str, str] = field(default_factory=dict)
    request_payload: Dict[str, Any] = field(default_factory=dict)

    @property
    def hit_max_tokens(self) -> bool:
        return self.finish_reason == "length"


def parse_prometheus_mtp_metrics(metrics_text: str) -> Dict[str, Any]:
    """Parse Flare / vLLM Prometheus `/metrics` text for DSpark K=7 acceptance stats."""
    rate: Optional[float] = None
    accepted: Optional[float] = None
    drafted: Optional[float] = None
    mean_accepted_len: Optional[float] = None
    matched_series: Dict[str, float] = {}

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_key = parts[0]
        metric_name = metric_key.split("{", 1)[0].strip()
        try:
            value = float(parts[-1])
        except ValueError:
            continue

        lower = metric_name.lower()
        if lower in (
            "flare_mtp_draft_acceptance_rate",
            "flare_speculative_acceptance_rate",
            "dspark_draft_acceptance_rate",
            "vllm:spec_decode_draft_acceptance_rate",
        ):
            rate = value
            matched_series[metric_name] = value
        elif lower in (
            "flare_mtp_accepted_tokens_total",
            "flare_speculative_accepted_tokens_total",
            "dspark_accepted_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
        ):
            accepted = (accepted or 0.0) + value
            matched_series[metric_name] = accepted
        elif lower in (
            "flare_mtp_drafted_tokens_total",
            "flare_speculative_drafted_tokens_total",
            "dspark_drafted_tokens_total",
            "vllm:spec_decode_num_draft_tokens_total",
        ):
            drafted = (drafted or 0.0) + value
            matched_series[metric_name] = drafted
        elif lower in (
            "flare_mtp_mean_accepted_tokens",
            "vllm:spec_decode_mean_acceptance_length",
        ):
            mean_accepted_len = value
            matched_series[metric_name] = value

    if rate is None and accepted is not None and drafted is not None and drafted > 0:
        rate = accepted / drafted

    return {
        "acceptance_rate": rate,
        "accepted_tokens": int(round(accepted)) if accepted is not None else None,
        "drafted_tokens": int(round(drafted)) if drafted is not None else None,
        "mean_accepted_tokens": mean_accepted_len,
        "matched_series": matched_series,
    }


def _extract_mtp_from_response(
    payload: Dict[str, Any],
    headers: Dict[str, str],
) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    """Extract optional Flare DSpark acceptance telemetry from JSON body or headers."""
    rate: Optional[float] = None
    accepted: Optional[int] = None
    drafted: Optional[int] = None

    for container_key in ("flare_metrics", "speculative_metrics", "mtp_metrics", "usage"):
        block = payload.get(container_key)
        if not isinstance(block, dict):
            continue
        if rate is None:
            for rk in ("mtp_acceptance_rate", "draft_acceptance_rate", "speculative_acceptance_rate"):
                if block.get(rk) is not None:
                    try:
                        rate = float(block[rk])
                        break
                    except (TypeError, ValueError):
                        pass
        if accepted is None:
            for ak in ("mtp_accepted_tokens", "accepted_tokens", "spec_accepted_tokens"):
                if block.get(ak) is not None:
                    try:
                        accepted = int(block[ak])
                        break
                    except (TypeError, ValueError):
                        pass
        if drafted is None:
            for dk in ("mtp_drafted_tokens", "drafted_tokens", "spec_drafted_tokens"):
                if block.get(dk) is not None:
                    try:
                        drafted = int(block[dk])
                        break
                    except (TypeError, ValueError):
                        pass

    lower_headers = {k.lower(): v for k, v in headers.items()}
    if rate is None and "x-flare-mtp-acceptance" in lower_headers:
        try:
            rate = float(lower_headers["x-flare-mtp-acceptance"])
        except ValueError:
            pass
    if accepted is None and "x-flare-mtp-accepted-tokens" in lower_headers:
        try:
            accepted = int(lower_headers["x-flare-mtp-accepted-tokens"])
        except ValueError:
            pass
    if drafted is None and "x-flare-mtp-drafted-tokens" in lower_headers:
        try:
            drafted = int(lower_headers["x-flare-mtp-drafted-tokens"])
        except ValueError:
            pass

    if rate is None and accepted is not None and drafted is not None and drafted > 0:
        rate = accepted / float(drafted)

    return rate, accepted, drafted


class OpenAICompatClient:
    """Minimal, deterministic OpenAI-compatible client for Flare / vLLM / mock servers."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 600.0,
        loop_depth: Optional[int] = None,
        send_loop_depth: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must be provided explicitly")
        self.base_url = base_url.rstrip("/")
        self.model = model
        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self._api_key = resolved_key
        self.timeout_s = float(timeout_s)
        self.loop_depth = loop_depth
        self.send_loop_depth = send_loop_depth
        self.extra_headers = dict(extra_headers or {})
        self._server_rejects_loop_depth = False

    def _endpoint(self, path: str) -> str:
        path = path if path.startswith("/") else "/" + path
        if self.base_url.endswith("/v1") and path.startswith("/v1/"):
            return self.base_url + path[3:]
        return self.base_url + path

    def _root_endpoint(self, path: str) -> str:
        path = path if path.startswith("/") else "/" + path
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        return root.rstrip("/") + path

    def _headers(self, accept_sse: bool = False) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if accept_sse else "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        headers.update(self.extra_headers)
        return headers

    def list_models(self) -> Dict[str, Any]:
        req = urllib.request.Request(
            self._endpoint("/v1/models"),
            headers=self._headers(accept_sse=False),
            method="GET",
        )
        with _open_request(req, timeout=min(self.timeout_s, 30.0)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_metrics(self) -> Optional[Dict[str, Any]]:
        """Probe `/metrics` (Prometheus) for Flare / vLLM speculative decoding telemetry."""
        req = urllib.request.Request(
            self._root_endpoint("/metrics"),
            headers={"Accept": "text/plain"},
            method="GET",
        )
        try:
            with _open_request(req, timeout=min(self.timeout_s, 10.0)) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            return parse_prometheus_mtp_metrics(body)
        except (urllib.error.URLError, OSError, TimeoutError):
            return None

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 32768,
        seed: Optional[int] = 42,
        enable_thinking: bool = True,
        reasoning_effort: Optional[str] = None,
        stream: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> ChatCompletionResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
            # Flare / DeepSeek-V4.1-Flash contract: ALWAYS chat_template_kwargs.enable_thinking
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        sent_loop_depth = False
        if (
            self.loop_depth is not None
            and not self._server_rejects_loop_depth
            and (self.send_loop_depth or self.loop_depth != 1)
        ):
            payload["loop_depth"] = int(self.loop_depth)
            sent_loop_depth = True
        if extra_body:
            payload.update(extra_body)

        def _dispatch(req_payload: Dict[str, Any]) -> ChatCompletionResult:
            data = json.dumps(req_payload).encode("utf-8")
            req = urllib.request.Request(
                self._endpoint("/v1/chat/completions"),
                data=data,
                headers=self._headers(accept_sse=stream),
                method="POST",
            )
            start = time.perf_counter()
            if stream:
                return self._execute_stream(req, req_payload, start)
            return self._execute_non_stream(req, req_payload, start)

        try:
            return _dispatch(payload)
        except urllib.error.HTTPError as exc:
            if sent_loop_depth and exc.code in (400, 422):
                self._server_rejects_loop_depth = True
                retry_payload = dict(payload)
                retry_payload.pop("loop_depth", None)
                return _dispatch(retry_payload)
            raise

    def _execute_non_stream(
        self,
        req: urllib.request.Request,
        payload: Dict[str, Any],
        start: float,
    ) -> ChatCompletionResult:
        with _open_request(req, timeout=self.timeout_s) as resp:
            resp_headers = dict(resp.headers.items())
            body = json.loads(resp.read().decode("utf-8"))
        end = time.perf_counter()
        e2e_s = max(end - start, 1e-9)

        choices = body.get("choices") or [{}]
        choice0 = choices[0]
        message = choice0.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        tool_calls = list(message.get("tool_calls") or [])
        finish_reason = choice0.get("finish_reason")
        usage = body.get("usage") or {}

        think_text, answer_text, had_think = split_think_and_answer(content, reasoning)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(
            usage.get("completion_tokens") or estimate_token_count(content + reasoning)
        )
        think_tokens, answer_tokens, think_src = compute_think_and_answer_tokens(
            content, reasoning, completion_tokens, usage
        )
        mtp_rate, mtp_acc, mtp_draft = _extract_mtp_from_response(body, resp_headers)

        ttft_s = e2e_s
        decode_s = e2e_s
        decode_tok_s = completion_tokens / decode_s if decode_s > 0 else 0.0
        e2e_tok_s = completion_tokens / e2e_s if e2e_s > 0 else 0.0

        return ChatCompletionResult(
            content=content,
            reasoning_content=reasoning,
            think_text=think_text,
            answer_text=answer_text,
            had_think=had_think,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            think_tokens=think_tokens,
            answer_tokens=answer_tokens,
            think_token_source=think_src,
            ttft_s=ttft_s,
            e2e_s=e2e_s,
            decode_s=decode_s,
            decode_tok_s=decode_tok_s,
            e2e_tok_s=e2e_tok_s,
            mtp_acceptance_rate=mtp_rate,
            mtp_accepted_tokens=mtp_acc,
            mtp_drafted_tokens=mtp_draft,
            raw_usage=usage,
            response_headers=resp_headers,
            request_payload=payload,
        )

    def _execute_stream(
        self,
        req: urllib.request.Request,
        payload: Dict[str, Any],
        start: float,
    ) -> ChatCompletionResult:
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_call_accum: Dict[int, Dict[str, Any]] = {}
        finish_reason: Optional[str] = None
        usage: Dict[str, Any] = {}
        last_chunk: Dict[str, Any] = {}
        first_token_time: Optional[float] = None

        with _open_request(req, timeout=self.timeout_s) as resp:
            resp_headers = dict(resp.headers.items())
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                last_chunk = chunk
                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice0 = choices[0]
                if choice0.get("finish_reason") is not None:
                    finish_reason = choice0["finish_reason"]

                delta = choice0.get("delta") or {}
                c_piece = delta.get("content")
                r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                tc_deltas = delta.get("tool_calls") or []

                if first_token_time is None and (c_piece or r_piece or tc_deltas):
                    first_token_time = time.perf_counter()

                if c_piece:
                    content_parts.append(c_piece)
                if r_piece:
                    reasoning_parts.append(r_piece)
                for tc in tc_deltas:
                    idx = int(tc.get("index", 0))
                    entry = tool_call_accum.setdefault(
                        idx,
                        {
                            "id": tc.get("id", f"call_{idx}"),
                            "type": tc.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

        end = time.perf_counter()
        e2e_s = max(end - start, 1e-9)
        ttft_s = max((first_token_time - start) if first_token_time is not None else e2e_s, 1e-9)
        decode_s = max(end - first_token_time, 1e-9) if first_token_time is not None else e2e_s

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        tool_calls = [tool_call_accum[i] for i in sorted(tool_call_accum)]
        think_text, answer_text, had_think = split_think_and_answer(content, reasoning)

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(
            usage.get("completion_tokens") or estimate_token_count(content + reasoning)
        )
        think_tokens, answer_tokens, think_src = compute_think_and_answer_tokens(
            content, reasoning, completion_tokens, usage
        )
        mtp_rate, mtp_acc, mtp_draft = _extract_mtp_from_response(last_chunk, resp_headers)

        decode_tokens = max(completion_tokens - 1, 1) if completion_tokens > 1 else completion_tokens
        decode_tok_s = decode_tokens / decode_s if decode_s > 0 and completion_tokens > 0 else 0.0
        e2e_tok_s = completion_tokens / e2e_s if e2e_s > 0 else 0.0

        return ChatCompletionResult(
            content=content,
            reasoning_content=reasoning,
            think_text=think_text,
            answer_text=answer_text,
            had_think=had_think,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            think_tokens=think_tokens,
            answer_tokens=answer_tokens,
            think_token_source=think_src,
            ttft_s=ttft_s,
            e2e_s=e2e_s,
            decode_s=decode_s,
            decode_tok_s=decode_tok_s,
            e2e_tok_s=e2e_tok_s,
            mtp_acceptance_rate=mtp_rate,
            mtp_accepted_tokens=mtp_acc,
            mtp_drafted_tokens=mtp_draft,
            raw_usage=usage,
            response_headers=resp_headers,
            request_payload=payload,
        )
