"""Wall-clock, concurrency throughput (C1/C4/C8), and DSpark K=7 MTP telemetry suite.

Aligned with verified `llm-hub` baselines in CONTEXT.md (2026-11-27):
- C1 Tetris: 678.3 tok/s decode (653.4 e2e, 59 ms TTFT)
- C1 Python B+ tree: 561.0 tok/s decode
- C4 aggregate: 935.9 tok/s (299.0 / user)
- C8 aggregate: 1,195.5 tok/s (207.0 / user)
- DSpark K=7 vLLM 1017 reference acceptance:
  prose 16-19%, new_code 66-75%, rewriting 94.5%, json 42-44%.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence

from eval.client import ChatCompletionResult, OpenAICompatClient

CONTEXT_BASELINES: Dict[str, Any] = {
    "c1_tetris_decode_tok_s": 678.3,
    "c1_tetris_e2e_tok_s": 653.4,
    "c1_tetris_ttft_ms": 59.0,
    "c1_btree_decode_tok_s": 561.0,
    "c4_aggregate_decode_tok_s": 935.9,
    "c4_per_user_decode_tok_s": 299.0,
    "c8_aggregate_decode_tok_s": 1195.5,
    "c8_per_user_decode_tok_s": 207.0,
    "dspark_vllm_ref": {
        "prose": [0.16, 0.19],
        "new_code": [0.66, 0.75],
        "rewriting": [0.945, 0.945],
        "json": [0.42, 0.44],
    },
}

TETRIS_PROMPT = (
    "Write a complete, single-file HTML5 + Canvas + JavaScript implementation of Tetris "
    "with SRS wall kicks, hold piece, ghost piece, next-3 queue, scoring, and level speedup. "
    "Keep the code clean and self-contained."
)

BTREE_PROMPT = (
    "Implement a complete in-memory Python B+ tree supporting insert, delete, point lookup, "
    "and range scan with leaf sibling pointers, node splitting, and redistribution/merging."
)

CONCURRENCY_PROMPTS: List[str] = [
    TETRIS_PROMPT,
    BTREE_PROMPT,
    "Write a Python async HTTP connection pool with exponential backoff, jitter, and per-host concurrency caps.",
    "Implement a lock-free ring buffer in C++20 with acquire/release memory ordering and unit tests.",
    "Write a Rust LRU cache with O(1) get/put and TTL expiration without external crates.",
    "Implement a SQL recursive-descent parser in Python supporting SELECT, WHERE, JOIN, GROUP BY, and ORDER BY.",
    "Write a Python discrete-event simulator for a multi-GPU continuous-batching LLM scheduler.",
    "Implement a compact Roaring Bitmap in Python supporting union, intersection, and cardinality.",
]

ACCEPTANCE_PROBES: Dict[str, str] = {
    "prose": (
        "Write a clear 250-word technical essay explaining why PCIe Peer-to-Peer with "
        "Relaxed Ordering reduces all-reduce tail latency on 4-GPU Blackwell workstations."
    ),
    "new_code": (
        "Write a Python implementation of Dijkstra's algorithm and A* pathfinding on a "
        "weighted 2D grid with diagonal movement and obstacle avoidance."
    ),
    "rewriting": (
        "Rewrite the following Python function adding full type annotations and docstrings "
        "while preserving its exact logic:\n\n"
        "def merge_intervals(iv):\n"
        "    if not iv:\n"
        "        return []\n"
        "    iv.sort(key=lambda x: x[0])\n"
        "    out = [iv[0]]\n"
        "    for s, e in iv[1:]:\n"
        "        if s <= out[-1][1]:\n"
        "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
        "        else:\n"
        "            out.append((s, e))\n"
        "    return out\n"
    ),
    "json": (
        "Return a valid JSON object listing 8 benchmark profiles with fields: "
        "profile_name, loop_depth, target_tok_s, kv_cache_gb, mtp_draft_tokens, and enabled."
    ),
}


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def _run_concurrent_batch(
    client: OpenAICompatClient,
    prompts: Sequence[str],
    concurrency: int,
    *,
    max_tokens: int,
    seed: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    effort: Optional[str],
    workload_tag: str,
) -> Dict[str, Any]:
    """Execute `concurrency` parallel streaming completions and compute aggregate + per-user telemetry."""
    selected = [prompts[i % len(prompts)] for i in range(concurrency)]

    def _one(idx: int, prompt: str) -> ChatCompletionResult:
        return client.chat_completion(
            [
                {"role": "system", "content": f"Workload: {workload_tag}. Be thorough and precise."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed + idx,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
            stream=True,
        )

    results: List[ChatCompletionResult] = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one, i, p) for i, p in enumerate(selected)]
        for fut in as_completed(futures):
            results.append(fut.result())
    batch_wall_s = max(time.perf_counter() - wall_start, 1e-9)

    total_comp_tokens = sum(r.completion_tokens for r in results)
    per_user_decode = [r.decode_tok_s for r in results]
    per_user_e2e = [r.e2e_tok_s for r in results]
    ttft_ms_list = [r.ttft_s * 1000.0 for r in results]
    think_toks = [r.think_tokens for r in results]

    # Aggregate decode tok/s over the active decode window (batch_wall_s - min_ttft)
    min_ttft_s = min((r.ttft_s for r in results), default=0.0)
    active_decode_s = max(batch_wall_s - min_ttft_s, 1e-9)
    agg_decode_tok_s = total_comp_tokens / active_decode_s if concurrency > 1 else per_user_decode[0]
    agg_e2e_tok_s = total_comp_tokens / batch_wall_s

    mtp_rates = [r.mtp_acceptance_rate for r in results if r.mtp_acceptance_rate is not None]

    return {
        "workload": workload_tag,
        "concurrency": concurrency,
        "requests": len(results),
        "total_completion_tokens": total_comp_tokens,
        "batch_wall_clock_s": round(batch_wall_s, 4),
        "aggregate_decode_tok_s": round(agg_decode_tok_s, 2),
        "aggregate_e2e_tok_s": round(agg_e2e_tok_s, 2),
        "per_user_decode_tok_s_mean": round(statistics.mean(per_user_decode), 2),
        "per_user_decode_tok_s_median": round(statistics.median(per_user_decode), 2),
        "per_user_e2e_tok_s_mean": round(statistics.mean(per_user_e2e), 2),
        "ttft_ms_mean": round(statistics.mean(ttft_ms_list), 2),
        "ttft_ms_p50": round(_percentile(ttft_ms_list, 50.0), 2),
        "ttft_ms_p95": round(_percentile(ttft_ms_list, 95.0), 2),
        "mean_think_tokens": round(statistics.mean(think_toks), 2),
        "mtp_acceptance_rate": round(statistics.mean(mtp_rates), 4) if mtp_rates else None,
    }


def probe_dspark_acceptance(
    client: OpenAICompatClient,
    *,
    max_tokens: int = 256,
    seed: int = 42,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Probe DSpark K=7 draft acceptance rate across prose, new_code, rewriting, and json."""
    categories: Dict[str, Any] = {}
    all_rates: List[float] = []
    source_used = "unavailable"

    for idx, (category, prompt) in enumerate(ACCEPTANCE_PROBES.items()):
        before = client.fetch_metrics()
        res = client.chat_completion(
            [
                {"role": "system", "content": f"DSpark acceptance probe category={category}."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            seed=seed + idx,
            enable_thinking=enable_thinking,
            stream=True,
            extra_body={"probe_category": category},
        )
        after = client.fetch_metrics()

        rate: Optional[float] = None
        accepted_delta: Optional[int] = None
        drafted_delta: Optional[int] = None
        src = "unavailable"

        # Prefer per-request payload/header telemetry (exact per-category isolation)
        if res.mtp_acceptance_rate is not None:
            rate = res.mtp_acceptance_rate
            accepted_delta = res.mtp_accepted_tokens
            drafted_delta = res.mtp_drafted_tokens
            src = "response_telemetry"
        elif (
            before
            and after
            and before.get("accepted_tokens") is not None
            and after.get("accepted_tokens") is not None
            and before.get("drafted_tokens") is not None
            and after.get("drafted_tokens") is not None
        ):
            d_acc = int(after["accepted_tokens"]) - int(before["accepted_tokens"])
            d_drf = int(after["drafted_tokens"]) - int(before["drafted_tokens"])
            if d_drf > 0 and d_acc >= 0:
                accepted_delta = d_acc
                drafted_delta = d_drf
                rate = d_acc / float(d_drf)
                src = "prometheus_counter_delta"
        elif after and after.get("acceptance_rate") is not None:
            rate = float(after["acceptance_rate"])
            src = "prometheus_gauge"

        if rate is not None:
            all_rates.append(rate)
            source_used = src

        categories[category] = {
            "acceptance_rate": round(rate, 4) if rate is not None else None,
            "accepted_tokens": accepted_delta,
            "drafted_tokens": drafted_delta,
            "decode_tok_s": round(res.decode_tok_s, 2),
            "completion_tokens": res.completion_tokens,
            "source": src,
            "vllm_1017_ref_band": CONTEXT_BASELINES["dspark_vllm_ref"][category],
        }

    return {
        "overall_acceptance_rate": round(statistics.mean(all_rates), 4) if all_rates else None,
        "telemetry_source": source_used,
        "categories": categories,
    }


def run_speed_suite(
    client: OpenAICompatClient,
    *,
    concurrencies: Sequence[int] = (1, 4, 8),
    max_tokens: int = 1024,
    acceptance_max_tokens: int = 256,
    seed: int = 42,
    temperature: float = 1.0,
    top_p: float = 1.0,
    effort: str = "high",
    enable_thinking: bool = True,
    lcb_wall_clock_s_per_solved: Optional[float] = None,
) -> Dict[str, Any]:
    """Run C1 Tetris, C1 B+ tree, C4, C8 concurrency sweeps, and DSpark K=7 acceptance probes."""
    c1_tetris = _run_concurrent_batch(
        client,
        [TETRIS_PROMPT],
        concurrency=1,
        max_tokens=max_tokens,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        enable_thinking=enable_thinking,
        effort=effort,
        workload_tag="c1_tetris",
    )
    c1_btree = _run_concurrent_batch(
        client,
        [BTREE_PROMPT],
        concurrency=1,
        max_tokens=max_tokens,
        seed=seed + 100,
        temperature=temperature,
        top_p=top_p,
        enable_thinking=enable_thinking,
        effort=effort,
        workload_tag="c1_btree",
    )

    concurrency_runs: Dict[str, Any] = {"C1": c1_tetris}
    for c in concurrencies:
        if c == 1:
            continue
        concurrency_runs[f"C{c}"] = _run_concurrent_batch(
            client,
            CONCURRENCY_PROMPTS,
            concurrency=c,
            max_tokens=max_tokens,
            seed=seed + 1000 * c,
            temperature=temperature,
            top_p=top_p,
            enable_thinking=enable_thinking,
            effort=effort,
            workload_tag=f"c{c}_coding_sweep",
        )

    acceptance = probe_dspark_acceptance(
        client,
        max_tokens=acceptance_max_tokens,
        seed=seed,
        enable_thinking=False,
    )

    think_vals = [c1_tetris["mean_think_tokens"], c1_btree["mean_think_tokens"]]
    for key, run in concurrency_runs.items():
        if key != "C1":
            think_vals.append(run["mean_think_tokens"])

    c4_run = concurrency_runs.get("C4")
    c8_run = concurrency_runs.get("C8")

    return {
        "suite": "speed_and_telemetry",
        "config": {
            "concurrencies": list(concurrencies),
            "max_tokens": max_tokens,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "effort": effort,
            "enable_thinking": enable_thinking,
        },
        "baselines_context_md": CONTEXT_BASELINES,
        "c1_tetris": c1_tetris,
        "c1_btree": c1_btree,
        "concurrency": concurrency_runs,
        "dspark_k7_acceptance": acceptance,
        "summary": {
            "c1_tetris_decode_tok_s": c1_tetris["aggregate_decode_tok_s"],
            "c1_tetris_e2e_tok_s": c1_tetris["aggregate_e2e_tok_s"],
            "c1_tetris_ttft_ms": c1_tetris["ttft_ms_mean"],
            "c1_btree_decode_tok_s": c1_btree["aggregate_decode_tok_s"],
            "c4_aggregate_decode_tok_s": c4_run["aggregate_decode_tok_s"] if c4_run else None,
            "c4_per_user_decode_tok_s": c4_run["per_user_decode_tok_s_mean"] if c4_run else None,
            "c8_aggregate_decode_tok_s": c8_run["aggregate_decode_tok_s"] if c8_run else None,
            "c8_per_user_decode_tok_s": c8_run["per_user_decode_tok_s_mean"] if c8_run else None,
            "mean_think_tokens": round(statistics.mean(think_vals), 2) if think_vals else 0.0,
            "dspark_k7_overall_acceptance": acceptance["overall_acceptance_rate"],
            "wall_clock_s_per_solved_problem": lcb_wall_clock_s_per_solved,
        },
    }
