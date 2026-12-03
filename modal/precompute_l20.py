"""Single-GPU (H200) Modal app precomputing frozen L0–L20 states onto ``dsv41-l20-cache``.

DeepSeek-V4.1-Flash-1017 has a 21-layer causal encoder (`L0–L20`) feeding a
4-stream HyperConnection state of shape `[seq_len, 4, 5120]` in BF16:
    4 * 5120 * 2 bytes = 40,960 bytes = 40.0 KiB/token (~40 KB/token).

Because `L0–L20` holds ~290 GB in FP8 (~13.8 GB/layer), a single H200 (141 GB VRAM)
streams `layers_per_stream_chunk=4` layers at a time over token super-batches,
keeping peak VRAM ~76–95 GB/GPU while caching sharded, SHA-256 verified L20 states
onto Modal Volume `dsv41-l20-cache` for fast downstream distillation and SFT.

Usage (local dry-run & synthetic smoke):
  python3 modal/precompute_l20.py --dry-run
  python3 modal/precompute_l20.py --dry-run --num-samples 8000 --max-steps 40
  python3 modal/precompute_l20.py --local-smoke --max-steps 3
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # optional at parse time for standalone `modal run`
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_MODAL_SRC_DIR = _THIS_DIR if (_THIS_DIR / "_sdk.py").exists() else Path("/app/ds41_modal")
_REPO_ROOT = str(_MODAL_SRC_DIR.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_local_modal_submodules() -> Tuple[Any, Any, Any, Any, Any]:
    """Import local ``_sdk``, ``config``, ``cost``, ``weights_io``, and ``dsv41_model`` safely."""
    if __package__ in ("modal", "ds41_modal"):
        pkg = __package__
    else:
        existing = sys.modules.get("modal")
        mfile = getattr(existing, "__file__", None) if existing is not None else None
        is_local = (
            existing is not None
            and mfile is not None
            and os.path.realpath(str(Path(mfile).resolve().parent)) == os.path.realpath(str(_MODAL_SRC_DIR))
        )
        if is_local:
            pkg = "modal"
        else:
            if "ds41_modal" not in sys.modules:
                mod = types.ModuleType("ds41_modal")
                mod.__path__ = [str(_MODAL_SRC_DIR)]
                mod.__file__ = str(_MODAL_SRC_DIR / "__init__.py")
                mod.__package__ = "ds41_modal"
                sys.modules["ds41_modal"] = mod
            pkg = "ds41_modal"
    return (
        importlib.import_module(f"{pkg}._sdk"),
        importlib.import_module(f"{pkg}.config"),
        importlib.import_module(f"{pkg}.cost"),
        importlib.import_module(f"{pkg}.weights_io"),
        importlib.import_module(f"{pkg}.dsv41_model"),
    )


_sdk_mod, _cfg_mod, _cost_mod, _weights_io_mod, _dsv41_mod = _import_local_modal_submodules()
HAS_REAL_MODAL_SDK = _sdk_mod.HAS_REAL_MODAL_SDK
is_remote_launch_allowed = _sdk_mod.is_remote_launch_allowed
modal_sdk = _sdk_mod.modal_sdk

BASE_MODEL_REPO = _cfg_mod.BASE_MODEL_REPO
BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
DEFAULT_L20_DOMAIN_MIX = _cfg_mod.DEFAULT_L20_DOMAIN_MIX
DS41_ARCH = _cfg_mod.DS41_ARCH
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
L20_CACHE_MOUNT_PATH = _cfg_mod.L20_CACHE_MOUNT_PATH
L20_CACHE_VOLUME_NAME = _cfg_mod.L20_CACHE_VOLUME_NAME
MIN_MIXED_REPLAY_RATIO = _cfg_mod.MIN_MIXED_REPLAY_RATIO
TRAINING_CUDA_BASE_IMAGE = _cfg_mod.TRAINING_CUDA_BASE_IMAGE
WEIGHTS_MOUNT_PATH = _cfg_mod.WEIGHTS_MOUNT_PATH
WEIGHTS_VOLUME_NAME = _cfg_mod.WEIGHTS_VOLUME_NAME
assert_no_secrets = _cfg_mod.assert_no_secrets

CostEstimate = _cost_mod.CostEstimate
VRAMBudget = _cost_mod.VRAMBudget
enforce_budget_guardrails = _cost_mod.enforce_budget_guardrails
enforce_vram_budget = _cost_mod.enforce_vram_budget
estimate_job_cost = _cost_mod.estimate_job_cost
estimate_vram_budget = _cost_mod.estimate_vram_budget
format_preflight_banner = _cost_mod.format_preflight_banner

RawSafetensorsIndex = _weights_io_mod.RawSafetensorsIndex
load_safetensors_weight_map = _weights_io_mod.load_safetensors_weight_map
materialize_module_from_safetensors = _weights_io_mod.materialize_module_from_safetensors

SafetensorsEngramBank = _dsv41_mod.SafetensorsEngramBank
build_dsv41_embed_torch = _dsv41_mod.build_dsv41_embed_torch
dsv41_empty_kv_state_torch = _dsv41_mod.dsv41_empty_kv_state_torch
dsv41_init_streams_torch = _dsv41_mod.dsv41_init_streams_torch
load_dsv41_config = _dsv41_mod.load_dsv41_config
load_dsv41_layer_torch = _dsv41_mod.load_dsv41_layer_torch
load_dsv41_tokenizer = _dsv41_mod.load_dsv41_tokenizer

app = modal_sdk.App("ds41-precompute-l20")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

precompute_image = (
    modal_sdk.Image.from_registry(TRAINING_CUDA_BASE_IMAGE, add_python="3.11")
    .entrypoint([])
    .uv_pip_install(
        "torch>=2.6.0",
        "tokenizers>=0.20.0",
        "safetensors>=0.4.5",
        "datasets>=3.0.0",
        "huggingface_hub[hf_xet]>=1.0.0",
        "accelerate>=1.3.0",
        "einops>=0.8.0",
        "numpy>=1.26.0",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
)

# Verified public HuggingFace curated dataset candidates per mixed-replay domain
# (streamed lazily inside Modal containers with ordered fallbacks if a repo schema changes).
CURATED_HF_DATASET_SOURCES: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "coding": (
        {"path": "nvidia/OpenCodeReasoning", "name": "split_0", "split": "split_0"},
        {"path": "open-r1/codeforces-cots", "name": "solutions", "split": "train"},
        {"path": "HuggingFaceH4/CodeAlpaca_20K", "name": None, "split": "train"},
        {"path": "openai/gsm8k", "name": "main", "split": "train"},
    ),
    "tool_calling": (
        {"path": "Salesforce/xlam-function-calling-60k", "name": None, "split": "train"},
        {"path": "NousResearch/hermes-function-calling-v1", "name": None, "split": "train"},
        {"path": "glaiveai/glaive-function-calling-v2", "name": None, "split": "train"},
    ),
    "json_structured": (
        {"path": "ChristianAzinn/json-training", "name": None, "split": "train"},
        {"path": "NousResearch/json-mode-eval", "name": None, "split": "train"},
        {"path": "teknium/OpenHermes-2.5", "name": None, "split": "train"},
    ),
    "general_instruct": (
        {"path": "HuggingFaceH4/ultrachat_200k", "name": None, "split": "train_sft"},
        {"path": "Open-Orca/SlimOrca", "name": None, "split": "train"},
        {"path": "tatsu-lab/alpaca", "name": None, "split": "train"},
    ),
}

DOMAIN_TO_ID: Dict[str, int] = {
    "coding": 0,
    "tool_calling": 1,
    "json_structured": 2,
    "general_instruct": 3,
}

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])

# Deterministic fallback prompt templates by replay domain (used when no custom JSONL is staged)
_DOMAIN_PROMPT_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "coding": (
        "Write an O(n log n) Python algorithm to compute the length of the longest increasing subsequence and prove correctness.",
        "Implement a thread-safe LRU cache with O(1) get/put operations in Python and handle edge cases cleanly.",
        "Solve the shortest path problem on a directed graph with non-negative weights using Dijkstra's algorithm and a binary heap.",
        "Implement a persistent segment tree supporting range sum queries and point updates with clean unit tests.",
    ),
    "tool_calling": (
        "You have tool `search_docs(query: str, limit: int)`. Emit a valid JSON tool call to search for 'sliding window attention' with limit 5.",
        "Given tool `run_sql(database: str, query: str, read_only: bool)`, emit a read-only SQL query counting rows in `metrics`.",
        "Given tools `fetch_issue(repo: str, number: int)` and `list_commits(repo: str, branch: str)`, select the right tool for inspecting PR #42.",
    ),
    "json_structured": (
        "Return a strict JSON object with keys `status` (string), `latency_ms` (number), and `tags` (array of strings) summarizing a benchmark run.",
        "Convert the following release note into a valid JSON schema record containing `version`, `breaking_changes`, and `checksum`.",
        "Output a JSON array of 3 key-value configuration entries validating strict integer types with no trailing prose.",
    ),
    "general_instruct": (
        "Explain the trade-off between pre-norm and post-norm residual connections in deep transformers in three concise bullet points.",
        "Summarize the difference between TCP and UDP for low-latency RPC transport in under 120 words.",
        "List four concrete failure modes when checkpointing distributed training jobs onto network-attached storage and how to mitigate each.",
    ),
}


@dataclass(frozen=True)
class PrecomputeConfig:
    """Configuration for sharded, resumable frozen L0–L20 state caching."""

    num_samples: int = 8000
    avg_seq_len: int = 1280
    shard_size_samples: int = 200
    layers_per_stream_chunk: int = 4
    gpu_type: str = "H200"
    num_gpus: int = 1
    tier: int = 1
    domain_mix: Tuple[Tuple[str, float], ...] = tuple(DEFAULT_L20_DOMAIN_MIX.items())
    base_revision: str = BASE_MODEL_REVISION

    @property
    def total_tokens(self) -> int:
        return self.num_samples * self.avg_seq_len

    @property
    def total_shards(self) -> int:
        return max(1, math.ceil(self.num_samples / self.shard_size_samples))

    @property
    def estimated_cache_bytes(self) -> int:
        return self.total_tokens * DS41_ARCH.l20_state_bytes_per_token

    @property
    def estimated_cache_gb(self) -> float:
        return round(self.estimated_cache_bytes / (1024**3), 2)


def validate_domain_mix(domain_mix: Mapping[str, float]) -> None:
    """Ensure domain mix sums to 1.0 and preserves >=15% general instruction replay."""
    if not domain_mix:
        raise ValueError("domain_mix must be non-empty.")
    total = sum(domain_mix.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"domain_mix probabilities must sum to 1.0, got {total:.4f}")
    for domain, share in domain_mix.items():
        if share < 0.0:
            raise ValueError(f"Negative mix ratio for domain '{domain}': {share}")
    required_domains = ("coding", "tool_calling", "json_structured", "general_instruct")
    missing = [d for d in required_domains if d not in domain_mix]
    if missing:
        raise ValueError(f"domain_mix missing required mixed-replay domains: {missing}")
    if domain_mix["general_instruct"] < MIN_MIXED_REPLAY_RATIO - 1e-9:
        raise ValueError(
            f"general_instruct replay share ({domain_mix['general_instruct']:.2%}) "
            f"must be >= {MIN_MIXED_REPLAY_RATIO:.0%} to prevent non-coding instruction/tool regressions."
        )


def compute_layer_chunks(
    encoder_start: int = DS41_ARCH.encoder_start,
    encoder_end: int = DS41_ARCH.encoder_end,
    chunk_size: int = 4,
) -> List[Tuple[int, int]]:
    """Partition inclusive encoder layer range ``[encoder_start, encoder_end]`` into streamable chunks."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if encoder_end < encoder_start:
        raise ValueError(f"encoder_end ({encoder_end}) must be >= encoder_start ({encoder_start})")
    chunks: List[Tuple[int, int]] = []
    cur = encoder_start
    while cur <= encoder_end:
        hi = min(encoder_end, cur + chunk_size - 1)
        chunks.append((cur, hi))
        cur = hi + 1
    return chunks


def build_mixed_replay_schedule(
    num_samples: int,
    domain_mix: Mapping[str, float] = DEFAULT_L20_DOMAIN_MIX,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically allocate sample IDs across coding, tool-calling, JSON, and general_instruct."""
    validate_domain_mix(domain_mix)
    domains = list(domain_mix.keys())
    counts: Dict[str, int] = {}
    assigned = 0
    for d in domains[:-1]:
        c = int(round(num_samples * domain_mix[d]))
        counts[d] = c
        assigned += c
    counts[domains[-1]] = max(0, num_samples - assigned)

    # Guarantee floor for general_instruct when num_samples >= 7
    if num_samples >= 7:
        min_general = math.ceil(num_samples * MIN_MIXED_REPLAY_RATIO)
        if counts["general_instruct"] < min_general:
            deficit = min_general - counts["general_instruct"]
            counts["general_instruct"] += deficit
            counts["coding"] = max(0, counts["coding"] - deficit)

    records: List[Dict[str, Any]] = []
    idx = 0
    for domain in domains:
        for _ in range(counts[domain]):
            records.append({"sample_id": idx, "domain": domain})
            idx += 1
    if np is not None:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(records))
        return [records[int(i)] for i in order]
    py_rng = random.Random(seed)
    py_rng.shuffle(records)
    return records


def extract_prompt_and_completion(rec: Mapping[str, Any]) -> Tuple[str, str]:
    """Normalize heterogeneous HF/JSONL chat, coding, tool-calling, or instruct records into ``(prompt, completion)``."""
    # 1. Chat messages list (ultrachat, codeforces-cots, OpenHermes, ShareGPT-like)
    messages = rec.get("messages") or rec.get("conversations")
    if isinstance(messages, list) and messages:
        prompt_parts: List[str] = []
        completion_parts: List[str] = []
        last_assistant_idx = -1
        for i, m in enumerate(messages):
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            if role in ("assistant", "gpt", "model"):
                last_assistant_idx = i
        for i, m in enumerate(messages):
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or m.get("from") or "user").lower()
            content = str(m.get("content") or m.get("value") or "").strip()
            if not content:
                continue
            if i == last_assistant_idx and role in ("assistant", "gpt", "model"):
                completion_parts.append(content)
            else:
                prompt_parts.append(f"{role}: {content}")
        if prompt_parts or completion_parts:
            return "\n".join(prompt_parts).strip(), "\n".join(completion_parts).strip()

    # 2. xLAM function calling (query + tools -> answers)
    if "query" in rec and ("answers" in rec or "tools" in rec):
        tools_str = rec.get("tools", "")
        if not isinstance(tools_str, str):
            tools_str = json.dumps(tools_str, ensure_ascii=False)
        prompt = f"Available tools:\n{tools_str}\n\nUser request:\n{rec['query']}"
        ans = rec.get("answers", "")
        if not isinstance(ans, str):
            ans = json.dumps(ans, ensure_ascii=False)
        return prompt.strip(), ans.strip()

    # 3. OpenCodeReasoning / CodeAlpaca / GSM8K / Alpaca / generic prompt-completion
    prompt = str(
        rec.get("prompt")
        or rec.get("input")
        or rec.get("instruction")
        or rec.get("question")
        or rec.get("problem")
        or rec.get("text")
        or ""
    ).strip()
    if rec.get("instruction") and rec.get("input"):
        prompt = f"{rec['instruction']}\n\n{rec['input']}".strip()

    completion = str(
        rec.get("output")
        or rec.get("completion")
        or rec.get("response")
        or rec.get("answer")
        or rec.get("solution")
        or ""
    ).strip()
    return prompt, completion


def load_curated_hf_replay_prompts(
    domain_targets: Mapping[str, int],
    *,
    dataset_sources: Mapping[str, Sequence[Mapping[str, Any]]] = CURATED_HF_DATASET_SOURCES,
    hf_token: Optional[str] = None,
    seed: int = 42,
) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, Any]]:
    """Stream real public HuggingFace coding/tool/JSON/instruct datasets for each replay domain.

    Tries each domain's ordered candidate list with ``streaming=True`` so multi-GB repos
    never stall disk or network, returning ``(domain -> [(prompt, completion)], source_report)``.
    """
    from datasets import load_dataset

    by_domain: Dict[str, List[Tuple[str, str]]] = {}
    report: Dict[str, Any] = {}

    for domain, target_count in domain_targets.items():
        if target_count <= 0:
            by_domain[domain] = []
            report[domain] = {"loaded": 0, "source": "none"}
            continue

        candidates = dataset_sources.get(domain, ())
        collected: List[Tuple[str, str]] = []
        used_sources: List[str] = []
        errors: List[str] = []

        for spec in candidates:
            if len(collected) >= target_count:
                break
            ds_path = str(spec["path"])
            ds_name = spec.get("name")
            ds_split = str(spec.get("split", "train"))
            try:
                kwargs: Dict[str, Any] = {"split": ds_split, "streaming": True}
                if hf_token:
                    kwargs["token"] = hf_token
                ds = load_dataset(ds_path, ds_name, **kwargs) if ds_name else load_dataset(ds_path, **kwargs)
                if hasattr(ds, "shuffle"):
                    ds = ds.shuffle(seed=seed, buffer_size=min(2000, max(128, target_count)))
                added_here = 0
                for row in ds:
                    if not isinstance(row, Mapping):
                        continue
                    prompt, completion = extract_prompt_and_completion(row)
                    if not prompt or len(prompt) < 12:
                        continue
                    collected.append((prompt, completion))
                    added_here += 1
                    if len(collected) >= target_count:
                        break
                if added_here > 0:
                    used_sources.append(f"{ds_path}:{ds_split}({added_here})")
            except Exception as exc:
                errors.append(f"{ds_path}:{ds_split}: {type(exc).__name__}: {exc}")

        by_domain[domain] = collected
        report[domain] = {
            "requested": int(target_count),
            "loaded": len(collected),
            "sources": used_sources,
            "errors": errors[:4],
        }

    return by_domain, report


def build_replay_prompts(
    schedule: Sequence[Mapping[str, Any]],
    *,
    prompts_path: Optional[Path] = None,
    hf_by_domain: Optional[Mapping[str, Sequence[Tuple[str, str]]]] = None,
    require_prompts_path: bool = False,
) -> List[Dict[str, Any]]:
    """Attach ``(prompt, completion, full_text)`` to each scheduled replay item.

    Priority order:
      1. Explicit staged JSONL file at ``prompts_path`` (raises ``FileNotFoundError`` if
         ``require_prompts_path=True`` and missing).
      2. Curated HuggingFace samples passed via ``hf_by_domain``.
      3. Deterministic domain prompt templates (offline / smoke fallback only).
    """
    if require_prompts_path and (prompts_path is None or not prompts_path.exists()):
        raise FileNotFoundError(
            f"Explicit --prompts-file not found at {prompts_path}. "
            "Stage the JSONL file or use --dataset-source hf for curated public HF datasets."
        )

    by_domain: Dict[str, List[Tuple[str, str]]] = {}
    if prompts_path is not None and prompts_path.exists():
        for raw_line in prompts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, Mapping):
                continue
            domain = str(rec.get("domain", "general_instruct"))
            prompt, completion = extract_prompt_and_completion(rec)
            if prompt:
                by_domain.setdefault(domain, []).append((prompt, completion))

    if hf_by_domain:
        for domain, pairs in hf_by_domain.items():
            if pairs and not by_domain.get(domain):
                by_domain[domain] = [(str(p), str(c)) for p, c in pairs]

    cursors: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for item in schedule:
        domain = str(item["domain"])
        pool = by_domain.get(domain)
        if not pool:
            tmpl = _DOMAIN_PROMPT_TEMPLATES.get(domain, _DOMAIN_PROMPT_TEMPLATES["general_instruct"])
            pool = [(t, "") for t in tmpl]
        cursor = cursors.get(domain, 0)
        prompt_text, completion_text = pool[cursor % len(pool)]
        cursors[domain] = cursor + 1
        formatted_prompt = f"[sample_id={item['sample_id']} domain={domain}]\n{prompt_text}"
        full_text = f"{formatted_prompt}\n\n{completion_text}" if completion_text else formatted_prompt
        out.append(
            {
                "sample_id": int(item["sample_id"]),
                "domain": domain,
                "domain_id": DOMAIN_TO_ID.get(domain, DOMAIN_TO_ID["general_instruct"]),
                "prompt": formatted_prompt,
                "completion": completion_text,
                "full_text": full_text,
            }
        )
    return out


def estimate_precompute_cost_and_vram(
    cfg: PrecomputeConfig,
    *,
    max_steps: Optional[int] = None,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget]:
    """Estimate H200 wall-hours, USD spend, and per-GPU VRAM for L0–L20 precompute."""
    shards_to_run = cfg.total_shards if max_steps is None else min(cfg.total_shards, max_steps)
    tokens_to_process = min(cfg.total_tokens, shards_to_run * cfg.shard_size_samples * cfg.avg_seq_len)
    # Conservative effective throughput for layer-streamed L0–L20 FP8 prefill on 1x H200:
    # ~240 tok/s (accounting for host-to-GPU layer chunk streaming + volume writes)
    tokens_per_sec = 240.0 * cfg.num_gpus
    wall_hours = max(0.25, round(tokens_to_process / (tokens_per_sec * 3600.0), 3))
    cache_gb = round((tokens_to_process * DS41_ARCH.l20_state_bytes_per_token) / (1024**3), 2)

    estimate = estimate_job_cost(
        job_name="precompute_l20",
        tier=cfg.tier,
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        wall_hours=wall_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
        storage_gb=cache_gb,
        storage_days=14.0,
    )
    vram = estimate_vram_budget(
        workload="l20_precompute",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        seq_len=cfg.avg_seq_len,
        micro_batch_size=1,
        layers_per_stream_chunk=cfg.layers_per_stream_chunk,
        weights_dtype="fp8",
    )
    return estimate, vram


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def load_resumable_manifest(
    manifest_path: Path,
    *,
    expected_format: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load previously completed shard metadata from ``l20_manifest.json`` if present."""
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        shards = data.get("shards", {})
        if not isinstance(shards, dict):
            return {}
        if expected_format is None:
            return dict(shards)
        return {
            k: v
            for k, v in shards.items()
            if isinstance(v, dict) and v.get("format") == expected_format
        }
    except Exception:
        return {}


def is_shard_verified(
    cache_dir: Path,
    shard_name: str,
    meta_name: str,
    existing_shards: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Return True iff shard + metadata exist on disk and match recorded SHA-256."""
    prev = existing_shards.get(shard_name)
    if prev is None:
        return False
    shard_path = cache_dir / shard_name
    meta_path = cache_dir / meta_name
    if not shard_path.exists() or not meta_path.exists():
        return False
    expected_hash = prev.get("sha256")
    if not expected_hash:
        return False
    return _sha256_file(shard_path) == str(expected_hash)


def save_resumable_manifest_atomic(
    manifest_path: Path,
    *,
    shards: Mapping[str, Mapping[str, Any]],
    total_shards: int,
    hc_streams: int = DS41_ARCH.hc_streams,
    base_revision: str = BASE_MODEL_REVISION,
    shard_format: str = "safetensors",
) -> Dict[str, Any]:
    """Atomically write a SHA-256 verified ``l20_manifest.json``."""
    manifest: Dict[str, Any] = {
        "schema_version": 2,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_repo": BASE_MODEL_REPO,
        "base_revision": base_revision,
        "shard_format": shard_format,
        "hc_streams": hc_streams,
        "full_scale_bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
        "total_shards_planned": total_shards,
        "completed_shards": len(shards),
        "shards": dict(shards),
    }
    assert_no_secrets(manifest, context="l20_manifest")
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest


def write_l20_shard_npz_atomic(
    cache_dir: Path,
    shard_idx: int,
    states: np.ndarray,
    token_ids: np.ndarray,
    sample_offsets: np.ndarray,
    domain_counts: Mapping[str, int],
    *,
    base_revision: str = BASE_MODEL_REVISION,
) -> Dict[str, Any]:
    """Atomically write ``l20_shard_XXXXX.npz`` + sidecar metadata and return checksum record."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"l20_shard_{shard_idx:05d}.npz"
    meta_name = f"l20_shard_{shard_idx:05d}.meta.json"
    shard_path = cache_dir / shard_name
    meta_path = cache_dir / meta_name
    tmp_path = cache_dir / f".{shard_name}.tmp"

    with tmp_path.open("wb") as fh:
        np.savez(
            fh,
            l20_states=states,
            input_ids=token_ids.astype(np.int32),
            sample_offsets=sample_offsets.astype(np.int64),
        )
    tmp_path.replace(shard_path)

    n_tokens, hc_streams, hidden_dim = states.shape
    shard_meta: Dict[str, Any] = {
        "shard_name": shard_name,
        "meta_name": meta_name,
        "shard_index": shard_idx,
        "format": "npz",
        "num_samples": max(0, int(len(sample_offsets) - 1)),
        "num_tokens": int(n_tokens),
        "shape": [int(n_tokens), int(hc_streams), int(hidden_dim)],
        "dtype": str(states.dtype),
        "bytes_per_token": int(hc_streams * hidden_dim * states.dtype.itemsize),
        "full_scale_bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
        "size_bytes": shard_path.stat().st_size,
        "sha256": _sha256_file(shard_path),
        "domain_counts": dict(domain_counts),
        "base_revision": base_revision,
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(shard_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return shard_meta


def run_local_synthetic_precompute(
    output_dir: Path,
    *,
    num_samples: int = 20,
    seq_len: int = 16,
    shard_size: int = 8,
    hidden_dim: int = 32,
    hc_streams: int = DS41_ARCH.hc_streams,
    max_steps: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a resumable synthetic L0–L20 sharded precompute locally (for smoke tests).

    Writes BF16-equivalent (`float16`) 4-stream tensors `[tokens, hc_streams, hidden_dim]`
    into sharded ``l20_shard_XXXXX.npz`` archives plus per-shard metadata and a global
    ``l20_manifest.json`` with SHA-256 verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule = build_mixed_replay_schedule(num_samples, DEFAULT_L20_DOMAIN_MIX, seed=seed)
    total_shards = math.ceil(num_samples / shard_size)
    manifest_path = output_dir / "l20_manifest.json"
    existing_shards = load_resumable_manifest(manifest_path, expected_format="npz")

    rng = np.random.default_rng(seed)
    shards_written = 0
    shards_skipped = 0
    steps_budget = total_shards if max_steps is None else max_steps

    for shard_idx in range(total_shards):
        shard_name = f"l20_shard_{shard_idx:05d}.npz"
        meta_name = f"l20_shard_{shard_idx:05d}.meta.json"

        if is_shard_verified(output_dir, shard_name, meta_name, existing_shards):
            shards_skipped += 1
            continue

        if shards_written >= steps_budget:
            break

        start = shard_idx * shard_size
        batch = schedule[start : start + shard_size]
        n_tokens = len(batch) * seq_len
        states = rng.standard_normal((n_tokens, hc_streams, hidden_dim)).astype(np.float16)
        token_ids = rng.integers(0, 1024, size=(n_tokens,), dtype=np.int32)
        offsets = np.arange(0, (len(batch) + 1) * seq_len, seq_len, dtype=np.int64)

        domain_counts: Dict[str, int] = {}
        for item in batch:
            domain_counts[item["domain"]] = domain_counts.get(item["domain"], 0) + 1

        shard_meta = write_l20_shard_npz_atomic(
            output_dir,
            shard_idx,
            states,
            token_ids,
            offsets,
            domain_counts,
            base_revision=BASE_MODEL_REVISION,
        )
        existing_shards[shard_name] = shard_meta
        shards_written += 1

    save_resumable_manifest_atomic(
        manifest_path,
        shards=existing_shards,
        total_shards=total_shards,
        hc_streams=hc_streams,
        base_revision=BASE_MODEL_REVISION,
        shard_format="npz",
    )
    return {
        "shards_written": shards_written,
        "shards_skipped": shards_skipped,
        "completed_shards": len(existing_shards),
        "total_shards": total_shards,
        "manifest_path": str(manifest_path),
    }


def _load_safetensors_weight_map(base_dir: Path) -> Dict[str, Path]:
    """Resolve parameter-name -> safetensors file path from an HF checkpoint directory."""
    return load_safetensors_weight_map(base_dir)


def _materialize_prefix_to_module(
    module: Any,
    prefix: str,
    weight_map: Mapping[str, Path],
    *,
    device: str,
    dtype: Any,
    keep_quantized_frozen: bool = True,
    engram_cpu_offload: bool = True,
) -> Dict[str, int]:
    """Stream safetensors weights for ``prefix`` into ``module`` with FP8/MXFP4 & Engram CPU offload."""
    return materialize_module_from_safetensors(
        module,
        prefix,
        weight_map,
        device=device,
        dtype=dtype,
        keep_quantized_frozen=keep_quantized_frozen,
        engram_cpu_offload=engram_cpu_offload,
    )


def _release_module_to_meta(module: Any) -> None:
    """Free GPU tensors held by a streamed submodule by resetting weights back to meta device."""
    import torch

    module.to_empty(device="meta")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _forward_encoder_layer(
    layer: Any,
    h: Any,
    *,
    mask_4d: Any,
    pos_ids: Any,
    pos_emb: Any,
    input_ids: Any,
) -> Any:
    """Invoke a DeepSeek-V4.1 encoder layer with signature-aware kwargs (supporting Engram ``input_ids``)."""
    sig = inspect.signature(layer.forward)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    layer_kwargs: Dict[str, Any] = {
        "attention_mask": mask_4d,
        "position_ids": pos_ids,
        "use_cache": False,
    }
    if pos_emb is not None and (accepts_var_kw or "position_embeddings" in params):
        layer_kwargs["position_embeddings"] = pos_emb
    if input_ids is not None and ("input_ids" in params or accepts_var_kw):
        layer_kwargs["input_ids"] = input_ids
    try:
        out = layer(h, **layer_kwargs)
    except TypeError:
        layer_kwargs.pop("input_ids", None)
        layer_kwargs.pop("position_embeddings", None)
        out = layer(h, **layer_kwargs)
    return out[0] if isinstance(out, tuple) else out


@app.function(
    image=precompute_image,
    gpu="H200:1",
    cpu=16.0,
    memory=393216,  # 384 GiB host RAM for 196B Engram CPU offload + L0-L20 layer chunk prefetch
    timeout=18 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        L20_CACHE_MOUNT_PATH: l20_cache_volume,
    },
    secrets=[hf_secret],
)
def precompute_l20_remote(
    num_samples: int = 8000,
    avg_seq_len: int = 1280,
    shard_size_samples: int = 200,
    layers_per_stream_chunk: int = 4,
    max_steps: int = 40,
    micro_batch_size: int = 4,
    prompts_file: Optional[str] = None,
    dataset_source: str = "hf",
) -> Dict[str, Any]:
    """Modal H200 remote function executing layer-streamed L0–L20 BF16 extraction.

    Loads curated public HuggingFace coding/tool/JSON/instruct traces (when
    ``dataset_source="hf"``) or a staged JSONL file, streams ``L0..L20`` in chunks of
    ``layers_per_stream_chunk`` from ``/vol/weights/base/<rev>`` with on-the-fly
    FP8 + MXFP4 dequantization and Engram CPU offload, writes ``[tokens, 4, 5120]``
    BF16 tensors (``40,960 bytes/token``) + ``input_ids`` + ``loss_mask`` +
    ``sample_offsets`` + ``domain_ids`` atomically as ``l20_shard_XXXXX.safetensors``
    to ``/vol/l20-cache``, and commits after every shard.
    """
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file as save_safetensors

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = torch.bfloat16

    base_dir = Path(WEIGHTS_MOUNT_PATH) / "base" / BASE_MODEL_REVISION
    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not base_dir.exists():
        raise FileNotFoundError(
            f"Staged base weights not found at {base_dir}. Run modal/volume_stage.py first."
        )

    schedule = build_mixed_replay_schedule(num_samples, DEFAULT_L20_DOMAIN_MIX, seed=42)
    domain_targets: Dict[str, int] = {}
    for rec in schedule:
        d = str(rec["domain"])
        domain_targets[d] = domain_targets.get(d, 0) + 1

    dataset_report: Dict[str, Any] = {"dataset_source": dataset_source}
    hf_by_domain: Optional[Dict[str, List[Tuple[str, str]]]] = None
    prompts_path: Optional[Path] = Path(prompts_file) if prompts_file else None
    require_prompts = bool(prompts_file) or dataset_source == "jsonl"
    if prompts_path is None and dataset_source == "jsonl":
        prompts_path = Path(L20_CACHE_MOUNT_PATH) / "prompts.jsonl"

    if dataset_source == "hf" and prompts_path is None:
        hf_token = os.environ.get(HF_TOKEN_ENV_VAR)
        hf_by_domain, hf_report = load_curated_hf_replay_prompts(
            domain_targets,
            hf_token=hf_token,
            seed=42,
        )
        dataset_report["hf_sources"] = hf_report
        total_hf_loaded = sum(len(v) for v in hf_by_domain.values())
        if total_hf_loaded == 0:
            raise RuntimeError(
                f"Failed to load any samples from curated HuggingFace datasets: {hf_report}. "
                "Verify HF_TOKEN / network access or stage a JSONL file via --prompts-file."
            )

    prompt_records = build_replay_prompts(
        schedule,
        prompts_path=prompts_path,
        hf_by_domain=hf_by_domain,
        require_prompts_path=require_prompts,
    )

    total_shards = max(1, math.ceil(num_samples / shard_size_samples))
    manifest_path = cache_dir / "l20_manifest.json"
    existing_shards = load_resumable_manifest(manifest_path, expected_format="safetensors")

    # Direct JSON config + Rust tokenizers.Tokenizer loader (NEVER calls transformers.AutoConfig!)
    model_cfg = load_dsv41_config(base_dir)
    tokenizer = load_dsv41_tokenizer(base_dir, config=model_cfg)
    raw_index = RawSafetensorsIndex(base_dir, max_cached_shards=2)
    engram_bank = SafetensorsEngramBank(
        base_dir,
        model_cfg,
        index=raw_index,
        token_map_cache_path=cache_dir / "engram_token_map.u32",
    )

    encoder_end = min(DS41_ARCH.encoder_end, model_cfg.num_hidden_layers - 1)
    layer_chunks = compute_layer_chunks(
        encoder_start=DS41_ARCH.encoder_start,
        encoder_end=encoder_end,
        chunk_size=layers_per_stream_chunk,
    )

    completed_this_run = 0
    skipped_verified = 0
    total_tokens_written = 0
    quant_summary = {"fp8_modules": 0, "mxfp4_experts": 0, "engram_modules": 0}

    try:
        for shard_idx in range(total_shards):
            shard_name = f"l20_shard_{shard_idx:05d}.safetensors"
            meta_name = f"l20_shard_{shard_idx:05d}.meta.json"

            if is_shard_verified(cache_dir, shard_name, meta_name, existing_shards):
                skipped_verified += 1
                print(f"[precompute] shard={shard_idx + 1}/{total_shards} status=skipped_verified", flush=True)
                continue
            if completed_this_run >= max_steps:
                break

            shard_t0 = time.perf_counter()
            start = shard_idx * shard_size_samples
            batch_records = prompt_records[start : start + shard_size_samples]
            if not batch_records:
                break

            domain_counts: Dict[str, int] = {}
            for rec in batch_records:
                d = str(rec["domain"])
                domain_counts[d] = domain_counts.get(d, 0) + 1

            # Tokenize each sequence unpadded (exact causal prefix matching mlx-stq-trainer, zero pad waste)
            seq_items: List[Tuple[torch.Tensor, int, int, Any]] = []
            for rec in batch_records:
                ids_list = tokenizer.encode(
                    rec["full_text"],
                    add_special_tokens=True,
                    truncation=True,
                    max_length=avg_seq_len,
                )
                if len(ids_list) <= 1:
                    continue
                if rec.get("completion"):
                    p_ids = tokenizer.encode(
                        rec["prompt"],
                        add_special_tokens=True,
                        truncation=True,
                        max_length=avg_seq_len,
                    )
                    p_len = min(len(p_ids), max(0, len(ids_list) - 2))
                else:
                    p_len = 0
                dom_id = int(rec.get("domain_id", DOMAIN_TO_ID["general_instruct"]))
                ids_t = torch.tensor(ids_list, dtype=torch.long).unsqueeze(0)  # [1, S]
                hashes_np = engram_bank.hashes(ids_t)
                seq_items.append((ids_t, p_len, dom_id, hashes_np))

            if not seq_items:
                continue

            # Step 1: Embed all sequences in this shard via official `embed.weight` -> 4-stream mHC init
            embed_tokens = build_dsv41_embed_torch(raw_index, device=device, dtype=compute_dtype)
            seq_states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            with torch.inference_mode():
                for ids_t, _, _, _ in seq_items:
                    emb = embed_tokens(ids_t.to(device=device, non_blocking=True)).to(dtype=compute_dtype)
                    h0, pre0 = dsv41_init_streams_torch(emb, hc_mult=model_cfg.hc_mult)
                    skv0, ik0, sel0, cand0 = dsv41_empty_kv_state_torch(
                        1, int(ids_t.shape[1]), model_cfg, device="cpu", dtype=compute_dtype
                    )
                    seq_states.append((h0.cpu(), pre0.cpu(), skv0, ik0, sel0, cand0))
            del embed_tokens
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Step 2: Stream official DeepSeek-V4.1 encoder chunks L0..L20 (FP8 trunks + MXFP4 experts + os.pread Engram)
            for chunk_start, chunk_end in layer_chunks:
                chunk_t0 = time.perf_counter()
                chunk_layers: Dict[int, Any] = {}
                for layer_idx in range(chunk_start, chunk_end + 1):
                    layer_mod, st = load_dsv41_layer_torch(
                        raw_index,
                        layer_idx,
                        model_cfg,
                        device=device,
                        dtype=compute_dtype,
                    )
                    chunk_layers[layer_idx] = layer_mod
                    if completed_this_run == 0:
                        quant_summary["fp8_modules"] += st["fp8_modules"]
                        quant_summary["mxfp4_experts"] += st["mxfp4_experts"]
                        quant_summary["engram_modules"] += st["engram_modules"]

                with torch.inference_mode():
                    for s_i, (_, _, _, hashes_np) in enumerate(seq_items):
                        h, pre_lag, shared_kv, index_keys, selected, candidates = seq_states[s_i]
                        h = h.to(device=device, dtype=compute_dtype, non_blocking=True)
                        pre_lag = pre_lag.to(device=device, dtype=torch.float32, non_blocking=True)
                        shared_kv = shared_kv.to(device=device, dtype=compute_dtype, non_blocking=True)
                        index_keys = index_keys.to(device=device, dtype=compute_dtype, non_blocking=True)
                        selected = selected.to(device=device, dtype=torch.int32, non_blocking=True)
                        candidates = candidates.to(device=device, dtype=torch.uint8, non_blocking=True)

                        for layer_idx in range(chunk_start, chunk_end + 1):
                            eng_rows = None
                            if (
                                layer_idx in model_cfg.engram_layer_ids
                                and engram_bank.has_layer_table(layer_idx)
                            ):
                                eng_rows = engram_bank.gather_torch(
                                    layer_idx, hashes_np, device=device, dtype=compute_dtype
                                )
                            h, pre_lag, shared_kv, index_keys, selected, candidates = chunk_layers[layer_idx](
                                h,
                                pre_lag,
                                shared_kv,
                                index_keys,
                                selected,
                                candidates,
                                engram_rows=eng_rows,
                                select_index=True,
                            )

                        seq_states[s_i] = (
                            h.to(dtype=compute_dtype).cpu(),
                            pre_lag.to(dtype=torch.float32).cpu(),
                            shared_kv.to(dtype=compute_dtype).cpu(),
                            index_keys.to(dtype=compute_dtype).cpu(),
                            selected.to(dtype=torch.int32).cpu(),
                            candidates.to(dtype=torch.uint8).cpu(),
                        )

                del chunk_layers
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                chunk_s = max(1e-6, time.perf_counter() - chunk_t0)
                print(
                    f"[precompute] shard={shard_idx + 1}/{total_shards} layers=L{chunk_start}-L{chunk_end} "
                    f"seqs={len(seq_items)} chunk_s={chunk_s:.1f}s",
                    flush=True,
                )

            # Step 3: Pack unpadded L20 4-stream states + pre_lag + L20 shared_kv/indexer state atomically
            token_states_list: List[torch.Tensor] = []
            token_pre_list: List[torch.Tensor] = []
            token_shared_kv_list: List[torch.Tensor] = []
            token_index_keys_list: List[torch.Tensor] = []
            token_selected_list: List[torch.Tensor] = []
            token_candidates_list: List[torch.Tensor] = []
            token_ids_list: List[torch.Tensor] = []
            loss_mask_list: List[torch.Tensor] = []
            domain_ids_out: List[int] = []
            sample_offsets: List[int] = [0]
            running_tokens = 0

            max_sel_k = max((int(st[4].shape[-1]) for st in seq_states), default=0)
            max_cand_p = max((int(st[5].shape[-1]) for st in seq_states), default=0)

            for s_i, (ids_t, p_len, dom_id, _) in enumerate(seq_items):
                h, pre_lag, shared_kv, index_keys, selected, candidates = seq_states[s_i]
                valid_len = int(ids_t.shape[1])
                l_mask = torch.ones((valid_len,), dtype=torch.uint8)
                if p_len > 0:
                    l_mask[:p_len] = 0

                token_states_list.append(h[0, :valid_len].to(dtype=torch.bfloat16).contiguous())
                token_pre_list.append(pre_lag[0, :valid_len].to(dtype=torch.float32).contiguous())
                if shared_kv.shape[1] == valid_len:
                    token_shared_kv_list.append(shared_kv[0, :valid_len].to(dtype=torch.bfloat16).contiguous())
                else:
                    token_shared_kv_list.append(
                        torch.zeros((valid_len, model_cfg.head_dim), dtype=torch.bfloat16)
                    )
                if index_keys.shape[1] == valid_len:
                    token_index_keys_list.append(index_keys[0, :valid_len].to(dtype=torch.bfloat16).contiguous())
                else:
                    token_index_keys_list.append(
                        torch.zeros((valid_len, model_cfg.index_head_dim), dtype=torch.bfloat16)
                    )
                if max_sel_k > 0:
                    sel_row = selected[0, :valid_len].to(dtype=torch.int32)
                    if sel_row.shape[-1] < max_sel_k:
                        sel_row = F.pad(sel_row, (0, max_sel_k - sel_row.shape[-1]), value=-1)
                    token_selected_list.append(sel_row.contiguous())
                if max_cand_p > 0:
                    cand_row = candidates[0, :valid_len].to(dtype=torch.uint8)
                    if cand_row.shape[-1] < max_cand_p:
                        cand_row = F.pad(cand_row, (0, max_cand_p - cand_row.shape[-1]), value=0)
                    token_candidates_list.append(cand_row.contiguous())

                token_ids_list.append(ids_t[0, :valid_len].to(dtype=torch.int32).contiguous())
                loss_mask_list.append(l_mask)
                domain_ids_out.append(dom_id)
                running_tokens += valid_len
                sample_offsets.append(running_tokens)

            shard_states = torch.cat(token_states_list, dim=0).contiguous()
            shard_payload: Dict[str, torch.Tensor] = {
                "l20_states": shard_states,
                "l20_pre": torch.cat(token_pre_list, dim=0).contiguous(),
                "l20_shared_kv": torch.cat(token_shared_kv_list, dim=0).contiguous(),
                "l20_index_keys": torch.cat(token_index_keys_list, dim=0).contiguous(),
                "input_ids": torch.cat(token_ids_list, dim=0).contiguous(),
                "loss_mask": torch.cat(loss_mask_list, dim=0).contiguous(),
                "sample_offsets": torch.tensor(sample_offsets, dtype=torch.int64),
                "domain_ids": torch.tensor(domain_ids_out, dtype=torch.int32),
            }
            if token_selected_list:
                shard_payload["l20_selected"] = torch.cat(token_selected_list, dim=0).contiguous()
            if token_candidates_list:
                shard_payload["l20_candidates"] = torch.cat(token_candidates_list, dim=0).contiguous()

            shard_path = cache_dir / shard_name
            tmp_shard = cache_dir / f".{shard_name}.tmp"
            save_safetensors(shard_payload, str(tmp_shard))
            tmp_shard.replace(shard_path)

            n_tokens, hc_streams, hidden_dim = shard_states.shape
            shard_meta: Dict[str, Any] = {
                "shard_name": shard_name,
                "meta_name": meta_name,
                "shard_index": shard_idx,
                "format": "safetensors",
                "num_samples": len(sample_offsets) - 1,
                "num_tokens": int(n_tokens),
                "shape": [int(n_tokens), int(hc_streams), int(hidden_dim)],
                "dtype": "bfloat16",
                "bytes_per_token": int(hc_streams * hidden_dim * 2),
                "full_scale_bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
                "size_bytes": shard_path.stat().st_size,
                "sha256": _sha256_file(shard_path),
                "domain_counts": domain_counts,
                "dataset_source": dataset_source,
                "base_revision": BASE_MODEL_REVISION,
            }
            meta_path = cache_dir / meta_name
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(shard_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp_meta.replace(meta_path)

            existing_shards[shard_name] = shard_meta
            save_resumable_manifest_atomic(
                manifest_path,
                shards=existing_shards,
                total_shards=total_shards,
                hc_streams=int(hc_streams),
                base_revision=BASE_MODEL_REVISION,
                shard_format="safetensors",
            )
            l20_cache_volume.commit()

            completed_this_run += 1
            total_tokens_written += int(n_tokens)
            shard_s = max(1e-6, time.perf_counter() - shard_t0)
            tok_s = float(n_tokens) / shard_s
            print(
                f"[precompute] shard={shard_idx + 1}/{total_shards} samples={len(sample_offsets) - 1} "
                f"tokens={int(n_tokens)} shard_s={shard_s:.1f}s tok_s={tok_s:.1f} "
                f"completed={len(existing_shards)}/{total_shards}",
                flush=True,
            )
    finally:
        raw_index.close()

    return {
        "status": "ok",
        "completed_this_run": completed_this_run,
        "skipped_verified": skipped_verified,
        "completed_shards": len(existing_shards),
        "total_shards": total_shards,
        "total_tokens_written": total_tokens_written,
        "layer_chunks": [list(c) for c in layer_chunks],
        "quant_summary": quant_summary,
        "dataset_report": dataset_report,
        "manifest_path": str(manifest_path),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU H200 Modal app precomputing frozen L0–L20 4-stream states."
    )
    parser.add_argument("--num-samples", type=int, default=8000)
    parser.add_argument("--avg-seq-len", type=int, default=1280)
    parser.add_argument("--shard-size", type=int, default=200)
    parser.add_argument("--layers-per-chunk", type=int, default=4)
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--max-steps", type=int, default=40, help="Max shards to compute this run.")
    parser.add_argument(
        "--dataset-source",
        default="hf",
        choices=("hf", "jsonl", "templates"),
        help="Prompt dataset source: 'hf' (curated public HF coding/tool/JSON/instruct), 'jsonl', or 'templates'.",
    )
    parser.add_argument(
        "--prompts-file",
        default=None,
        help="Optional explicit JSONL path inside Modal container (e.g. /vol/l20-cache/prompts.jsonl).",
    )
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true", help="Run tiny local synthetic cache test.")
    parser.add_argument("--smoke-dir", default="/tmp/ds41-l20-smoke")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    cfg = PrecomputeConfig(
        num_samples=args.num_samples,
        avg_seq_len=args.avg_seq_len,
        shard_size_samples=args.shard_size,
        layers_per_stream_chunk=args.layers_per_chunk,
        gpu_type=args.gpu,
        num_gpus=1,
        tier=1,
    )
    validate_domain_mix(dict(cfg.domain_mix))
    estimate, vram = estimate_precompute_cost_and_vram(
        cfg,
        max_steps=args.max_steps,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(estimate, dry_run=args.dry_run or args.local_smoke)
    enforce_vram_budget(vram)

    summary = {
        "app": app.name,
        "weights_volume": WEIGHTS_VOLUME_NAME,
        "cache_volume": L20_CACHE_VOLUME_NAME,
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
        "estimated_cache_gb": cfg.estimated_cache_gb,
        "total_shards": cfg.total_shards,
        "layer_chunks": [list(c) for c in compute_layer_chunks(chunk_size=cfg.layers_per_stream_chunk)],
        "max_steps": args.max_steps,
        "dataset_source": args.dataset_source,
        "prompts_file": args.prompts_file,
        "curated_hf_sources": {k: [s["path"] for s in v] for k, v in CURATED_HF_DATASET_SOURCES.items()},
        "domain_mix": dict(cfg.domain_mix),
        "dry_run": args.dry_run,
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
    }
    assert_no_secrets(summary, context="precompute_l20_plan")

    if args.local_smoke:
        smoke_result = run_local_synthetic_precompute(
            Path(args.smoke_dir),
            num_samples=20,
            seq_len=16,
            shard_size=8,
            max_steps=args.max_steps,
        )
        summary["local_smoke"] = smoke_result
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(format_preflight_banner(estimate, vram, dry_run=True, max_steps=args.max_steps))
            print(f"Local synthetic precompute completed: {smoke_result}")
        return 0

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=args.max_steps))
        print(
            f"  L20 State Size    : {DS41_ARCH.l20_state_bytes_per_token:,} B/tok "
            f"(40.0 KiB/tok, 4x{DS41_ARCH.hidden_size} BF16)"
        )
        print(f"  Planned Cache     : {cfg.total_tokens:,} tokens across {cfg.total_shards} shards (~{cfg.estimated_cache_gb:.2f} GB)")
        print(f"  Dataset Source    : {args.dataset_source} (engram_cpu_offload=True, fp8+mxfp4_dequant=True)")
        print(f"  Mixed Replay Mix  : {dict(cfg.domain_mix)}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        res = precompute_l20_remote.remote(
            num_samples=cfg.num_samples,
            avg_seq_len=cfg.avg_seq_len,
            shard_size_samples=cfg.shard_size_samples,
            layers_per_stream_chunk=cfg.layers_per_stream_chunk,
            max_steps=args.max_steps,
            prompts_file=args.prompts_file,
            dataset_source=args.dataset_source,
        )
    print(json.dumps(res, indent=2))
    return 0


@app.local_entrypoint()
def modal_entrypoint(
    num_samples: int = 8000,
    avg_seq_len: int = 1280,
    shard_size: int = 200,
    layers_per_chunk: int = 4,
    gpu: str = "H200",
    max_steps: int = 40,
    dataset_source: str = "hf",
    prompts_file: str = "",
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    dry_run: bool = False,
    local_smoke: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/precompute_l20.py ...`)."""
    argv: List[str] = [
        "--num-samples",
        str(num_samples),
        "--avg-seq-len",
        str(avg_seq_len),
        "--shard-size",
        str(shard_size),
        "--layers-per-chunk",
        str(layers_per_chunk),
        "--gpu",
        gpu,
        "--max-steps",
        str(max_steps),
        "--dataset-source",
        dataset_source,
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if prompts_file:
        argv.extend(["--prompts-file", prompts_file])
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
    if dry_run:
        argv.append("--dry-run")
    if local_smoke:
        argv.append("--local-smoke")
    if json_output:
        argv.append("--json")
    rc = main(argv, in_modal_run=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
