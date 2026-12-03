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


def _import_local_modal_submodules() -> Tuple[Any, Any, Any]:
    """Import local ``_sdk``, ``config``, and ``cost`` without colliding with third-party ``modal``."""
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
    )


_sdk_mod, _cfg_mod, _cost_mod = _import_local_modal_submodules()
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

app = modal_sdk.App("ds41-precompute-l20")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

precompute_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.47.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
    )
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/app"})
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
)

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


def build_replay_prompts(
    schedule: Sequence[Mapping[str, Any]],
    *,
    prompts_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Attach prompt text to each scheduled replay item from a staged JSONL file or domain templates."""
    by_domain: Dict[str, List[str]] = {}
    if prompts_path is not None and prompts_path.exists():
        for raw_line in prompts_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            domain = str(rec.get("domain", "general_instruct"))
            text = rec.get("prompt") or rec.get("text")
            if not text and isinstance(rec.get("messages"), list):
                text = "\n".join(str(m.get("content", "")) for m in rec["messages"] if isinstance(m, dict))
            if text:
                by_domain.setdefault(domain, []).append(str(text))

    cursors: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for item in schedule:
        domain = str(item["domain"])
        pool = by_domain.get(domain) or list(_DOMAIN_PROMPT_TEMPLATES.get(domain, _DOMAIN_PROMPT_TEMPLATES["general_instruct"]))
        cursor = cursors.get(domain, 0)
        prompt_text = pool[cursor % len(pool)]
        cursors[domain] = cursor + 1
        out.append(
            {
                "sample_id": int(item["sample_id"]),
                "domain": domain,
                "prompt": f"[sample_id={item['sample_id']} domain={domain}]\n{prompt_text}",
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
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        raw_map = index_data.get("weight_map", {})
        return {k: base_dir / v for k, v in raw_map.items()}
    single_file = base_dir / "model.safetensors"
    if single_file.exists():
        from safetensors import safe_open

        with safe_open(str(single_file), framework="pt", device="cpu") as sf:
            return {k: single_file for k in sf.keys()}
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors weight files found under {base_dir}")
    from safetensors import safe_open

    wmap: Dict[str, Path] = {}
    for spath in shards:
        with safe_open(str(spath), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                wmap[k] = spath
    return wmap


def _materialize_prefix_to_module(
    module: Any,
    prefix: str,
    weight_map: Mapping[str, Path],
    *,
    device: str,
    dtype: Any,
) -> int:
    """Stream only the safetensors weights matching ``prefix`` into ``module`` on ``device``."""
    import torch
    from safetensors import safe_open

    by_file: Dict[Path, List[Tuple[str, str]]] = {}
    for full_key, fpath in weight_map.items():
        if full_key.startswith(prefix):
            rel_key = full_key[len(prefix) :]
            by_file.setdefault(fpath, []).append((full_key, rel_key))

    state_dict: Dict[str, Any] = {}
    for fpath, pairs in by_file.items():
        with safe_open(str(fpath), framework="pt", device="cpu") as sf:
            for full_key, rel_key in pairs:
                tensor = sf.get_tensor(full_key)
                if tensor.is_floating_point() and tensor.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                    tensor = tensor.to(dtype=dtype)
                state_dict[rel_key] = tensor.to(device=device, non_blocking=True)

    module.load_state_dict(state_dict, strict=False, assign=True)
    module.to(device=device)
    module.eval()
    return len(state_dict)


def _release_module_to_meta(module: Any) -> None:
    """Free GPU tensors held by a streamed submodule by resetting weights back to meta device."""
    import torch

    module.to_empty(device="meta")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.function(
    image=precompute_image,
    gpu="H200:1",
    cpu=16.0,
    memory=262144,  # 256 GiB host RAM for prefetching L0-L20 layer chunks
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
) -> Dict[str, Any]:
    """Modal H200 remote function executing layer-streamed L0–L20 BF16 extraction.

    Streams layers ``L0..L20`` in chunks of ``layers_per_stream_chunk`` from staged
    weights on ``/vol/weights/base/<rev>`` into H200 VRAM, executes no-grad forward
    passes over mixed-replay shards in streaming micro-batches, writes
    ``[tokens, 4, 5120]`` BF16 tensors (``40,960 bytes/token``) atomically as
    ``l20_shard_XXXXX.safetensors`` to ``/vol/l20-cache``, and commits after every
    shard so preemption loses at most 1 shard.
    """
    import torch
    from safetensors.torch import save_file as save_safetensors
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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
    prompts_path = (
        Path(prompts_file)
        if prompts_file
        else (Path(L20_CACHE_MOUNT_PATH) / "prompts.jsonl")
    )
    prompt_records = build_replay_prompts(schedule, prompts_path=prompts_path)

    total_shards = max(1, math.ceil(num_samples / shard_size_samples))
    manifest_path = cache_dir / "l20_manifest.json"
    existing_shards = load_resumable_manifest(manifest_path, expected_format="safetensors")

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    model_cfg = AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True, local_files_only=True)
    weight_map = _load_safetensors_weight_map(base_dir)

    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(model_cfg, trust_remote_code=True)
    backbone = getattr(skeleton, "model", skeleton)
    embed_tokens = backbone.embed_tokens
    layers = backbone.layers
    rotary_emb = getattr(backbone, "rotary_emb", None)

    encoder_end = min(DS41_ARCH.encoder_end, len(layers) - 1)
    layer_chunks = compute_layer_chunks(
        encoder_start=DS41_ARCH.encoder_start,
        encoder_end=encoder_end,
        chunk_size=layers_per_stream_chunk,
    )

    completed_this_run = 0
    skipped_verified = 0
    total_tokens_written = 0

    for shard_idx in range(total_shards):
        shard_name = f"l20_shard_{shard_idx:05d}.safetensors"
        meta_name = f"l20_shard_{shard_idx:05d}.meta.json"

        if is_shard_verified(cache_dir, shard_name, meta_name, existing_shards):
            skipped_verified += 1
            continue
        if completed_this_run >= max_steps:
            break

        start = shard_idx * shard_size_samples
        batch_records = prompt_records[start : start + shard_size_samples]
        if not batch_records:
            break

        domain_counts: Dict[str, int] = {}
        for rec in batch_records:
            d = str(rec["domain"])
            domain_counts[d] = domain_counts.get(d, 0) + 1

        # Tokenize into streaming micro-batches
        micro_batches: List[Tuple[Any, Any]] = []
        for mb_start in range(0, len(batch_records), max(1, micro_batch_size)):
            mb_texts = [r["prompt"] for r in batch_records[mb_start : mb_start + micro_batch_size]]
            enc = tokenizer(
                mb_texts,
                padding=True,
                truncation=True,
                max_length=avg_seq_len,
                return_tensors="pt",
            )
            micro_batches.append((enc["input_ids"], enc["attention_mask"]))

        # Step 1: Stream embed_tokens over all micro-batches in this shard
        _materialize_prefix_to_module(
            embed_tokens, "model.embed_tokens.", weight_map, device=device, dtype=compute_dtype
        )
        hidden_buffers: List[Any] = []
        with torch.inference_mode():
            for input_ids, _ in micro_batches:
                h = embed_tokens(input_ids.to(device=device, non_blocking=True)).to(dtype=compute_dtype)
                hidden_buffers.append(h.cpu())
        _release_module_to_meta(embed_tokens)

        # Step 2: Stream encoder layer chunks L0..L20 through H200 VRAM
        if rotary_emb is not None:
            _materialize_prefix_to_module(
                rotary_emb, "model.rotary_emb.", weight_map, device=device, dtype=compute_dtype
            )

        for chunk_start, chunk_end in layer_chunks:
            for layer_idx in range(chunk_start, chunk_end + 1):
                _materialize_prefix_to_module(
                    layers[layer_idx],
                    f"model.layers.{layer_idx}.",
                    weight_map,
                    device=device,
                    dtype=compute_dtype,
                )

            with torch.inference_mode():
                for mb_idx, (input_ids, attn_mask) in enumerate(micro_batches):
                    h = hidden_buffers[mb_idx].to(device=device, dtype=compute_dtype, non_blocking=True)
                    bsz, seq_len = input_ids.shape
                    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
                    # Standard causal additive mask [B, 1, S, S]
                    causal = torch.triu(
                        torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=compute_dtype),
                        diagonal=1,
                    )
                    mask_4d = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len)
                    pad_mask = (attn_mask.to(device=device) == 0).unsqueeze(1).unsqueeze(2)
                    mask_4d = mask_4d.masked_fill(pad_mask, float("-inf"))
                    pos_emb = rotary_emb(h, pos_ids) if rotary_emb is not None else None

                    for layer_idx in range(chunk_start, chunk_end + 1):
                        layer = layers[layer_idx]
                        layer_kwargs: Dict[str, Any] = {
                            "attention_mask": mask_4d,
                            "position_ids": pos_ids,
                            "use_cache": False,
                        }
                        if pos_emb is not None:
                            layer_kwargs["position_embeddings"] = pos_emb
                        try:
                            out = layer(h, **layer_kwargs)
                        except TypeError:
                            layer_kwargs.pop("position_embeddings", None)
                            out = layer(h, **layer_kwargs)
                        h = out[0] if isinstance(out, tuple) else out

                    hidden_buffers[mb_idx] = h.to(dtype=compute_dtype).cpu()

            for layer_idx in range(chunk_start, chunk_end + 1):
                _release_module_to_meta(layers[layer_idx])

        # Step 3: Pack unpadded tokens into [N_tokens, hc_streams, hidden_size] BF16 + atomic save
        token_states_list: List[Any] = []
        token_ids_list: List[Any] = []
        sample_offsets: List[int] = [0]
        running_tokens = 0

        for mb_idx, (input_ids, attn_mask) in enumerate(micro_batches):
            h_mb = hidden_buffers[mb_idx]  # [B, S, D] or [B, S, 4, D]
            for row in range(input_ids.shape[0]):
                valid_len = int(attn_mask[row].sum().item())
                if valid_len <= 0:
                    continue
                h_row = h_mb[row, :valid_len]
                if h_row.ndim == 2:
                    # Normalize standard [S, D] or flattened [S, 4*D] into [S, 4, D]
                    if h_row.shape[-1] == DS41_ARCH.hc_streams * int(getattr(model_cfg, "hidden_size", DS41_ARCH.hidden_size)):
                        h_row = h_row.view(valid_len, DS41_ARCH.hc_streams, -1)
                    else:
                        h_row = h_row.unsqueeze(1).expand(valid_len, DS41_ARCH.hc_streams, h_row.shape[-1]).contiguous()
                token_states_list.append(h_row.to(dtype=torch.bfloat16).contiguous())
                token_ids_list.append(input_ids[row, :valid_len].to(dtype=torch.int32).contiguous())
                running_tokens += valid_len
                sample_offsets.append(running_tokens)

        shard_states = torch.cat(token_states_list, dim=0).contiguous()
        shard_ids = torch.cat(token_ids_list, dim=0).contiguous()
        shard_offsets = torch.tensor(sample_offsets, dtype=torch.int64)

        shard_path = cache_dir / shard_name
        tmp_shard = cache_dir / f".{shard_name}.tmp"
        save_safetensors(
            {
                "l20_states": shard_states,
                "input_ids": shard_ids,
                "sample_offsets": shard_offsets,
            },
            str(tmp_shard),
        )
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
        # Commit volume after EVERY shard so preemption loses at most 1 shard
        l20_cache_volume.commit()

        completed_this_run += 1
        total_tokens_written += int(n_tokens)

    return {
        "status": "ok",
        "completed_this_run": completed_this_run,
        "skipped_verified": skipped_verified,
        "completed_shards": len(existing_shards),
        "total_shards": total_shards,
        "total_tokens_written": total_tokens_written,
        "layer_chunks": [list(c) for c in layer_chunks],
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
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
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
