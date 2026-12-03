"""Single-GPU (H200) Modal app precomputing frozen L0–L20 states onto ``dsv41-l20-cache``.

DeepSeek-V4.1-Flash-1017 has a 21-layer causal encoder (`L0–L20`) feeding a
4-stream HyperConnection state of shape `[seq_len, 4, 5120]` in BF16:
    4 * 5120 * 2 bytes = 40,960 bytes = 40.0 KiB/token (~40 KB/token).

Because `L0–L20` holds ~290 GB in FP8 (~13.8 GB/layer), a single H200 (141 GB VRAM)
streams `layers_per_stream_chunk=4` layers at a time over token super-batches,
keeping peak VRAM ~76–95 GB/GPU while caching sharded, SHA-256 verified L20 states
onto Modal Volume `dsv41-l20-cache` for fast downstream distillation and SFT.

Usage (local dry-run):
  python3 modal/precompute_l20.py --dry-run
  python3 modal/precompute_l20.py --dry-run --num-samples 8000 --max-steps 40
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal._sdk import HAS_REAL_MODAL_SDK, is_remote_launch_allowed, modal_sdk
from modal.config import (
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    DEFAULT_L20_DOMAIN_MIX,
    DS41_ARCH,
    HF_SECRET_NAME,
    HF_TOKEN_ENV_VAR,
    L20_CACHE_MOUNT_PATH,
    L20_CACHE_VOLUME_NAME,
    MIN_MIXED_REPLAY_RATIO,
    WEIGHTS_MOUNT_PATH,
    WEIGHTS_VOLUME_NAME,
    assert_no_secrets,
)
from modal.cost import (
    CostEstimate,
    VRAMBudget,
    enforce_budget_guardrails,
    enforce_vram_budget,
    estimate_job_cost,
    estimate_vram_budget,
    format_preflight_banner,
)

app = modal_sdk.App("ds41-precompute-l20")

precompute_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.47.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
    )
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
l20_cache_volume = modal_sdk.Volume.from_name(L20_CACHE_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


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


def build_mixed_replay_schedule(
    num_samples: int,
    domain_mix: Mapping[str, float] = DEFAULT_L20_DOMAIN_MIX,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically allocate sample IDs across coding, tool-calling, JSON, and general_instruct."""
    validate_domain_mix(domain_mix)
    rng = np.random.default_rng(seed)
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
    order = rng.permutation(len(records))
    return [records[int(i)] for i in order]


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
    plus per-shard metadata and a global `l20_manifest.json` with SHA-256 verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule = build_mixed_replay_schedule(num_samples, DEFAULT_L20_DOMAIN_MIX, seed=seed)
    total_shards = math.ceil(num_samples / shard_size)
    manifest_path = output_dir / "l20_manifest.json"
    existing_shards: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        existing_shards = json.loads(manifest_path.read_text(encoding="utf-8")).get("shards", {})

    rng = np.random.default_rng(seed)
    shards_written = 0
    shards_skipped = 0
    steps_budget = total_shards if max_steps is None else max_steps

    for shard_idx in range(total_shards):
        shard_name = f"shard_{shard_idx:05d}.bin"
        shard_path = output_dir / shard_name
        meta_path = output_dir / f"shard_{shard_idx:05d}.meta.json"

        prev = existing_shards.get(shard_name)
        if prev is not None and shard_path.exists() and meta_path.exists():
            actual_hash = _sha256_bytes(shard_path.read_bytes())
            if actual_hash == prev["sha256"]:
                shards_skipped += 1
                continue

        if shards_written >= steps_budget:
            break

        start = shard_idx * shard_size
        batch = schedule[start : start + shard_size]
        n_tokens = len(batch) * seq_len
        # Simulate frozen L0–L20 4-stream HyperConnection states [N_tokens, 4, D] in 2-byte float
        states = rng.standard_normal((n_tokens, hc_streams, hidden_dim)).astype(np.float16)
        raw_bytes = states.tobytes()
        tmp_path = shard_path.with_suffix(".bin.tmp")
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(shard_path)

        domain_counts: Dict[str, int] = {}
        for item in batch:
            domain_counts[item["domain"]] = domain_counts.get(item["domain"], 0) + 1

        shard_meta = {
            "shard_name": shard_name,
            "shard_index": shard_idx,
            "num_samples": len(batch),
            "num_tokens": n_tokens,
            "shape": [n_tokens, hc_streams, hidden_dim],
            "dtype": "float16",
            "bytes_per_token": hc_streams * hidden_dim * 2,
            "full_scale_bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
            "size_bytes": len(raw_bytes),
            "sha256": _sha256_bytes(raw_bytes),
            "domain_counts": domain_counts,
            "base_revision": BASE_MODEL_REVISION,
        }
        meta_path.write_text(json.dumps(shard_meta, indent=2, sort_keys=True), encoding="utf-8")
        existing_shards[shard_name] = shard_meta
        shards_written += 1

    manifest = {
        "schema_version": 1,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_repo": BASE_MODEL_REPO,
        "base_revision": BASE_MODEL_REVISION,
        "hc_streams": hc_streams,
        "full_scale_bytes_per_token": DS41_ARCH.l20_state_bytes_per_token,
        "total_shards_planned": total_shards,
        "completed_shards": len(existing_shards),
        "shards": existing_shards,
    }
    assert_no_secrets(manifest, context="l20_manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "shards_written": shards_written,
        "shards_skipped": shards_skipped,
        "completed_shards": len(existing_shards),
        "total_shards": total_shards,
        "manifest_path": str(manifest_path),
    }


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
) -> Dict[str, Any]:
    """Modal H200 remote function executing layer-streamed L0–L20 precompute.

    Streams layers `L0..L20` in chunks of `layers_per_stream_chunk` from staged
    weights on `/vol/weights/base/<rev>` into H200 VRAM, executes no-grad forward
    passes over mixed-replay shards, writes `[tokens, 4, 5120]` BF16 tensors
    (`40,960 bytes/token`) to `/vol/l20-cache`, and commits after every shard for
    preemption-safe resumability.
    """
    import torch  # imported inside Modal GPU container

    base_dir = Path(WEIGHTS_MOUNT_PATH) / "base" / BASE_MODEL_REVISION
    cache_dir = Path(L20_CACHE_MOUNT_PATH) / BASE_MODEL_REVISION
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not base_dir.exists():
        raise FileNotFoundError(
            f"Staged base weights not found at {base_dir}. Run modal/volume_stage.py first."
        )

    schedule = build_mixed_replay_schedule(num_samples, DEFAULT_L20_DOMAIN_MIX, seed=42)
    total_shards = math.ceil(num_samples / shard_size_samples)
    manifest_path = cache_dir / "l20_manifest.json"
    existing = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("shards", {})
        if manifest_path.exists()
        else {}
    )
    completed_this_run = 0
    for shard_idx in range(min(total_shards, max_steps)):
        shard_name = f"shard_{shard_idx:05d}.bin"
        if shard_name in existing and (cache_dir / shard_name).exists():
            continue
        # Production hook: load embedding + stream L0..L20 chunks of size `layers_per_stream_chunk`
        # under torch.inference_mode() and serialize `[tokens, 4, 5120]` bfloat16 bytes.
        raise NotImplementedError(
            "Connect DeepSeek-V4.1-Flash-1017 layer-stream loader once base weights are staged "
            f"on Modal Volume '{WEIGHTS_VOLUME_NAME}' (torch={torch.__version__})."
        )
    return {"completed_this_run": completed_this_run, "total_shards": total_shards}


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


def main(argv: Optional[Sequence[str]] = None) -> int:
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

    res = precompute_l20_remote.remote(
        num_samples=cfg.num_samples,
        avg_seq_len=cfg.avg_seq_len,
        shard_size_samples=cfg.shard_size_samples,
        layers_per_stream_chunk=cfg.layers_per_stream_chunk,
        max_steps=args.max_steps,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
