"""Resumable Modal app caching base weights and loop adapter onto ``dsv41-weights``.

Stages:
  1. Base model: ``deepseek-ai/DeepSeek-V4.1-Flash-1017``
     (pinned revision ``1bae0e1088993b9b82de08f59de5be5a34e42170``)
  2. Loop adapter: ``sliderforthewin/Looped-DeepSeek-V4.1-Flash``
     (default ``R5-A@300``; supports ``R5-A@250``, ``R4-B'@200``)
  3. Optional Flare package: ``local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE``
     (pinned revision ``1a828e726b79adef9a686afd66a588567e20d96c``)

Runs on a CPU-only Modal container (zero GPU spend) with SHA-256 manifest
validation and resumable skip-on-verified semantics. Uses Modal Secret
``hf-token`` (``HF_TOKEN``) and never commits or logs tokens.

Usage (local dry-run):
  python3 modal/volume_stage.py --dry-run
  python3 modal/volume_stage.py --dry-run --include-flare --max-steps 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

ADAPTER_REPO = _cfg_mod.ADAPTER_REPO
ADAPTER_REQUIRED_ENTRIES = _cfg_mod.ADAPTER_REQUIRED_ENTRIES
ADAPTER_VARIANT_SUBPATHS = _cfg_mod.ADAPTER_VARIANT_SUBPATHS
BASE_MODEL_REPO = _cfg_mod.BASE_MODEL_REPO
BASE_MODEL_REVISION = _cfg_mod.BASE_MODEL_REVISION
DEFAULT_ADAPTER_VARIANT = _cfg_mod.DEFAULT_ADAPTER_VARIANT
FLARE_REPO = _cfg_mod.FLARE_REPO
FLARE_REVISION = _cfg_mod.FLARE_REVISION
HF_SECRET_NAME = _cfg_mod.HF_SECRET_NAME
HF_TOKEN_ENV_VAR = _cfg_mod.HF_TOKEN_ENV_VAR
KNOWN_ADAPTER_VARIANTS = _cfg_mod.KNOWN_ADAPTER_VARIANTS
WEIGHTS_MOUNT_PATH = _cfg_mod.WEIGHTS_MOUNT_PATH
WEIGHTS_VOLUME_NAME = _cfg_mod.WEIGHTS_VOLUME_NAME
assert_no_secrets = _cfg_mod.assert_no_secrets

CostEstimate = _cost_mod.CostEstimate
enforce_budget_guardrails = _cost_mod.enforce_budget_guardrails
estimate_job_cost = _cost_mod.estimate_job_cost
format_preflight_banner = _cost_mod.format_preflight_banner

app = modal_sdk.App("ds41-volume-stage")

_LOCAL_DIR_IGNORE: List[str] = ["__pycache__", "*.pyc", ".pytest_cache"]

staging_image = (
    modal_sdk.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_xet]>=1.0.0", "safetensors>=0.4.5")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": "/app"})
    .add_local_dir(str(_MODAL_SRC_DIR), "/app/ds41_modal", ignore=_LOCAL_DIR_IGNORE)
)

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])


@dataclass(frozen=True)
class FileChecksumRecord:
    """Checksum / metadata verification record for a single staged file."""

    relpath: str
    size_bytes: int
    sha256: str = ""
    mtime_ns: int = 0
    verification_mode: str = "sha256"


@dataclass(frozen=True)
class ArtifactStageSpec:
    """Pinned artifact to download into the Modal weights Volume."""

    key: str
    repo_id: str
    revision: Optional[str]
    target_subdir: str
    estimated_gb: float
    allow_patterns: Tuple[str, ...] = ()
    required_entries: Tuple[str, ...] = ()


@dataclass
class StagingManifest:
    """Persistent JSON manifest written to the weights Volume for resumability."""

    schema_version: int
    created_at_utc: str
    volume_name: str
    artifacts: Dict[str, Dict[str, Any]]

    def to_json(self) -> str:
        payload = asdict(self)
        assert_no_secrets(payload, context="staging_manifest")
        return json.dumps(payload, indent=2, sort_keys=True)


def compute_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-hash a file with SHA-256 (8 MiB chunks for throughput on large shards)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def _adapter_allow_patterns(adapter_variant: str) -> Tuple[str, ...]:
    """Return exact HF allow_patterns matching ``sliderforthewin/Looped-DeepSeek-V4.1-Flash``."""
    subpath = ADAPTER_VARIANT_SUBPATHS.get(adapter_variant, "")
    if not subpath:
        # Repo root IS R5-A@300 (r5a-000300): loop.json, entry.safetensors, core/, coda/
        return ("loop.json", "entry.safetensors", "core/*", "core/**", "coda/*", "coda/**")
    if adapter_variant == "R4-B'@200":
        return (
            f"{subpath}/*",
            f"{subpath}/**",
            "checkpoints/*r4b*/*",
            "checkpoints/*r4b*/**",
        )
    return (f"{subpath}/*", f"{subpath}/**")


def build_stage_specs(
    *,
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    include_flare: bool = False,
    skip_adapter: bool = False,
) -> List[ArtifactStageSpec]:
    """Return pinned artifact staging specs for ``dsv41-weights``."""
    if adapter_variant not in KNOWN_ADAPTER_VARIANTS:
        raise ValueError(
            f"Unknown adapter variant '{adapter_variant}'. Known: {KNOWN_ADAPTER_VARIANTS}"
        )
    specs = [
        ArtifactStageSpec(
            key="base_model",
            repo_id=BASE_MODEL_REPO,
            revision=BASE_MODEL_REVISION,
            target_subdir=f"base/{BASE_MODEL_REVISION}",
            estimated_gb=600.0,
            required_entries=("config.json",),
        ),
    ]
    if not skip_adapter:
        specs.append(
            ArtifactStageSpec(
                key="loop_adapter",
                repo_id=ADAPTER_REPO,
                revision="main",
                target_subdir=f"adapters/{adapter_variant}",
                estimated_gb=0.15,
                allow_patterns=_adapter_allow_patterns(adapter_variant),
                required_entries=ADAPTER_REQUIRED_ENTRIES,
            )
        )
    if include_flare:
        specs.append(
            ArtifactStageSpec(
                key="flare_package",
                repo_id=FLARE_REPO,
                revision=FLARE_REVISION,
                target_subdir=f"flare/{FLARE_REVISION}",
                estimated_gb=497.0,
                required_entries=(),
            )
        )
    return specs


def _promote_nested_adapter_dir(target_dir: Path, adapter_variant: str) -> None:
    """Flatten checkpoint subdirs (e.g. ``checkpoints/r5a-000250``) into ``target_dir`` root."""
    if (target_dir / "loop.json").exists():
        return
    subpath = ADAPTER_VARIANT_SUBPATHS.get(adapter_variant, "")
    candidate: Optional[Path] = None
    if subpath and (target_dir / subpath / "loop.json").exists():
        candidate = target_dir / subpath
    else:
        ckpt_root = target_dir / "checkpoints"
        if ckpt_root.exists():
            for child in sorted(ckpt_root.iterdir()):
                if child.is_dir() and (child / "loop.json").exists():
                    candidate = child
                    break
    if candidate is None:
        return
    for item in sorted(candidate.iterdir()):
        dst = target_dir / item.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(item), str(dst))
    ckpt_root = target_dir / "checkpoints"
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root, ignore_errors=True)


def verify_adapter_layout(adapter_dir: Path) -> Tuple[bool, List[str]]:
    """Validate that a staged loop adapter directory contains the upstream contract."""
    missing: List[str] = []
    for entry in ADAPTER_REQUIRED_ENTRIES:
        target = adapter_dir / entry
        if not target.exists():
            missing.append(entry)
    loop_json = adapter_dir / "loop.json"
    if loop_json.exists():
        try:
            data = json.loads(loop_json.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                missing.append("loop.json(invalid_object)")
        except Exception:
            missing.append("loop.json(invalid_json)")
    return len(missing) == 0, missing


_SMALL_FILE_SHA256_MAX_BYTES: int = 64 * 1024 * 1024  # 64 MiB


def build_directory_checksums(
    root: Path,
    max_files: Optional[int] = None,
    *,
    verify_sha256: bool = True,
    small_file_sha256_max_bytes: int = _SMALL_FILE_SHA256_MAX_BYTES,
    max_workers: int = 8,
) -> List[FileChecksumRecord]:
    """Build sorted verification records for regular files under ``root``.

    When ``verify_sha256=False`` (default for cloud staging after HF Xet download
    verification), files larger than ``small_file_sha256_max_bytes`` record exact
    ``size_bytes`` + ``mtime_ns`` without burning 30-60+ minutes re-hashing 600 GB
    of shards, while small metadata and adapter files are still SHA-256 hashed.
    When ``verify_sha256=True``, SHA-256 hashing runs in parallel across workers.
    """
    if not root.exists():
        return []
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not p.name.endswith(".tmp")
        and ".cache" not in p.relative_to(root).parts
    )
    if max_files is not None:
        files = files[:max_files]

    def _record_for(path: Path) -> FileChecksumRecord:
        rel = path.relative_to(root).as_posix()
        st = path.stat()
        should_hash = verify_sha256 or st.st_size <= small_file_sha256_max_bytes
        if should_hash:
            return FileChecksumRecord(
                relpath=rel,
                size_bytes=st.st_size,
                sha256=compute_sha256(path),
                mtime_ns=st.st_mtime_ns,
                verification_mode="sha256",
            )
        return FileChecksumRecord(
            relpath=rel,
            size_bytes=st.st_size,
            sha256="",
            mtime_ns=st.st_mtime_ns,
            verification_mode="hf_size_mtime",
        )

    workers = max(1, min(max_workers, len(files))) if files else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_record_for, files))
    return [_record_for(p) for p in files]


def validate_manifest(
    mount_root: Path,
    manifest_path: Optional[Path] = None,
    *,
    verify_sha256: bool = True,
) -> Tuple[bool, List[str]]:
    """Verify every file listed in ``staging_manifest.json`` (size + mtime, and SHA-256 when recorded)."""
    mpath = manifest_path or (mount_root / "staging_manifest.json")
    if not mpath.exists():
        return False, [f"Manifest not found: {mpath}"]

    data = json.loads(mpath.read_text(encoding="utf-8"))
    errors: List[str] = []
    for key, art in data.get("artifacts", {}).items():
        subdir = mount_root / art["target_subdir"]
        if not subdir.exists():
            errors.append(f"{key}: missing directory {subdir}")
            continue
        for rec in art.get("files", []):
            fpath = subdir / rec["relpath"]
            if not fpath.exists():
                errors.append(f"{key}: missing file {rec['relpath']}")
                continue
            st = fpath.stat()
            if st.st_size != rec["size_bytes"]:
                errors.append(
                    f"{key}: size mismatch for {rec['relpath']} "
                    f"(expected {rec['size_bytes']}, got {st.st_size})"
                )
                continue
            expected_sha = rec.get("sha256") or ""
            if verify_sha256 and expected_sha:
                actual_hash = compute_sha256(fpath)
                if actual_hash != expected_sha:
                    errors.append(
                        f"{key}: sha256 mismatch for {rec['relpath']} "
                        f"(expected {expected_sha[:12]}..., got {actual_hash[:12]}...)"
                    )
            elif rec.get("mtime_ns") and st.st_mtime_ns != rec["mtime_ns"]:
                errors.append(
                    f"{key}: mtime_ns mismatch for {rec['relpath']} "
                    f"(expected {rec['mtime_ns']}, got {st.st_mtime_ns})"
                )
        if key == "loop_adapter":
            ok, missing = verify_adapter_layout(subdir)
            if not ok:
                errors.append(f"loop_adapter: incomplete layout, missing {missing}")
    return len(errors) == 0, errors


def stage_local_directory_resumable(
    *,
    source_map: Dict[str, Path],
    dest_root: Path,
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    max_steps: int = 1000,
) -> StagingManifest:
    """Resumable local staging & manifest writer (used in unit tests & offline checks)."""
    dest_root.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_root / "staging_manifest.json"
    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    specs = build_stage_specs(adapter_variant=adapter_variant, include_flare="flare_package" in source_map)
    artifacts_out: Dict[str, Dict[str, Any]] = dict(existing_manifest.get("artifacts", {}))
    steps_used = 0

    for spec in specs:
        if spec.key not in source_map:
            continue
        src_dir = source_map[spec.key]
        dst_dir = dest_root / spec.target_subdir
        dst_dir.mkdir(parents=True, exist_ok=True)

        prev_files = {
            rec["relpath"]: rec for rec in artifacts_out.get(spec.key, {}).get("files", [])
        }
        staged_records: List[Dict[str, Any]] = []
        skipped_count = 0
        copied_count = 0

        for src_file in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            if steps_used >= max_steps:
                break
            rel = src_file.relative_to(src_dir).as_posix()
            dst_file = dst_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)

            # Resumable skip if already present and checksum-verified
            prev = prev_files.get(rel)
            if (
                prev is not None
                and dst_file.exists()
                and dst_file.stat().st_size == prev["size_bytes"]
                and compute_sha256(dst_file) == prev["sha256"]
            ):
                staged_records.append(prev)
                skipped_count += 1
                continue

            tmp_file = dst_file.with_suffix(dst_file.suffix + ".tmp")
            tmp_file.write_bytes(src_file.read_bytes())
            tmp_file.replace(dst_file)
            rec = FileChecksumRecord(
                relpath=rel,
                size_bytes=dst_file.stat().st_size,
                sha256=compute_sha256(dst_file),
            )
            staged_records.append(asdict(rec))
            copied_count += 1
            steps_used += 1

        artifacts_out[spec.key] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "target_subdir": spec.target_subdir,
            "files": staged_records,
            "copied_this_run": copied_count,
            "skipped_verified": skipped_count,
        }

    manifest = StagingManifest(
        schema_version=1,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        volume_name=WEIGHTS_VOLUME_NAME,
        artifacts=artifacts_out,
    )
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def estimate_staging_cost(
    *,
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    include_flare: bool = False,
    skip_adapter: bool = False,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> CostEstimate:
    """Estimate CPU-only staging runtime + 7-day Volume storage cost."""
    specs = build_stage_specs(
        adapter_variant=adapter_variant,
        include_flare=include_flare,
        skip_adapter=skip_adapter,
    )
    total_gb = sum(s.estimated_gb for s in specs)
    # ~100 MB/s effective HF transfer over Modal backbone => ~0.36 TB/hr
    est_wall_hours = max(0.5, round(total_gb / 360.0, 2))
    return estimate_job_cost(
        job_name="volume_stage",
        tier=1,
        gpu_type="H200",
        num_gpus=0,
        wall_hours=est_wall_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
        storage_gb=total_gb,
        storage_days=7.0,
    )


@app.function(
    image=staging_image,
    cpu=16.0,
    memory=65536,
    timeout=4 * 3600,
    volumes={WEIGHTS_MOUNT_PATH: weights_volume},
    secrets=[hf_secret],
)
def stage_weights_remote(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    include_flare: bool = False,
    skip_adapter: bool = False,
    verify_sha256: bool = False,
    max_steps: int = 2000,
) -> Dict[str, Any]:
    """Modal remote function downloading pinned HF repos into ``dsv41-weights``."""
    from huggingface_hub import snapshot_download  # imported inside Modal container

    token = os.environ.get(HF_TOKEN_ENV_VAR)
    mount_root = Path(WEIGHTS_MOUNT_PATH)
    specs = build_stage_specs(
        adapter_variant=adapter_variant,
        include_flare=include_flare,
        skip_adapter=skip_adapter,
    )
    manifest_path = mount_root / "staging_manifest.json"
    existing: Dict[str, Any] = {}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts_out: Dict[str, Dict[str, Any]] = dict(existing.get("artifacts", {}))

    for spec in specs:
        target_dir = mount_root / spec.target_subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        # Note: huggingface_hub >= 1.0 removed resume_download (resume is always on by default).
        kwargs: Dict[str, Any] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "local_dir": str(target_dir),
            "token": token,
        }
        if spec.allow_patterns:
            kwargs["allow_patterns"] = list(spec.allow_patterns)
        snapshot_download(**kwargs)
        if spec.key == "loop_adapter":
            _promote_nested_adapter_dir(target_dir, adapter_variant)
        records = build_directory_checksums(
            target_dir,
            max_files=max_steps,
            verify_sha256=verify_sha256,
            max_workers=min(16, os.cpu_count() or 8),
        )
        artifacts_out[spec.key] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "target_subdir": spec.target_subdir,
            "verification_mode": "sha256" if verify_sha256 else "hf_size_mtime",
            "files": [asdict(r) for r in records],
        }
        weights_volume.commit()

    manifest = StagingManifest(
        schema_version=1,
        created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        volume_name=WEIGHTS_VOLUME_NAME,
        artifacts=artifacts_out,
    )
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    weights_volume.commit()

    ok, errors = validate_manifest(mount_root, manifest_path, verify_sha256=verify_sha256)
    return {
        "status": "verified" if ok else "validation_failed",
        "verification_mode": "sha256" if verify_sha256 else "hf_size_mtime",
        "errors": errors,
        "artifact_count": len(artifacts_out),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable Modal Volume weight stager for DeepSeek-V4.1-Flash-1017 + loop adapter."
    )
    parser.add_argument(
        "--adapter-variant",
        default=DEFAULT_ADAPTER_VARIANT,
        choices=KNOWN_ADAPTER_VARIANTS,
        help="Loop adapter variant to stage from sliderforthewin/Looped-DeepSeek-V4.1-Flash.",
    )
    parser.add_argument(
        "--include-flare",
        action="store_true",
        help="Also stage the 497 GiB NVIDIA Flare package revision onto dsv41-weights.",
    )
    parser.add_argument(
        "--skip-adapter",
        action="store_true",
        help="Stage only the base model (skip upstream loop adapter download).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Compute full parallel SHA-256 across all >64 MiB weight shards (off by default; HF Xet verifies integrity on download).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Maximum shard/file verification steps per staging pass (for resumable batching).",
    )
    parser.add_argument(
        "--prior-tier-spend-usd",
        type=float,
        default=0.0,
        help="Already accrued Tier 1 Modal spend in USD.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Optional tighter per-run USD cap (cannot exceed TIER1_MAX_USD=$300).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print staging plan, HF pins, and cost estimate without launching Modal jobs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, in_modal_run: bool = False) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")

    specs = build_stage_specs(
        adapter_variant=args.adapter_variant,
        include_flare=args.include_flare,
        skip_adapter=args.skip_adapter,
    )
    estimate = estimate_staging_cost(
        adapter_variant=args.adapter_variant,
        include_flare=args.include_flare,
        skip_adapter=args.skip_adapter,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(estimate, dry_run=args.dry_run)

    plan_payload = {
        "app": app.name,
        "volume": WEIGHTS_VOLUME_NAME,
        "mount_path": WEIGHTS_MOUNT_PATH,
        "secret_name": HF_SECRET_NAME,
        "max_steps": args.max_steps,
        "verify_sha256": args.verify_sha256,
        "skip_adapter": args.skip_adapter,
        "dry_run": args.dry_run,
        "artifacts": [asdict(s) for s in specs],
        "cost_estimate": estimate.to_dict(),
    }
    assert_no_secrets(plan_payload, context="volume_stage_plan")

    if args.json:
        print(json.dumps(plan_payload, indent=2))
    else:
        print(format_preflight_banner(estimate, dry_run=args.dry_run, max_steps=args.max_steps))
        for spec in specs:
            print(
                f"  - [{spec.key}] {spec.repo_id} @ {spec.revision} "
                f"-> {WEIGHTS_MOUNT_PATH}/{spec.target_subdir} (~{spec.estimated_gb:.1f} GB)"
            )

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    run_ctx = contextlib.nullcontext() if in_modal_run else app.run()
    with run_ctx:
        result = stage_weights_remote.remote(
            adapter_variant=args.adapter_variant,
            include_flare=args.include_flare,
            skip_adapter=args.skip_adapter,
            verify_sha256=args.verify_sha256,
            max_steps=args.max_steps,
        )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "verified" else 1


@app.local_entrypoint()
def modal_entrypoint(
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT,
    include_flare: bool = False,
    skip_adapter: bool = False,
    verify_sha256: bool = False,
    max_steps: int = 2000,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: float = 0.0,
    dry_run: bool = False,
    json_output: bool = False,
) -> None:
    """Modal CLI entrypoint (`modal run modal/volume_stage.py ...`)."""
    argv: List[str] = [
        "--adapter-variant",
        adapter_variant,
        "--max-steps",
        str(max_steps),
        "--prior-tier-spend-usd",
        str(prior_tier_spend_usd),
    ]
    if include_flare:
        argv.append("--include-flare")
    if skip_adapter:
        argv.append("--skip-adapter")
    if verify_sha256:
        argv.append("--verify-sha256")
    if max_budget_usd > 0.0:
        argv.extend(["--max-budget-usd", str(max_budget_usd)])
    if dry_run:
        argv.append("--dry-run")
    if json_output:
        argv.append("--json")
    rc = main(argv, in_modal_run=True)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
