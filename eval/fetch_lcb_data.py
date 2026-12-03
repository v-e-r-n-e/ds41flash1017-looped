#!/usr/bin/env python3
"""Stdlib helper CLI to download and verify upstream LiveCodeBench `bench_data/`.

Fetches split definitions (`all33.txt`, `r13.txt`, optional `expanded104.txt`)
and LiveCodeBench JSONL datasets from `jasontitus/dsv41-loop-eval` (`bench_data/`)
for apples-to-apples Tier 1 evaluation runs, then verifies file integrity and
`eval.suites.livecodebench.load_lcb_problems` compatibility.

Zero external dependencies (Python 3.9+ stdlib only).

Usage:
  python3 -m eval.fetch_lcb_data --output-dir bench_data --dry-run
  python3 -m eval.fetch_lcb_data --output-dir bench_data
  python3 -m eval.fetch_lcb_data --output-dir bench_data --verify-only
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval.suites.livecodebench import load_lcb_problems

DEFAULT_UPSTREAM_REPO = "jasontitus/dsv41-loop-eval"
DEFAULT_UPSTREAM_REF = "main"
DEFAULT_UPSTREAM_SUBDIR = "bench_data"

REQUIRED_SPLIT_FILES: Tuple[str, ...] = ("all33.txt", "r13.txt")
KNOWN_FALLBACK_FILES: Tuple[str, ...] = (
    "all33.txt",
    "r13.txt",
    "expanded104.txt",
    "lcb_v6.jsonl",
    "livecodebench_v6.jsonl",
    "problems.jsonl",
)
ALLOWED_EXTENSIONS: Tuple[str, ...] = (".txt", ".jsonl", ".json")


def _github_contents_url(repo: str, subdir: str, ref: str) -> str:
    clean_subdir = subdir.strip("/")
    return f"https://api.github.com/repos/{repo}/contents/{clean_subdir}?ref={ref}"


def _raw_github_url(repo: str, subdir: str, ref: str, filename: str) -> str:
    clean_subdir = subdir.strip("/")
    return f"https://raw.githubusercontent.com/{repo}/{ref}/{clean_subdir}/{filename}"


def _build_request(url: str, *, accept: str = "*/*") -> urllib.request.Request:
    headers = {
        "User-Agent": "ds41flash1017-looped-eval/0.1",
        "Accept": accept,
    }
    # Optional authenticated GitHub API rate-limit relief; never logged
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token and "github.com" in url:
        headers["Authorization"] = f"Bearer {gh_token}"
    return urllib.request.Request(url, headers=headers, method="GET")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_id_lines(path: Path) -> List[str]:
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        tok = line.strip()
        if tok and not tok.startswith("#"):
            ids.append(tok)
    return ids


def plan_fetch(
    *,
    output_dir: Union[str, Path],
    repo: str = DEFAULT_UPSTREAM_REPO,
    ref: str = DEFAULT_UPSTREAM_REF,
    subdir: str = DEFAULT_UPSTREAM_SUBDIR,
) -> Dict[str, Any]:
    """Return the exact planned fetch manifest without issuing any network requests."""
    out = Path(output_dir)
    api_url = _github_contents_url(repo, subdir, ref)
    expected_files = [
        {
            "name": name,
            "required": name in REQUIRED_SPLIT_FILES,
            "raw_url": _raw_github_url(repo, subdir, ref, name),
            "target_path": str(out / name),
        }
        for name in KNOWN_FALLBACK_FILES
    ]
    return {
        "dry_run": True,
        "repo": repo,
        "ref": ref,
        "subdir": subdir,
        "output_dir": str(out),
        "discovery_api_url": api_url,
        "expected_files": expected_files,
        "verification_checks": [
            "all33.txt present with non-empty problem IDs",
            "r13.txt present with non-empty problem IDs (subset of all33.txt)",
            "At least one valid *.jsonl LiveCodeBench file loadable by eval.suites.livecodebench.load_lcb_problems",
            "SHA-256 manifest written to manifest.json",
        ],
    }


def _discover_remote_files(
    *,
    repo: str,
    ref: str,
    subdir: str,
    timeout_s: float,
    opener: Callable[..., Any],
) -> Tuple[List[Dict[str, str]], str]:
    """List remote files in `bench_data/` via GitHub Contents API with raw URL fallback."""
    api_url = _github_contents_url(repo, subdir, ref)
    req = _build_request(api_url, accept="application/vnd.github+json")
    try:
        with opener(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if isinstance(payload, list):
            discovered: List[Dict[str, str]] = []
            for entry in payload:
                if not isinstance(entry, dict) or entry.get("type") != "file":
                    continue
                name = str(entry.get("name") or "")
                if not name or not name.lower().endswith(ALLOWED_EXTENSIONS):
                    continue
                dl_url = str(entry.get("download_url") or _raw_github_url(repo, subdir, ref, name))
                discovered.append({"name": name, "url": dl_url})
            if discovered:
                return discovered, "github_contents_api"
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, json.JSONDecodeError):
        pass

    fallback = [
        {"name": name, "url": _raw_github_url(repo, subdir, ref, name)}
        for name in KNOWN_FALLBACK_FILES
    ]
    return fallback, "raw_fallback"


def verify_bench_data(output_dir: Union[str, Path]) -> Dict[str, Any]:
    """Verify downloaded `bench_data/` split files and LiveCodeBench JSONL compatibility."""
    root = Path(output_dir)
    errors: List[str] = []
    warnings: List[str] = []

    if not root.exists() or not root.is_dir():
        return {
            "valid": False,
            "output_dir": str(root),
            "errors": [f"Output directory does not exist: {root}"],
            "warnings": [],
            "splits": {},
            "jsonl_files": [],
        }

    splits_info: Dict[str, Dict[str, Any]] = {}
    split_id_sets: Dict[str, set] = {}
    for fname in ("all33.txt", "r13.txt", "expanded104.txt"):
        fp = root / fname
        if fp.is_file():
            ids = _read_id_lines(fp)
            split_id_sets[fname] = set(ids)
            splits_info[fname] = {
                "path": str(fp),
                "count": len(ids),
                "unique_count": len(set(ids)),
                "sha256": _sha256_file(fp),
            }
            if not ids:
                errors.append(f"Split file is empty: {fname}")
        elif fname in REQUIRED_SPLIT_FILES:
            errors.append(f"Missing required split file: {fname}")

    if "all33.txt" in split_id_sets and "r13.txt" in split_id_sets:
        missing_in_all33 = sorted(split_id_sets["r13.txt"] - split_id_sets["all33.txt"])
        if missing_in_all33:
            warnings.append(
                f"r13.txt has {len(missing_in_all33)} ID(s) not listed in all33.txt: "
                f"{missing_in_all33[:5]}"
            )

    jsonl_paths = sorted(root.glob("*.jsonl"))
    jsonl_info: List[Dict[str, Any]] = []
    if not jsonl_paths:
        errors.append(f"No LiveCodeBench .jsonl files found in {root}")
    else:
        for jf in jsonl_paths:
            row_count = 0
            try:
                for idx, raw_line in enumerate(jf.read_text(encoding="utf-8").splitlines(), start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        errors.append(f"{jf.name}:{idx}: expected JSON object")
                        break
                    if not any(k in obj for k in ("question_id", "id", "task_id")):
                        warnings.append(f"{jf.name}:{idx}: missing question_id/id/task_id")
                    row_count += 1
            except json.JSONDecodeError as exc:
                errors.append(f"{jf.name}: invalid JSONL ({exc})")
                continue
            if row_count == 0:
                errors.append(f"{jf.name}: contains 0 problem rows")
            jsonl_info.append(
                {
                    "name": jf.name,
                    "path": str(jf),
                    "rows": row_count,
                    "sha256": _sha256_file(jf),
                }
            )

    loader_counts: Dict[str, int] = {}
    if jsonl_paths and not errors:
        for split_name in ("all33", "hardest13", "expanded104"):
            try:
                probs, _ = load_lcb_problems(split=split_name, data_dir=str(root))
                loader_counts[split_name] = len(probs)
            except Exception as exc:
                errors.append(f"load_lcb_problems(split={split_name!r}) failed: {exc}")
        if loader_counts.get("all33", 0) == 0:
            errors.append("load_lcb_problems(split='all33') matched 0 problems")
        if loader_counts.get("hardest13", 0) == 0:
            errors.append("load_lcb_problems(split='hardest13') matched 0 problems")

    return {
        "valid": len(errors) == 0,
        "output_dir": str(root),
        "splits": splits_info,
        "jsonl_files": jsonl_info,
        "loader_counts": loader_counts,
        "errors": errors,
        "warnings": warnings,
    }


def fetch_lcb_data(
    *,
    output_dir: Union[str, Path],
    repo: str = DEFAULT_UPSTREAM_REPO,
    ref: str = DEFAULT_UPSTREAM_REF,
    subdir: str = DEFAULT_UPSTREAM_SUBDIR,
    dry_run: bool = False,
    verify_only: bool = False,
    force: bool = False,
    timeout_s: float = 30.0,
    opener: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Download and verify upstream `jasontitus/dsv41-loop-eval` `bench_data/`."""
    http_open = opener or urllib.request.urlopen
    if dry_run:
        return plan_fetch(output_dir=output_dir, repo=repo, ref=ref, subdir=subdir)

    out = Path(output_dir)
    if verify_only:
        verification = verify_bench_data(out)
        return {
            "dry_run": False,
            "verify_only": True,
            "verification": verification,
        }

    out.mkdir(parents=True, exist_ok=True)
    remote_files, discovery_mode = _discover_remote_files(
        repo=repo,
        ref=ref,
        subdir=subdir,
        timeout_s=timeout_s,
        opener=http_open,
    )

    downloaded: List[Dict[str, Any]] = []
    skipped: List[str] = []
    failed_optional: List[Dict[str, str]] = []

    for item in remote_files:
        name = item["name"]
        url = item["url"]
        dest = out / name
        if dest.is_file() and not force:
            skipped.append(name)
            downloaded.append(
                {
                    "name": name,
                    "url": url,
                    "path": str(dest),
                    "bytes": dest.stat().st_size,
                    "sha256": _sha256_file(dest),
                    "status": "cached",
                }
            )
            continue

        req = _build_request(url)
        try:
            with http_open(req, timeout=timeout_s) as resp:
                data = resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            if discovery_mode == "raw_fallback" and name not in REQUIRED_SPLIT_FILES:
                failed_optional.append({"name": name, "url": url, "error": str(exc)})
                continue
            raise RuntimeError(f"Failed to download {url}: {exc}") from exc

        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        downloaded.append(
            {
                "name": name,
                "url": url,
                "path": str(dest),
                "bytes": len(data),
                "sha256": _sha256_bytes(data),
                "status": "downloaded",
            }
        )

    verification = verify_bench_data(out)
    manifest: Dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo": repo,
        "ref": ref,
        "subdir": subdir,
        "discovery_mode": discovery_mode,
        "files": downloaded,
        "skipped_cached": skipped,
        "failed_optional": failed_optional,
        "verification": verification,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "dry_run": False,
        "verify_only": False,
        "output_dir": str(out),
        "manifest_path": str(manifest_path),
        "discovery_mode": discovery_mode,
        "files": downloaded,
        "verification": verification,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and verify LiveCodeBench bench_data/ from jasontitus/dsv41-loop-eval."
    )
    parser.add_argument(
        "--output-dir",
        default="bench_data",
        help="Target local directory for downloaded bench_data/ files (default: bench_data).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_UPSTREAM_REPO,
        help=f"GitHub repo slug (default: {DEFAULT_UPSTREAM_REPO}).",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_UPSTREAM_REF,
        help=f"Git branch, tag, or commit SHA (default: {DEFAULT_UPSTREAM_REF}).",
    )
    parser.add_argument(
        "--subdir",
        default=DEFAULT_UPSTREAM_SUBDIR,
        help=f"Subdirectory in repo containing bench data (default: {DEFAULT_UPSTREAM_SUBDIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist in --output-dir.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing --output-dir without making any network calls.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned download URLs and verification checks without issuing any network requests.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = fetch_lcb_data(
        output_dir=args.output_dir,
        repo=args.repo,
        ref=args.ref,
        subdir=args.subdir,
        dry_run=bool(args.dry_run),
        verify_only=bool(args.verify_only),
        force=bool(args.force),
        timeout_s=args.timeout,
    )
    print(json.dumps(result, indent=2))
    if not result.get("dry_run"):
        verification = result.get("verification") or {}
        if not verification.get("valid", False):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
