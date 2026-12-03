"""Isolated 4-GPU Modal A/B eval runner for Stock, ``vllm_loop``, and Looped Flare.

Spins up an isolated 4-GPU Modal OpenAI-compatible serving endpoint on demand and
drives ``eval/run_eval.py`` with clean, apples-to-apples flags:
  - ``--base-url``
  - ``--model DeepSeek-V4.1-Flash`` (canonical served model name)
  - ``--profile-name``
  - ``--loop-depth``
  - ``--suite``
  - ``--output-dir``

Preserves ``chat_template_kwargs.enable_thinking`` and enforces Tier 1 budget
caps (<= $300) and VRAM checks before launching any 4-GPU container.

Usage (local dry-run):
  python3 modal/eval_runner.py --profile stock --dry-run
  python3 modal/eval_runner.py --profile vllm_loop --loop-depth 2 --dry-run
  python3 modal/eval_runner.py --profile flare_loop --loop-depth 2 --suite all --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal._sdk import HAS_REAL_MODAL_SDK, is_remote_launch_allowed, modal_sdk
from modal.config import (
    ADAPTER_REPO,
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    CANONICAL_SERVED_MODEL,
    CHAT_TEMPLATE_THINKING_KEY,
    CHECKPOINTS_MOUNT_PATH,
    CHECKPOINTS_VOLUME_NAME,
    DEFAULT_ADAPTER_VARIANT,
    FLARE_IMAGE,
    FLARE_REPO,
    FLARE_REVISION,
    HF_SECRET_NAME,
    HF_TOKEN_ENV_VAR,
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

app = modal_sdk.App("ds41-eval-runner")

eval_vllm_image = (
    modal_sdk.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("vllm>=0.6.6", "httpx>=0.27.0", "openai>=1.55.0")
    .env({"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)

eval_flare_image = modal_sdk.Image.from_registry(FLARE_IMAGE, add_python="3.11")

weights_volume = modal_sdk.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)
checkpoints_volume = modal_sdk.Volume.from_name(CHECKPOINTS_VOLUME_NAME, create_if_missing=True)
hf_secret = modal_sdk.Secret.from_name(HF_SECRET_NAME, required_keys=[HF_TOKEN_ENV_VAR])

VALID_PROFILES: Tuple[str, ...] = ("stock", "vllm_loop", "flare_loop")
VALID_SUITES: Tuple[str, ...] = ("all", "livecodebench", "livecodebench_104", "speed", "regression")


@dataclass(frozen=True)
class EvalRunnerConfig:
    """Configuration for an isolated 4-GPU Modal A/B evaluation run."""

    profile: str = "flare_loop"
    profile_name: Optional[str] = None
    loop_depth: int = 2
    loopcd_omega: float = 0.0
    adapter_variant: str = DEFAULT_ADAPTER_VARIANT
    use_distilled_mtp: bool = False
    suite: str = "all"
    output_dir: str = "results/modal_ab"
    gpu_type: str = "H200"
    num_gpus: int = 4
    port: int = 8000
    max_hours: float = 1.5
    max_steps: int = 104  # Max eval tasks/problems cap
    tier: int = 1
    served_model_name: str = CANONICAL_SERVED_MODEL

    def resolved_profile_name(self) -> str:
        if self.profile_name:
            return self.profile_name
        suffix = f"_t{self.loop_depth}"
        if self.profile == "flare_loop":
            suffix += "_mtpdistill" if self.use_distilled_mtp else "_stockmtp"
        return f"{self.profile}{suffix}"

    def validate(self) -> None:
        if self.profile not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile '{self.profile}'. Valid: {VALID_PROFILES}")
        if self.suite not in VALID_SUITES:
            raise ValueError(f"Unsupported suite '{self.suite}'. Valid: {VALID_SUITES}")
        if self.num_gpus != 4:
            raise ValueError(f"Isolated A/B eval runner requires 4 GPUs (TP4), got {self.num_gpus}")
        if self.loop_depth not in (1, 2, 3):
            raise ValueError(f"loop_depth must be in {{1, 2, 3}}, got {self.loop_depth}")
        if self.profile == "stock" and self.loop_depth != 1:
            raise ValueError("profile='stock' only supports --loop-depth 1.")
        if self.max_hours <= 0.0:
            raise ValueError(f"max_hours must be > 0, got {self.max_hours}")
        if self.served_model_name != CANONICAL_SERVED_MODEL:
            raise ValueError(
                f"Served model name must remain canonical '{CANONICAL_SERVED_MODEL}' for API parity."
            )


def build_server_launch_spec(cfg: EvalRunnerConfig) -> Dict[str, Any]:
    """Build exact server command and env vars for Stock, vllm_loop, or Looped Flare."""
    cfg.validate()
    base_dir = f"{WEIGHTS_MOUNT_PATH}/base/{BASE_MODEL_REVISION}"
    adapter_dir = f"{WEIGHTS_MOUNT_PATH}/adapters/{cfg.adapter_variant}"
    flare_dir = f"{WEIGHTS_MOUNT_PATH}/flare/{FLARE_REVISION}"

    if cfg.profile == "stock":
        return {
            "engine": "flare",
            "image": FLARE_IMAGE,
            "env": {
                "FLARE_MODEL": cfg.served_model_name,
                "FLARE_CONTEXT": "1048576",
                "FLARE_MAX_CONCURRENCY": "32",
                "FLARE_MTP_DRAFT_TOKENS": "7",
                "FLARE_MTP_BUDGET": "128",
                "FLARE_MTP_ALPHA": "0.6",
                "FLARE_SCHEDULER_POLICY": "throughput",
                "FLARE_MEMORY_LIMIT": "-1G",
                "FLARE_PREFIX_CACHE_MEMORY": "112G",
                "FLARE_HOME": flare_dir,
            },
            "command": [
                "flare",
                "run",
                "--model",
                flare_dir,
                "--served-model-name",
                cfg.served_model_name,
                "--host",
                "0.0.0.0",
                "--port",
                str(cfg.port),
                "--mtp-draft-tokens",
                "7",
                "--mtp-alpha",
                "0.6",
                "--scheduler-policy",
                "throughput",
                "--offline",
            ],
            "notes": "Stock Flare baseline (no --prefix-cache-disk, no --lossless-kv-compression).",
        }

    if cfg.profile == "vllm_loop":
        return {
            "engine": "vllm_loop",
            "image": "vllm-loop-cuda12.4",
            "env": {
                "DS41_REPO": BASE_MODEL_REPO,
                "DS41_REVISION": BASE_MODEL_REVISION,
                "DS41_ADAPTER_REPO": ADAPTER_REPO,
                "DS41_LOOP_DEPTH": str(cfg.loop_depth),
                "DS41_LOOPCD_OMEGA": str(cfg.loopcd_omega),
            },
            "command": [
                "vllm",
                "serve",
                base_dir,
                "--served-model-name",
                cfg.served_model_name,
                "--tensor-parallel-size",
                "4",
                "--max-model-len",
                "131072",
                "--enforce-eager",
                "--no-swa-bounded-replay",
                "--loop",
                adapter_dir,
                "--loop-depth",
                str(cfg.loop_depth),
                "--loopcd-omega",
                str(cfg.loopcd_omega),
                "--host",
                "0.0.0.0",
                "--port",
                str(cfg.port),
            ],
            "notes": "Upstream vllm_loop reference (--enforce-eager, --no-swa-bounded-replay).",
        }

    # flare_loop
    mtp_ckpt = f"{CHECKPOINTS_MOUNT_PATH}/mtp_distill/{cfg.adapter_variant}"
    cmd = [
        "flare",
        "run",
        "--model",
        f"{flare_dir}-loop-{cfg.adapter_variant}",
        "--served-model-name",
        cfg.served_model_name,
        "--host",
        "0.0.0.0",
        "--port",
        str(cfg.port),
        "--loop-default-depth",
        str(cfg.loop_depth),
        "--loop-cd-omega",
        str(cfg.loopcd_omega),
        "--mtp-draft-tokens",
        "7",
        "--mtp-alpha",
        "0.6",
        "--scheduler-policy",
        "throughput",
        "--publisher-keys",
        f"{WEIGHTS_MOUNT_PATH}/flare-publisher-local.json",
        "--trust-store",
        f"{WEIGHTS_MOUNT_PATH}/trust.toml",
        "--offline",
    ]
    if cfg.use_distilled_mtp:
        cmd.extend(["--mtp-weights", mtp_ckpt])

    return {
        "engine": "flare_loop",
        "image": "ds41-flare-loop:local",
        "env": {
            "FLARE_MODEL": cfg.served_model_name,
            "FLARE_LOOP_DEFAULT_DEPTH": str(cfg.loop_depth),
            "FLARE_LOOP_CD_OMEGA": str(cfg.loopcd_omega),
            "FLARE_MTP_DRAFT_TOKENS": "7",
            "FLARE_MTP_BUDGET": "128",
            "FLARE_MTP_ALPHA": "0.6",
            "FLARE_SCHEDULER_POLICY": "throughput",
            "FLARE_MEMORY_LIMIT": "-1G",
            "FLARE_PREFIX_CACHE_MEMORY": "112G",
            "FLARE_DISTILLED_MTP": "1" if cfg.use_distilled_mtp else "0",
        },
        "command": cmd,
        "notes": "Native Looped NVIDIA Flare with static CUDA graphs and isolated L24-L35 SWA KV slots.",
    }


def build_eval_harness_command(
    cfg: EvalRunnerConfig,
    *,
    base_url: str,
) -> List[str]:
    """Build the exact ``eval/run_eval.py`` CLI command aligned with ``eval-harness``."""
    return [
        "python3",
        "eval/run_eval.py",
        "--base-url",
        base_url.rstrip("/"),
        "--model",
        cfg.served_model_name,
        "--profile-name",
        cfg.resolved_profile_name(),
        "--loop-depth",
        str(cfg.loop_depth),
        "--suite",
        cfg.suite,
        "--output-dir",
        cfg.output_dir,
    ]


def build_openai_compatibility_probe(cfg: EvalRunnerConfig) -> Dict[str, Any]:
    """Return canonical OpenAI-compatible request payload checking ``enable_thinking``."""
    return {
        "model": cfg.served_model_name,
        "messages": [{"role": "user", "content": "Return the integer 42."}],
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": 64,
        "chat_template_kwargs": {CHAT_TEMPLATE_THINKING_KEY: cfg.loop_depth > 1},
        "extra_body": {"loop_depth": cfg.loop_depth},
    }


def estimate_eval_cost_and_vram(
    cfg: EvalRunnerConfig,
    *,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
) -> Tuple[CostEstimate, VRAMBudget]:
    """Estimate 4-GPU Modal A/B evaluation cost and per-GPU VRAM footprint."""
    cfg.validate()
    estimate = estimate_job_cost(
        job_name=f"eval_runner_{cfg.resolved_profile_name()}",
        tier=cfg.tier,
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        wall_hours=cfg.max_hours,
        prior_tier_spend_usd=prior_tier_spend_usd,
        max_budget_usd=max_budget_usd,
    )
    vram = estimate_vram_budget(
        workload="eval_4gpu",
        gpu_type=cfg.gpu_type,
        num_gpus=cfg.num_gpus,
        max_loop_depth=cfg.loop_depth,
        weights_dtype="fp8",
    )
    return estimate, vram


@app.function(
    image=eval_vllm_image,
    gpu="H200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM (188.8 GiB Engram tables + 112 GiB prefix cache + headroom)
    timeout=4 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def run_vllm_eval_endpoint_remote(
    server_spec: Dict[str, Any],
    eval_cmd: List[str],
    max_steps: int = 104,
) -> Dict[str, Any]:
    """Spin up an isolated 4-GPU Modal vLLM/vllm_loop server, run ``eval/run_eval.py``, and tear down."""
    raise NotImplementedError(
        "Live 4-GPU Modal vLLM A/B launch requires Gate 1 owner confirmation and staged volumes "
        f"(engine={server_spec['engine']}, max_steps={max_steps}, cmd={' '.join(eval_cmd)})."
    )


@app.function(
    image=eval_flare_image,
    gpu="H200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM (188.8 GiB Engram tables + 112 GiB prefix cache + headroom)
    timeout=4 * 3600,
    volumes={
        WEIGHTS_MOUNT_PATH: weights_volume,
        CHECKPOINTS_MOUNT_PATH: checkpoints_volume,
    },
    secrets=[hf_secret],
)
def run_flare_eval_endpoint_remote(
    server_spec: Dict[str, Any],
    eval_cmd: List[str],
    max_steps: int = 104,
) -> Dict[str, Any]:
    """Spin up an isolated 4-GPU Modal NVIDIA Flare server (stock or looped), run ``eval/run_eval.py``, and tear down."""
    raise NotImplementedError(
        "Live 4-GPU Modal Flare A/B launch requires Gate 1 owner confirmation and staged volumes "
        f"(engine={server_spec['engine']}, max_steps={max_steps}, cmd={' '.join(eval_cmd)})."
    )


def select_remote_eval_entrypoint(server_spec: Dict[str, Any]) -> Tuple[str, Any, Any]:
    """Dispatch to the engine-appropriate Modal container image & remote function."""
    engine = server_spec.get("engine")
    if engine in ("flare", "flare_loop"):
        return ("run_flare_eval_endpoint_remote", run_flare_eval_endpoint_remote, eval_flare_image)
    if engine == "vllm_loop":
        return ("run_vllm_eval_endpoint_remote", run_vllm_eval_endpoint_remote, eval_vllm_image)
    raise ValueError(f"Unsupported eval server engine '{engine}'")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated 4-GPU Modal A/B runner for Stock, vllm_loop, and Looped Flare endpoints."
    )
    parser.add_argument("--profile", default="flare_loop", choices=VALID_PROFILES)
    parser.add_argument("--profile-name", default=None, help="Override label passed to eval/run_eval.py.")
    parser.add_argument("--loop-depth", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--loopcd-omega", type=float, default=0.0)
    parser.add_argument("--adapter-variant", default=DEFAULT_ADAPTER_VARIANT)
    parser.add_argument("--use-distilled-mtp", action="store_true")
    parser.add_argument("--suite", default="all", choices=VALID_SUITES)
    parser.add_argument("--output-dir", default="results/modal_ab")
    parser.add_argument("--gpu", default="H200", choices=("H200", "B200"))
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=104, help="Max eval problems / tasks cap.")
    parser.add_argument("--prior-tier-spend-usd", type=float, default=0.0)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps}")
    # Auto-set loop_depth=1 for stock if user did not explicitly override
    loop_depth = 1 if (args.profile == "stock" and "--loop-depth" not in (argv or sys.argv[1:])) else args.loop_depth

    cfg = EvalRunnerConfig(
        profile=args.profile,
        profile_name=args.profile_name,
        loop_depth=loop_depth,
        loopcd_omega=args.loopcd_omega,
        adapter_variant=args.adapter_variant,
        use_distilled_mtp=args.use_distilled_mtp,
        suite=args.suite,
        output_dir=args.output_dir,
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
    )
    estimate, vram = estimate_eval_cost_and_vram(
        cfg,
        prior_tier_spend_usd=args.prior_tier_spend_usd,
        max_budget_usd=args.max_budget_usd,
    )
    enforce_budget_guardrails(estimate, dry_run=args.dry_run)
    enforce_vram_budget(vram)

    server_spec = build_server_launch_spec(cfg)
    remote_name, remote_fn, _ = select_remote_eval_entrypoint(server_spec)
    endpoint_url = f"http://127.0.0.1:{cfg.port}/v1"
    eval_cmd = build_eval_harness_command(cfg, base_url=endpoint_url)
    probe = build_openai_compatibility_probe(cfg)

    payload = {
        "app": app.name,
        "profile": cfg.profile,
        "profile_name": cfg.resolved_profile_name(),
        "remote_entrypoint": remote_name,
        "dry_run": args.dry_run,
        "config": asdict(cfg),
        "server_spec": server_spec,
        "eval_command": eval_cmd,
        "openai_probe": probe,
        "cost_estimate": estimate.to_dict(),
        "vram_budget": vram.to_dict(),
    }
    assert_no_secrets(payload, context="eval_runner_plan")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_preflight_banner(estimate, vram, dry_run=args.dry_run, max_steps=cfg.max_steps))
        print(f"  Profile           : {cfg.resolved_profile_name()} (engine={server_spec['engine']}, fn={remote_name})")
        print(f"  Served Model      : {cfg.served_model_name} (chat_template_kwargs.{CHAT_TEMPLATE_THINKING_KEY})")
        print(f"  Server Command    : {' '.join(server_spec['command'])}")
        print(f"  Eval Command      : {' '.join(eval_cmd)}")

    if args.dry_run:
        return 0

    if not is_remote_launch_allowed():
        raise RuntimeError(
            "Refusing live Modal launch: set DS41_ALLOW_PAID_MODAL=1 after Gate 1 owner "
            f"confirmation and run via Modal CLI (real_sdk={HAS_REAL_MODAL_SDK})."
        )

    res = remote_fn.remote(server_spec, eval_cmd, max_steps=cfg.max_steps)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
