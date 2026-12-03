"""Cost estimator, VRAM budget verifier, and hard tier-cap guardrails for Modal jobs.

Modal GPU pricing is based on per-second serverless billing rates converted to
hourly equivalents (H200 SXM 141 GB and B200 SXM 180 GB), plus explicit CPU/RAM
container overhead so pre-launch estimates are conservative rather than optimistic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

from .config import (
    DS41_ARCH,
    TIER1_MAX_USD,
    TIER2_MAX_USD,
    TIER_CAPS_USD,
    ModelArchitecture,
)


class BudgetExceededError(RuntimeError):
    """Raised when estimated or cumulative Modal spend exceeds the allowed budget."""


class TierApprovalError(PermissionError):
    """Raised when a Tier 2+ job is requested without explicit owner gate approval."""


class VRAMBudgetError(MemoryError):
    """Raised when estimated peak VRAM per GPU exceeds the target GPU memory ceiling."""


@dataclass(frozen=True)
class GPUSpec:
    """Hardware & Modal pricing profile for a supported GPU SKU."""

    name: str
    modal_gpu_id: str
    vram_gb: float
    hourly_gpu_usd: float
    hourly_overhead_usd: float  # Container vCPU + host RAM co-billed per GPU slot
    fp8_tflops: float
    memory_bandwidth_tb_s: float

    @property
    def effective_hourly_usd(self) -> float:
        return round(self.hourly_gpu_usd + self.hourly_overhead_usd, 4)


# Conservative Modal on-demand rates (per-second billing expressed per hour):
# - H200 SXM (141 GB): ~$4.54/hr GPU + $0.25/hr CPU/RAM overhead = $4.79/hr
# - B200 SXM (180 GB): ~$6.25/hr GPU + $0.30/hr CPU/RAM overhead = $6.55/hr
# - CPU-only staging node (16 vCPU, 64 GiB RAM): ~$0.95/hr total
GPU_SPECS: Dict[str, GPUSpec] = {
    "H200": GPUSpec(
        name="H200",
        modal_gpu_id="H200",
        vram_gb=141.0,
        hourly_gpu_usd=4.54,
        hourly_overhead_usd=0.25,
        fp8_tflops=1979.0,
        memory_bandwidth_tb_s=4.8,
    ),
    "B200": GPUSpec(
        name="B200",
        modal_gpu_id="B200",
        vram_gb=180.0,
        hourly_gpu_usd=6.25,
        hourly_overhead_usd=0.30,
        fp8_tflops=4500.0,
        memory_bandwidth_tb_s=8.0,
    ),
}

CPU_STAGING_HOURLY_USD: float = 0.95
VOLUME_STORAGE_USD_PER_GB_MONTH: float = 0.15
DEFAULT_VRAM_SAFETY_UTILIZATION: float = 0.92


@dataclass(frozen=True)
class CostEstimate:
    """Itemized Modal job cost estimate with tier cap accounting."""

    job_name: str
    tier: int
    gpu_type: str
    num_gpus: int
    wall_hours: float
    gpu_hours: float
    compute_usd: float
    overhead_usd: float
    storage_usd: float
    total_usd: float
    prior_tier_spend_usd: float
    cumulative_tier_usd: float
    tier_cap_usd: float
    effective_cap_usd: float

    @property
    def within_budget(self) -> bool:
        return self.total_usd <= self.effective_cap_usd and self.cumulative_tier_usd <= self.tier_cap_usd

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["within_budget"] = self.within_budget
        return data


@dataclass(frozen=True)
class VRAMBudget:
    """Per-GPU VRAM breakdown for a training, precompute, distillation, or eval workload."""

    workload: str
    gpu_type: str
    num_gpus: int
    gpu_vram_gb: float
    weights_per_gpu_gb: float
    adapter_and_opt_per_gpu_gb: float
    activations_and_kv_per_gpu_gb: float
    workspace_per_gpu_gb: float
    peak_vram_per_gpu_gb: float
    safety_limit_gb: float
    notes: str = ""

    @property
    def fits(self) -> bool:
        return self.peak_vram_per_gpu_gb <= self.safety_limit_gb

    @property
    def headroom_gb(self) -> float:
        return round(self.gpu_vram_gb - self.peak_vram_per_gpu_gb, 2)

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["fits"] = self.fits
        data["headroom_gb"] = self.headroom_gb
        return data


def get_gpu_spec(gpu_type: str) -> GPUSpec:
    key = gpu_type.strip().upper()
    if key not in GPU_SPECS:
        raise ValueError(f"Unsupported GPU type '{gpu_type}'. Supported: {sorted(GPU_SPECS.keys())}")
    return GPU_SPECS[key]


def estimate_job_cost(
    *,
    job_name: str,
    tier: int,
    gpu_type: str,
    num_gpus: int,
    wall_hours: float,
    prior_tier_spend_usd: float = 0.0,
    max_budget_usd: Optional[float] = None,
    storage_gb: float = 0.0,
    storage_days: float = 30.0,
) -> CostEstimate:
    """Estimate GPU-hours and USD cost for a Modal workload."""
    if tier not in TIER_CAPS_USD:
        raise ValueError(f"Invalid tier {tier}. Expected one of {sorted(TIER_CAPS_USD.keys())}.")
    if num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0, got {num_gpus}")
    if wall_hours < 0:
        raise ValueError(f"wall_hours must be >= 0, got {wall_hours}")
    if prior_tier_spend_usd < 0:
        raise ValueError(f"prior_tier_spend_usd must be >= 0, got {prior_tier_spend_usd}")

    tier_cap = TIER_CAPS_USD[tier]
    if max_budget_usd is not None:
        if max_budget_usd <= 0:
            raise ValueError(f"max_budget_usd must be > 0, got {max_budget_usd}")
        if max_budget_usd > tier_cap:
            raise BudgetExceededError(
                f"Requested --max-budget-usd (${max_budget_usd:.2f}) exceeds hard Tier {tier} "
                f"cap (${tier_cap:.2f})."
            )
        effective_cap = max_budget_usd
    else:
        effective_cap = tier_cap

    if num_gpus == 0:
        gpu_label = "CPU"
        gpu_hours = 0.0
        compute_usd = round(wall_hours * CPU_STAGING_HOURLY_USD, 2)
        overhead_usd = 0.0
    else:
        spec = get_gpu_spec(gpu_type)
        gpu_label = spec.name
        gpu_hours = round(num_gpus * wall_hours, 3)
        compute_usd = round(gpu_hours * spec.hourly_gpu_usd, 2)
        overhead_usd = round(gpu_hours * spec.hourly_overhead_usd, 2)

    storage_usd = round(storage_gb * VOLUME_STORAGE_USD_PER_GB_MONTH * (storage_days / 30.0), 2)
    total_usd = round(compute_usd + overhead_usd + storage_usd, 2)
    cumulative = round(prior_tier_spend_usd + total_usd, 2)

    return CostEstimate(
        job_name=job_name,
        tier=tier,
        gpu_type=gpu_label,
        num_gpus=num_gpus,
        wall_hours=round(wall_hours, 3),
        gpu_hours=gpu_hours,
        compute_usd=compute_usd,
        overhead_usd=overhead_usd,
        storage_usd=storage_usd,
        total_usd=total_usd,
        prior_tier_spend_usd=round(prior_tier_spend_usd, 2),
        cumulative_tier_usd=cumulative,
        tier_cap_usd=tier_cap,
        effective_cap_usd=effective_cap,
    )


def enforce_budget_guardrails(
    estimate: CostEstimate,
    *,
    tier2_approved: bool = False,
    dry_run: bool = True,
) -> None:
    """Enforce hard tier-cap and Tier 2 gate-approval guardrails.

    Budget caps are ALWAYS enforced (even in ``--dry-run`` mode) so invalid
    oversized launch configs fail immediately. Tier 2 gate approval is required
    whenever launching a non-dry-run Tier 2 job (or any Tier >= 2 job).
    """
    if estimate.tier >= 2 and not dry_run and not tier2_approved:
        raise TierApprovalError(
            f"Refusing to launch Tier {estimate.tier} job '{estimate.job_name}' without "
            "--tier2-approved. Gate 1 must pass and owner must explicitly approve Tier 2 spend."
        )
    if estimate.total_usd > estimate.effective_cap_usd:
        raise BudgetExceededError(
            f"Job '{estimate.job_name}' estimated spend ${estimate.total_usd:.2f} exceeds "
            f"allowed budget cap ${estimate.effective_cap_usd:.2f} (Tier {estimate.tier} hard cap: "
            f"${estimate.tier_cap_usd:.2f}). Reduce --max-steps, wall hours, or GPU count."
        )
    if estimate.cumulative_tier_usd > estimate.tier_cap_usd:
        raise BudgetExceededError(
            f"Job '{estimate.job_name}' cumulative Tier {estimate.tier} spend "
            f"${estimate.cumulative_tier_usd:.2f} (prior ${estimate.prior_tier_spend_usd:.2f} + "
            f"job ${estimate.total_usd:.2f}) exceeds hard Tier {estimate.tier} cap "
            f"${estimate.tier_cap_usd:.2f}."
        )


def estimate_vram_budget(
    *,
    workload: str,
    gpu_type: str,
    num_gpus: int,
    arch: ModelArchitecture = DS41_ARCH,
    adapter_params_m: float = 0.0,
    seq_len: int = 8192,
    micro_batch_size: int = 1,
    max_loop_depth: int = 2,
    layers_per_stream_chunk: int = 4,
    gradient_checkpointing: bool = True,
    weights_dtype: str = "fp8",
    safety_utilization: float = DEFAULT_VRAM_SAFETY_UTILIZATION,
) -> VRAMBudget:
    """Compute realistic per-GPU VRAM footprint and verify against hardware capacity.

    Supported workloads:
    - ``l20_precompute``: 1× H200 layer-streamed L0–L20 encoder pass (4 layers resident at once).
    - ``mtp_distill_train``: 1× H200 DSpark K=7 MTP draft head training on cached L39 states.
    - ``mtp_teacher_extract``: 4× H200 looped R5-A@300 L39 top-k logit extraction.
    - ``sft_tier2``: 4×–8× H200 FSDP over consumer layers L21–L39 + 300M–600M adapter.
    - ``rlvr_tier2``: 4×–8× H200 FSDP/GRPO over consumer layers L21–L39 + rollout KV buffers.
    - ``eval_4gpu``: 4× H200 / 4× B200 full 552B model serving (Stock / vllm_loop / Looped Flare).
    """
    spec = get_gpu_spec(gpu_type)
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1 for GPU VRAM estimation, got {num_gpus}")
    dtype_bytes = arch.fp8_bytes_per_param if weights_dtype.lower() == "fp8" else arch.bf16_bytes_per_param
    scale = dtype_bytes / arch.fp8_bytes_per_param

    if workload == "l20_precompute":
        # Full L0–L20 is ~290 GB FP8, so 1× H200 streams `layers_per_stream_chunk` layers at a time.
        resident_layers = min(layers_per_stream_chunk, arch.num_encoder_layers)
        weights_gb = (resident_layers * arch.fp8_layer_gb * scale) / num_gpus
        adapter_opt_gb = 0.0
        # Embeddings + input/output L20 4-stream BF16 buffers + attention KV for chunked prefill
        act_kv_gb = (micro_batch_size * seq_len * arch.l20_state_bytes_per_token * 3) / (1024**3) + 12.0
        workspace_gb = 6.0
        notes = (
            f"Layer-streamed L0-L20 ({resident_layers}/{arch.num_encoder_layers} layers resident "
            f"in {weights_dtype.upper()} per pass; host RAM holds prefetched shards)."
        )
    elif workload == "mtp_distill_train":
        # Draft head (~1.2B params in BF16 = 2.4 GB) + AdamW FP32 states (~14.4 GB) + cached L39 logits
        mtp_params_m = adapter_params_m if adapter_params_m > 0 else 1200.0
        weights_gb = (mtp_params_m * 1e6 * 2.0) / (1024**3) / num_gpus
        # Master FP32 weights + grad + m + v = 16 bytes/param
        adapter_opt_gb = (mtp_params_m * 1e6 * 16.0) / (1024**3) / num_gpus
        # Cached L39 hidden states + top-k (K=128) teacher logits + K=7 horizon activations
        act_kv_gb = 10.0 + micro_batch_size * (seq_len / 4096.0) * 4.5
        workspace_gb = 4.0
        notes = "Phase B: Trains DSpark K=7 draft head directly on cached looped L39 hidden states & top-K logits."
    elif workload == "mtp_teacher_extract":
        # Consumer layers L21-L39 (262 GB FP8) reading precomputed L20 states, no optimizer states
        weights_gb = (arch.fp8_consumer_weights_gb * scale) / num_gpus
        adapter_opt_gb = 0.5  # R5-A@300 35.4M BF16 adapter (~71 MB) + buffers
        act_kv_gb = 12.0 + micro_batch_size * (seq_len / 4096.0) * 3.0 * max_loop_depth
        workspace_gb = 6.0
        notes = "Phase A: Reads precomputed L0-L20 states and extracts looped R5-A@300 L39 top-K teacher logits."
    elif workload == "sft_tier1":
        # Tier 1 custom looped SFT pilot over L21-L39 (1x, 2x, or 4x H200/B200).
        # Real DeepSeek-V4.1-Flash-1017 consumer layers (L21-L39) store MoE routed experts in
        # MXFP4 (0.5 B/param) and dense/attention in FP8 (1.0 B/param), with zero Engram tables
        # (Engram resides in L1 & L14 only), totaling ~145 GB compressed across 19 consumer layers.
        # On 1x H200, consumer blocks stream from host RAM (<=8 layers resident = ~61 GB).
        if num_gpus == 1:
            resident_layers = min(max(4, layers_per_stream_chunk * 2), arch.num_consumer_layers)
            weights_gb = (resident_layers * 7.6) * scale
            mode_desc = f"CPU-offloaded/streamed ({resident_layers}/{arch.num_consumer_layers} consumer layers resident)"
        else:
            consumer_compressed_gb = 145.0 * scale
            weights_gb = consumer_compressed_gb / num_gpus
            mode_desc = f"quantized-resident MXFP4+FP8 L21-L39 (~145 GB across {num_gpus} GPUs)"
        params_m = adapter_params_m if adapter_params_m > 0 else 36.0
        adapter_opt_gb = ((params_m * 1e6 * 18.0) / (1024**3)) / num_gpus + (
            (params_m * 1e6 * 2.0) / (1024**3)
        )
        ckpt_factor = 1.0 if gradient_checkpointing else 2.4
        act_kv_gb = (8.0 + micro_batch_size * (seq_len / 4096.0) * 4.5 * max_loop_depth) * ckpt_factor
        workspace_gb = 6.0
        notes = (
            f"Tier 1 custom looped SFT pilot: {mode_desc}, "
            f"{params_m:.1f}M trainable adapter params, T_max={max_loop_depth}, "
            f"grad_ckpt={gradient_checkpointing}."
        )
    elif workload == "sft_tier2":
        # Consumer layers L21-L39 sharded via FSDP across 4x-8x H200
        weights_gb = (arch.fp8_consumer_weights_gb * scale) / num_gpus
        # Trainable adapter (300M-600M): BF16 params + FP32 master + grads + Adam m/v = 18 B/param sharded
        params_m = adapter_params_m if adapter_params_m > 0 else 450.0
        adapter_opt_gb = ((params_m * 1e6 * 18.0) / (1024**3)) / num_gpus + (
            (params_m * 1e6 * 2.0) / (1024**3)  # unsharded forward gather buffer
        )
        ckpt_factor = 1.0 if gradient_checkpointing else 2.6
        act_kv_gb = (
            (10.0 + micro_batch_size * (seq_len / 8192.0) * 6.5 * max_loop_depth) * ckpt_factor
        )
        workspace_gb = 7.0
        notes = (
            f"FSDP over L21-L39 ({weights_dtype.upper()}) consuming cached L20 states; "
            f"{params_m:.0f}M trainable adapter params, T_max={max_loop_depth}, "
            f"grad_ckpt={gradient_checkpointing}."
        )
    elif workload == "rlvr_tier2":
        # Consumer layers L21-L39 + actor/ref logprob buffers + GRPO group rollouts
        weights_gb = (arch.fp8_consumer_weights_gb * scale) / num_gpus
        params_m = adapter_params_m if adapter_params_m > 0 else 450.0
        adapter_opt_gb = ((params_m * 1e6 * 18.0) / (1024**3)) / num_gpus + (
            (params_m * 1e6 * 4.0) / (1024**3)  # actor + frozen SFT ref adapter weights
        )
        ckpt_factor = 1.0 if gradient_checkpointing else 2.4
        act_kv_gb = (
            (14.0 + micro_batch_size * (seq_len / 8192.0) * 7.5 * max_loop_depth) * ckpt_factor
        )
        workspace_gb = 8.0
        notes = (
            f"GRPO/DAPO over L21-L39 ({weights_dtype.upper()}) with actor+ref adapter, "
            f"T_max={max_loop_depth}, grad_ckpt={gradient_checkpointing}."
        )
    elif workload == "eval_4gpu":
        # Per CONTEXT.md: 496.7 GiB Flare package includes ~188.8 GiB host-RAM-resident Engram
        # tables, leaving ~308 GiB GPU-resident FP8 weights (~77 GiB/GPU on TP4).
        # Full BF16 without Engram offload would be ~1,104 GB (intentionally exceeds 4x H200/B200).
        gpu_resident_weights_gb = 308.0 if weights_dtype.lower() == "fp8" else arch.total_params_b * 2.0
        weights_gb = gpu_resident_weights_gb / num_gpus
        adapter_opt_gb = 0.6  # R5-A@300 (~71 MB) or Tier 2 adapter
        # Reserve generous GPU KV pool + isolated L24-L35 128-token SWA slots across T passes
        swa_extra_gb = 0.4 * max_loop_depth
        act_kv_gb = 14.0 + swa_extra_gb
        workspace_gb = 5.0
        notes = (
            f"TP{num_gpus} serving of 552B model ({weights_dtype.upper()}, ~308 GiB GPU-resident "
            f"+ ~188.8 GiB host-RAM Engram tables) with T={max_loop_depth} isolated L24-L35 SWA KV slots."
        )
    else:
        raise ValueError(f"Unknown workload '{workload}'.")

    peak = round(weights_gb + adapter_opt_gb + act_kv_gb + workspace_gb, 2)
    safety_limit = round(spec.vram_gb * safety_utilization, 2)

    return VRAMBudget(
        workload=workload,
        gpu_type=spec.name,
        num_gpus=num_gpus,
        gpu_vram_gb=spec.vram_gb,
        weights_per_gpu_gb=round(weights_gb, 2),
        adapter_and_opt_per_gpu_gb=round(adapter_opt_gb, 2),
        activations_and_kv_per_gpu_gb=round(act_kv_gb, 2),
        workspace_per_gpu_gb=round(workspace_gb, 2),
        peak_vram_per_gpu_gb=peak,
        safety_limit_gb=safety_limit,
        notes=notes,
    )


def enforce_vram_budget(budget: VRAMBudget) -> None:
    """Raise ``VRAMBudgetError`` if the estimated per-GPU peak exceeds safety margin."""
    if not budget.fits:
        raise VRAMBudgetError(
            f"VRAM budget exceeded for '{budget.workload}' on {budget.num_gpus}x {budget.gpu_type}: "
            f"peak {budget.peak_vram_per_gpu_gb:.2f} GB/GPU > safety limit "
            f"{budget.safety_limit_gb:.2f} GB/GPU (hardware {budget.gpu_vram_gb:.1f} GB). "
            f"Breakdown: weights={budget.weights_per_gpu_gb}GB, opt={budget.adapter_and_opt_per_gpu_gb}GB, "
            f"act/kv={budget.activations_and_kv_per_gpu_gb}GB, ws={budget.workspace_per_gpu_gb}GB."
        )


def format_preflight_banner(
    estimate: CostEstimate,
    vram: Optional[VRAMBudget] = None,
    *,
    dry_run: bool = True,
    max_steps: Optional[int] = None,
) -> str:
    """Format a human-readable pre-launch cost and VRAM summary banner."""
    mode = "DRY-RUN (NO CLOUD SPEND)" if dry_run else "LIVE MODAL LAUNCH"
    lines = [
        "=" * 74,
        f"Modal Job Preflight: {estimate.job_name} [{mode}]",
        "-" * 74,
        f"  Tier              : Tier {estimate.tier} (Hard cap: ${estimate.tier_cap_usd:,.2f})",
        f"  Compute           : {estimate.num_gpus}x {estimate.gpu_type} for ~{estimate.wall_hours:.2f} wall-hrs ({estimate.gpu_hours:.2f} GPU-hrs)",
        f"  Estimated Spend   : ${estimate.total_usd:,.2f} (compute=${estimate.compute_usd:,.2f}, overhead=${estimate.overhead_usd:,.2f}, storage=${estimate.storage_usd:,.2f})",
        f"  Cumulative Tier   : ${estimate.cumulative_tier_usd:,.2f} / ${estimate.tier_cap_usd:,.2f} (effective cap: ${estimate.effective_cap_usd:,.2f})",
    ]
    if max_steps is not None:
        lines.append(f"  Max Steps         : {max_steps}")
    if vram is not None:
        status = "OK" if vram.fits else "OOM RISK"
        lines.extend(
            [
                f"  VRAM / GPU ({status}) : {vram.peak_vram_per_gpu_gb:.2f} / {vram.gpu_vram_gb:.1f} GB "
                f"(safety limit {vram.safety_limit_gb:.1f} GB, headroom {vram.headroom_gb:.2f} GB)",
                f"    Breakdown       : weights={vram.weights_per_gpu_gb:.2f}GB, "
                f"adapter+opt={vram.adapter_and_opt_per_gpu_gb:.2f}GB, "
                f"act+kv={vram.activations_and_kv_per_gpu_gb:.2f}GB, "
                f"workspace={vram.workspace_per_gpu_gb:.2f}GB",
            ]
        )
        if vram.notes:
            lines.append(f"    Notes           : {vram.notes}")
    lines.append("=" * 74)
    return "\n".join(lines)


def build_tier_cost_summary() -> Dict[str, object]:
    """Return canonical Tier 1 & Tier 2 cost table aligned with PLAN.md."""
    tier1_jobs = [
        estimate_job_cost(
            job_name="volume_stage (base+adapter)",
            tier=1,
            gpu_type="H200",
            num_gpus=0,
            wall_hours=1.5,
            storage_gb=650.0,
            storage_days=7.0,
        ),
        estimate_job_cost(
            job_name="precompute_l20 (5k-10k mixed replay)",
            tier=1,
            gpu_type="H200",
            num_gpus=1,
            wall_hours=12.0,
            storage_gb=400.0,
            storage_days=7.0,
        ),
        estimate_job_cost(
            job_name="distill_mtp (Phase A 4x H200 1h + Phase B 1x H200 12h)",
            tier=1,
            gpu_type="H200",
            num_gpus=1,
            wall_hours=16.0,  # 4.0 GPU-hrs Phase A + 12.0 GPU-hrs Phase B
        ),
        estimate_job_cost(
            job_name="eval_runner (4x B200 A/B stock vs vllm_loop vs flare)",
            tier=1,
            gpu_type="B200",
            num_gpus=4,
            wall_hours=3.0,
        ),
    ]
    tier1_total = round(sum(j.total_usd for j in tier1_jobs), 2)

    tier2_jobs = [
        estimate_job_cost(
            job_name="precompute_l20_tier2 (30k-60k traces)",
            tier=2,
            gpu_type="H200",
            num_gpus=2,
            wall_hours=18.0,
            storage_gb=1200.0,
            storage_days=14.0,
        ),
        estimate_job_cost(
            job_name="train_sft (4x H200, 3500 steps, 450M adapter)",
            tier=2,
            gpu_type="H200",
            num_gpus=4,
            wall_hours=18.0,
        ),
        estimate_job_cost(
            job_name="train_rlvr (8x H200, GRPO/DAPO length-efficiency)",
            tier=2,
            gpu_type="H200",
            num_gpus=8,
            wall_hours=30.0,
        ),
        estimate_job_cost(
            job_name="distill_mtp_post_rlvr (final K=7 MTP head)",
            tier=2,
            gpu_type="H200",
            num_gpus=2,
            wall_hours=14.0,
        ),
    ]
    tier2_total = round(sum(j.total_usd for j in tier2_jobs), 2)

    return {
        "tier1": {
            "cap_usd": TIER1_MAX_USD,
            "estimated_total_usd": tier1_total,
            "within_cap": tier1_total <= TIER1_MAX_USD,
            "jobs": [j.to_dict() for j in tier1_jobs],
        },
        "tier2": {
            "cap_usd": TIER2_MAX_USD,
            "estimated_total_usd": tier2_total,
            "within_cap": tier2_total <= TIER2_MAX_USD,
            "jobs": [j.to_dict() for j in tier2_jobs],
        },
    }
