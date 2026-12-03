"""Shared configuration, HF pins, architecture constants, and guardrails for Modal jobs.

All values align with ``CONTEXT.md`` and ``PLAN.md`` for
``deepseek-ai/DeepSeek-V4.1-Flash-1017`` and ``sliderforthewin/Looped-DeepSeek-V4.1-Flash``.
Never store real tokens, keys, or secrets in this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

# ---------------------------------------------------------------------------
# Hard Tier Budget Caps (USD) — Non-Negotiable Guardrails
# ---------------------------------------------------------------------------
TIER1_MAX_USD: float = 300.0
TIER2_MAX_USD: float = 2500.0
TIER3_REFERENCE_CAP_USD: float = 5000.0

TIER_CAPS_USD: Dict[int, float] = {
    1: TIER1_MAX_USD,
    2: TIER2_MAX_USD,
    3: TIER3_REFERENCE_CAP_USD,
}

# ---------------------------------------------------------------------------
# Exact HuggingFace & Runtime Pins (from CONTEXT.md)
# ---------------------------------------------------------------------------
BASE_MODEL_REPO: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BASE_MODEL_REVISION: str = "1bae0e1088993b9b82de08f59de5be5a34e42170"

ADAPTER_REPO: str = "sliderforthewin/Looped-DeepSeek-V4.1-Flash"
DEFAULT_ADAPTER_VARIANT: str = "R5-A@300"
KNOWN_ADAPTER_VARIANTS: Tuple[str, ...] = ("R5-A@300", "R5-A@250", "R4-B'@200")
# Verified upstream HF repository layout for sliderforthewin/Looped-DeepSeek-V4.1-Flash:
# - Repo root hosts R5-A@300 (r5a-000300) directly: loop.json, entry.safetensors, core/, coda/
# - Alternate checkpoints live under checkpoints/<name>/ (e.g. checkpoints/r5a-000250/)
ADAPTER_VARIANT_SUBPATHS: Dict[str, str] = {
    "R5-A@300": "",
    "R5-A@250": "checkpoints/r5a-000250",
    "R4-B'@200": "checkpoints/r4b-000200",
}

# Verified vLLM / vllm_loop cloud serving pins for DeepSeek-V4.1-Flash-1017
# (deepseek_v41 architecture landed in vLLM >= 0.31.0; vllm_loop requires >= 0.34.0)
VLLM_MIN_VERSION: str = "0.34.0"
VLLM_CUDA_BASE_IMAGE: str = "nvidia/cuda:12.9.0-devel-ubuntu22.04"
TRAINING_CUDA_BASE_IMAGE: str = "nvidia/cuda:12.8.0-devel-ubuntu22.04"
VLLM_LOOP_GIT_REPO: str = "https://github.com/jasontitus/mlx-stq-trainer.git"
VLLM_LOOP_EVAL_GIT_REPO: str = "https://github.com/jasontitus/dsv41-loop-eval.git"
VLLM_LOOP_PLUGIN_NAME: str = "dsv41_loop"

FLARE_REPO: str = "local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE"
FLARE_REVISION: str = "1a828e726b79adef9a686afd66a588567e20d96c"
FLARE_IMAGE: str = (
    "ghcr.io/local-inference-lab/flare@sha256:"
    "d3ae301eb499dfbf5c143aa2447d59c388a4e3bfe1b5f6a9977efc1c205729db"
)
VLLM_ROLLBACK_IMAGE: str = (
    "sha256:82026313c47ce64d7c803dc09b2eaf4e9e13c611f5fb53ba78cf36018d5fc000"
)

CANONICAL_SERVED_MODEL: str = "DeepSeek-V4.1-Flash"
CHAT_TEMPLATE_THINKING_KEY: str = "enable_thinking"

# ---------------------------------------------------------------------------
# Modal Volumes & Secrets (Names only — NEVER commit secret values)
# ---------------------------------------------------------------------------
WEIGHTS_VOLUME_NAME: str = "dsv41-weights"
WEIGHTS_MOUNT_PATH: str = "/vol/weights"

L20_CACHE_VOLUME_NAME: str = "dsv41-l20-cache"
L20_CACHE_MOUNT_PATH: str = "/vol/l20-cache"

CHECKPOINTS_VOLUME_NAME: str = "dsv41-checkpoints"
CHECKPOINTS_MOUNT_PATH: str = "/vol/checkpoints"

RESULTS_VOLUME_NAME: str = "dsv41-eval-results"
RESULTS_MOUNT_PATH: str = "/vol/results"

HF_SECRET_NAME: str = "hf-token"
HF_TOKEN_ENV_VAR: str = "HF_TOKEN"

# ---------------------------------------------------------------------------
# Model Architecture Constants (DeepSeek-V4.1-Flash-1017)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelArchitecture:
    """Exact architectural parameters of DeepSeek-V4.1-Flash-1017."""

    total_params_b: float = 552.0
    active_params_prefill_b: float = 8.0
    active_params_decode_b: float = 16.0
    num_layers: int = 40
    encoder_start: int = 0
    encoder_end: int = 20        # L0–L20 inclusive (21 shared-KV encoder layers)
    consumer_start: int = 21
    consumer_end: int = 39       # L21–L39 inclusive (19 consumer layers)
    loop_core_start: int = 24
    loop_core_end: int = 35      # L24–L35 inclusive (12 looped core layers)
    coda_start: int = 36
    coda_end: int = 39           # L36–L39 inclusive (4 coda readout layers)
    hidden_size: int = 5120
    hc_streams: int = 4          # 4-stream Manifold-Constrained HyperConnection
    num_attention_heads: int = 64
    num_kv_heads: int = 1
    head_dim: int = 512
    moe_intermediate_size: int = 2304
    num_routed_experts: int = 384
    num_shared_experts: int = 1
    num_experts_per_tok: int = 6
    swa_window_size: int = 128
    mtp_draft_tokens: int = 7    # DSpark K=7
    vocab_size: int = 129280
    fp8_bytes_per_param: float = 1.0
    bf16_bytes_per_param: float = 2.0

    @property
    def num_encoder_layers(self) -> int:
        return self.encoder_end - self.encoder_start + 1

    @property
    def num_consumer_layers(self) -> int:
        return self.consumer_end - self.consumer_start + 1

    @property
    def num_loop_core_layers(self) -> int:
        return self.loop_core_end - self.loop_core_start + 1

    @property
    def num_coda_layers(self) -> int:
        return self.coda_end - self.coda_start + 1

    @property
    def l20_state_elements_per_token(self) -> int:
        """4-stream HyperConnection state at L20: 4 * 5120 = 20,480 elements."""
        return self.hc_streams * self.hidden_size

    @property
    def l20_state_bytes_per_token(self) -> int:
        """BF16 L20 state size per token: 4 * 5120 * 2 = 40,960 bytes (40 KiB)."""
        return int(self.l20_state_elements_per_token * self.bf16_bytes_per_param)

    @property
    def fp8_layer_gb(self) -> float:
        """Approximate FP8 weight footprint per transformer layer in GB."""
        return (self.total_params_b / self.num_layers) * self.fp8_bytes_per_param

    @property
    def fp8_consumer_weights_gb(self) -> float:
        """Approximate FP8 weight footprint of L21–L39 consumer layers in GB."""
        return self.num_consumer_layers * self.fp8_layer_gb

    @property
    def fp8_encoder_weights_gb(self) -> float:
        """Approximate FP8 weight footprint of L0–L20 encoder layers in GB."""
        return self.num_encoder_layers * self.fp8_layer_gb


DS41_ARCH = ModelArchitecture()

# ---------------------------------------------------------------------------
# Dataset Mix & Replay Constraints
# ---------------------------------------------------------------------------
MIN_MIXED_REPLAY_RATIO: float = 0.15

DEFAULT_L20_DOMAIN_MIX: Dict[str, float] = {
    "coding": 0.50,
    "tool_calling": 0.20,
    "json_structured": 0.15,
    "general_instruct": 0.15,
}

DEFAULT_MTP_DOMAIN_MIX: Dict[str, float] = {
    "coding": 0.40,
    "tool_use": 0.20,
    "json": 0.20,
    "prose": 0.20,
}

# Stock DSpark K=7 acceptance reference bands from CONTEXT.md
STOCK_DSPARK_ACCEPTANCE_REFERENCE: Dict[str, Tuple[float, float]] = {
    "prose": (0.16, 0.19),
    "coding": (0.66, 0.75),
    "rewriting": (0.94, 0.95),
    "json": (0.42, 0.44),
}

# Required files/directories in an upstream R5-A adapter package
ADAPTER_REQUIRED_ENTRIES: Tuple[str, ...] = (
    "loop.json",
    "entry.safetensors",
    "core",
    "coda",
)

# ---------------------------------------------------------------------------
# Secret Hygiene Guardrail
# ---------------------------------------------------------------------------
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("modal_token_id", re.compile(r"\bak-[A-Za-z0-9]{16,}\b")),
    ("modal_token_secret", re.compile(r"\bas-[A-Za-z0-9]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


class SecretLeakError(ValueError):
    """Raised if a secret-like credential pattern is detected in config or code."""


def scan_text_for_secrets(text: str) -> Tuple[str, ...]:
    """Return tuple of matched secret pattern names found in ``text``."""
    hits = []
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return tuple(hits)


def assert_no_secrets(payload: Any, context: str = "config") -> None:
    """Recursively verify that no secret tokens appear in serialized payloads."""
    if isinstance(payload, str):
        hits = scan_text_for_secrets(payload)
        if hits:
            raise SecretLeakError(
                f"Detected potential secret pattern(s) {hits} in {context}. "
                "Use Modal Secrets (e.g. 'hf-token') and environment variables instead."
            )
    elif isinstance(payload, Mapping):
        for k, v in payload.items():
            assert_no_secrets(str(k), context=f"{context}.{k}")
            assert_no_secrets(v, context=f"{context}.{k}")
    elif isinstance(payload, Sequence) and not isinstance(payload, (bytes, bytearray)):
        for idx, item in enumerate(payload):
            assert_no_secrets(item, context=f"{context}[{idx}]")
