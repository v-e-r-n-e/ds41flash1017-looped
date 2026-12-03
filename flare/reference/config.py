"""Configuration schemas for DeepSeek-V4.1-Flash-1017 and Flare loop adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_MODEL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEFAULT_FLARE_REPO = "local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE"
DEFAULT_FLARE_REVISION = "1a828e726b79adef9a686afd66a588567e20d96c"
DEFAULT_SERVED_MODEL_NAME = "DeepSeek-V4.1-Flash"


@dataclass(frozen=True)
class DS41ModelConfig:
    """Architecture contract for DeepSeek-V4.1-Flash-1017 (552B MoE CED)."""

    hidden_size: int = 5120
    num_hidden_layers: int = 40
    encoder_start_layer: int = 0
    encoder_end_layer: int = 20  # L0-L20 inclusive (21 shared-KV encoder layers)
    prelude_start_layer: int = 21
    prelude_end_layer: int = 23  # L21-L23 inclusive (3 SWA consumer prelude layers)
    core_start_layer: int = 24
    core_end_layer: int = 35  # L24-L35 inclusive (12 recurrent core layers)
    coda_start_layer: int = 36
    coda_end_layer: int = 39  # L36-L39 inclusive (4 coda readout layers)
    n_streams: int = 4  # 4-stream Single-Pass mHC HyperConnections
    swa_window: int = 128  # 128-token sliding window for L21-L39
    num_heads: int = 40
    head_dim: int = 128
    vocab_size: int = 129280
    num_routed_experts: int = 256
    top_k_experts: int = 8
    rms_norm_eps: float = 1e-6
    mtp_draft_tokens: int = 7

    def validate(self) -> None:
        if self.n_streams != 4:
            raise ValueError(f"DeepSeek-V4.1-Flash requires n_streams=4, got {self.n_streams}")
        if self.swa_window <= 0:
            raise ValueError(f"swa_window must be positive, got {self.swa_window}")
        if self.encoder_start_layer != 0 or self.encoder_end_layer >= self.prelude_start_layer:
            raise ValueError("Invalid encoder/prelude layer boundary")
        if self.prelude_end_layer + 1 != self.core_start_layer:
            raise ValueError("Prelude must end immediately before core_start_layer")
        if self.core_end_layer + 1 != self.coda_start_layer:
            raise ValueError("Core must end immediately before coda_start_layer")
        if self.coda_end_layer + 1 != self.num_hidden_layers:
            raise ValueError("Coda must end at num_hidden_layers - 1")
        if self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")

    @property
    def encoder_layers(self) -> range:
        return range(self.encoder_start_layer, self.encoder_end_layer + 1)

    @property
    def prelude_layers(self) -> range:
        return range(self.prelude_start_layer, self.prelude_end_layer + 1)

    @property
    def core_layers(self) -> range:
        return range(self.core_start_layer, self.core_end_layer + 1)

    @property
    def coda_layers(self) -> range:
        return range(self.coda_start_layer, self.coda_end_layer + 1)

    @classmethod
    def tiny(
        cls,
        hidden_size: int = 16,
        num_heads: int = 4,
        vocab_size: int = 64,
        swa_window: int = 128,
        num_routed_experts: int = 4,
        top_k_experts: int = 2,
    ) -> "DS41ModelConfig":
        """Create a compact config preserving the exact 40-layer DS4.1 topology."""
        cfg = cls(
            hidden_size=hidden_size,
            num_hidden_layers=40,
            encoder_start_layer=0,
            encoder_end_layer=20,
            prelude_start_layer=21,
            prelude_end_layer=23,
            core_start_layer=24,
            core_end_layer=35,
            coda_start_layer=36,
            coda_end_layer=39,
            n_streams=4,
            swa_window=swa_window,
            num_heads=num_heads,
            head_dim=hidden_size // num_heads,
            vocab_size=vocab_size,
            num_routed_experts=num_routed_experts,
            top_k_experts=top_k_experts,
        )
        cfg.validate()
        return cfg


@dataclass
class LoopAdapterConfig:
    """Schema for `loop.json` compatible with R5-A@300 and Tier 2 extensions."""

    adapter_id: str = "r5a-000300"
    architecture: str = "dsv41_recurrent_depth"
    base_model_repo: str = DEFAULT_BASE_MODEL_REPO
    base_flare_repo: str = DEFAULT_FLARE_REPO
    base_flare_revision: str = DEFAULT_FLARE_REVISION
    core_start_layer: int = 24
    core_end_layer: int = 35
    coda_start_layer: int = 36
    coda_end_layer: int = 39
    n_streams: int = 4
    hidden_size: int = 5120
    swa_window: int = 128
    default_loop_depth: int = 2
    max_loop_depth: int = 3
    core_lora_rank: int = 16
    core_lora_alpha: float = 16.0
    coda_lora_rank: int = 16
    coda_lora_alpha: float = 16.0
    core_target_modules: List[str] = field(
        default_factory=lambda: [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
            "mlp.shared_experts.down_proj",
        ]
    )
    coda_target_modules: List[str] = field(
        default_factory=lambda: [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
            "mlp.shared_experts.down_proj",
        ]
    )
    entry_file: str = "entry.safetensors"
    core_dir: str = "core"
    coda_dir: str = "coda"
    loopcd_omega: float = 0.0
    coda_mode: str = "dual"  # "dual" (side-branch gated on T>1) or "merge" (folded into L36-L39)
    entry_gate_mode: str = "gated_rmsnorm"
    pass_conditioned_router: bool = False
    pass_step_embeddings: bool = False
    dspark_mtp_distilled: bool = False
    dspark_mtp_weights_file: Optional[str] = None

    def validate(self) -> None:
        if not self.adapter_id or "/" in self.adapter_id:
            raise ValueError(f"Invalid adapter_id: {self.adapter_id!r}")
        if self.core_start_layer != 24 or self.core_end_layer != 35:
            raise ValueError(
                f"Tier 1/2 DS4.1 contract requires core L24-L35, got L{self.core_start_layer}-L{self.core_end_layer}"
            )
        if self.coda_start_layer != 36 or self.coda_end_layer != 39:
            raise ValueError(
                f"Tier 1/2 DS4.1 contract requires coda L36-L39, got L{self.coda_start_layer}-L{self.coda_end_layer}"
            )
        if self.n_streams != 4:
            raise ValueError(f"Expected n_streams=4, got {self.n_streams}")
        if self.swa_window <= 0:
            raise ValueError(f"swa_window must be positive, got {self.swa_window}")
        if self.max_loop_depth < 2 or self.max_loop_depth > 8:
            raise ValueError(f"max_loop_depth must be in [2, 8], got {self.max_loop_depth}")
        if not (1 <= self.default_loop_depth <= self.max_loop_depth):
            raise ValueError(
                f"default_loop_depth={self.default_loop_depth} out of [1, {self.max_loop_depth}]"
            )
        if self.core_lora_rank <= 0 or self.coda_lora_rank <= 0:
            raise ValueError("LoRA ranks must be positive")
        if self.coda_mode not in ("dual", "merge"):
            raise ValueError(f"coda_mode must be 'dual' or 'merge', got {self.coda_mode!r}")
        if self.entry_gate_mode not in ("gated_rmsnorm", "gated_rmsnorm_proj"):
            raise ValueError(f"Unsupported entry_gate_mode: {self.entry_gate_mode!r}")

    @property
    def core_lora_scale(self) -> float:
        return self.core_lora_alpha / float(self.core_lora_rank)

    @property
    def coda_lora_scale(self) -> float:
        return self.coda_lora_alpha / float(self.coda_lora_rank)

    @property
    def core_layer_range(self) -> Tuple[int, int]:
        return (self.core_start_layer, self.core_end_layer)

    @property
    def coda_layer_range(self) -> Tuple[int, int]:
        return (self.coda_start_layer, self.coda_end_layer)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LoopAdapterConfig":
        """Parse both canonical Flare loop.json and upstream R5-A loop.json aliases."""
        normalized: Dict[str, Any] = dict(data)
        # Accept upstream alias keys from sliderforthewin/Looped-DeepSeek-V4.1-Flash
        if "loop_start" in normalized and "core_start_layer" not in normalized:
            normalized["core_start_layer"] = int(normalized.pop("loop_start"))
        if "loop_end" in normalized and "core_end_layer" not in normalized:
            normalized["core_end_layer"] = int(normalized.pop("loop_end"))
        if "coda_start" in normalized and "coda_start_layer" not in normalized:
            normalized["coda_start_layer"] = int(normalized.pop("coda_start"))
        if "coda_end" in normalized and "coda_end_layer" not in normalized:
            normalized["coda_end_layer"] = int(normalized.pop("coda_end"))
        if "loop_depth" in normalized and "default_loop_depth" not in normalized:
            normalized["default_loop_depth"] = int(normalized.pop("loop_depth"))
        if "omega" in normalized and "loopcd_omega" not in normalized:
            normalized["loopcd_omega"] = float(normalized.pop("omega"))
        if "workspace_entry" in normalized and "entry_file" not in normalized:
            normalized["entry_file"] = str(normalized.pop("workspace_entry"))

        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in normalized.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    @classmethod
    def from_file(cls, path: Path) -> "LoopAdapterConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)
