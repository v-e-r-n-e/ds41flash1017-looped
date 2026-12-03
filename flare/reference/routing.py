"""Request-level depth routing preserving DeepSeek-V4.1-Flash API compatibility.

Supports routing T in {1, 2, 3} via:
1. `extra_body.loop_depth` (explicit override, highest priority)
2. Model alias (`DeepSeek-V4.1-Flash` vs `DeepSeek-V4.1-Flash-Loop` vs `DeepSeek-V4.1-Flash-Loop3`)
3. `reasoning_effort` (`none`/`low` -> 1, `medium` -> 2, `high` -> 2 or 3)
4. Server default (`default_depth`, defaulting to 1 for canonical `DeepSeek-V4.1-Flash`
   so low-latency and non-thinking API traffic pays zero loop overhead).

Preserves `chat_template_kwargs.enable_thinking` and canonical served model ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .config import DEFAULT_SERVED_MODEL_NAME


MODEL_ALIAS_DEPTHS: Dict[str, Optional[int]] = {
    "DeepSeek-V4.1-Flash": None,  # Uses reasoning_effort or server default
    "DeepSeek-V4.1-Flash-Stock": 1,
    "DeepSeek-V4.1-Flash-Loop": 2,
    "DeepSeek-V4.1-Flash-Loop2": 2,
    "DeepSeek-V4.1-Flash-Loop3": 3,
}


@dataclass(frozen=True)
class RoutingDecision:
    """Resolved execution plan for an OpenAI-compatible chat/completions request."""

    loop_depth: int
    loopcd_omega: float
    served_model_name: str
    requested_model: str
    enable_thinking: Optional[bool]
    graph_id: str
    source: str
    warnings: tuple


class DepthRouter:
    """Deterministic request router for Flare Helios HTTP frontend."""

    def __init__(
        self,
        canonical_model: str = DEFAULT_SERVED_MODEL_NAME,
        default_depth: int = 1,
        max_depth: int = 3,
        default_omega: float = 0.0,
        high_effort_depth: int = 2,
        coda_mode: str = "dual",
    ) -> None:
        if not (1 <= default_depth <= max_depth):
            raise ValueError(f"default_depth={default_depth} out of [1, {max_depth}]")
        if not (1 <= high_effort_depth <= max_depth):
            raise ValueError(f"high_effort_depth={high_effort_depth} out of [1, {max_depth}]")
        if coda_mode == "merge" and default_depth == 1:
            raise ValueError(
                "coda_mode='merge' folds Coda LoRA into base weights and cannot serve bit-exact T=1; "
                "use coda_mode='dual' for mixed T=1/T=2 serving or set default_depth >= 2."
            )
        self.canonical_model = canonical_model
        self.default_depth = int(default_depth)
        self.max_depth = int(max_depth)
        self.default_omega = float(default_omega)
        self.high_effort_depth = int(high_effort_depth)
        self.coda_mode = coda_mode

    def route(self, payload: Mapping[str, Any]) -> RoutingDecision:
        warnings = []
        requested_model = str(payload.get("model") or self.canonical_model)
        if requested_model not in MODEL_ALIAS_DEPTHS and requested_model != self.canonical_model:
            raise ValueError(
                f"Unknown model alias {requested_model!r}; supported: {sorted(MODEL_ALIAS_DEPTHS)}"
            )

        # Preserve Flare's exact chat_template_kwargs.enable_thinking contract
        enable_thinking: Optional[bool] = None
        chat_kwargs = payload.get("chat_template_kwargs")
        if isinstance(chat_kwargs, Mapping) and "enable_thinking" in chat_kwargs:
            enable_thinking = bool(chat_kwargs["enable_thinking"])
        elif "thinking" in payload:
            warnings.append(
                "Deprecated top-level 'thinking' field ignored by Flare; "
                "use chat_template_kwargs.enable_thinking instead."
            )

        extra_body = payload.get("extra_body")
        if not isinstance(extra_body, Mapping):
            extra_body = {}

        # Priority 1: explicit extra_body.loop_depth (or top-level loop_depth from flattened OpenAI SDKs)
        explicit_depth = extra_body.get("loop_depth", payload.get("loop_depth"))
        # Priority 2: model alias depth
        alias_depth = MODEL_ALIAS_DEPTHS.get(requested_model)
        # Priority 3: reasoning_effort (top-level or inside extra_body)
        effort = payload.get("reasoning_effort", extra_body.get("reasoning_effort"))

        if explicit_depth is not None:
            if isinstance(explicit_depth, bool) or not isinstance(explicit_depth, int):
                raise ValueError(f"loop_depth must be an integer, got {explicit_depth!r}")
            depth = explicit_depth
            source = "extra_body.loop_depth"
        elif alias_depth is not None:
            depth = alias_depth
            source = f"model_alias:{requested_model}"
        elif effort is not None:
            effort_norm = str(effort).strip().lower()
            effort_map = {
                "none": 1,
                "minimal": 1,
                "low": 1,
                "medium": min(2, self.max_depth),
                "high": self.high_effort_depth,
                "xhigh": self.max_depth,
            }
            if effort_norm not in effort_map:
                raise ValueError(
                    f"Unsupported reasoning_effort={effort!r}; expected one of {sorted(effort_map)}"
                )
            depth = effort_map[effort_norm]
            source = f"reasoning_effort:{effort_norm}"
        else:
            depth = self.default_depth
            source = "server_default"

        if not (1 <= depth <= self.max_depth):
            raise ValueError(
                f"Requested loop_depth={depth} outside supported range [1, {self.max_depth}]"
            )
        if self.coda_mode == "merge" and depth == 1:
            raise ValueError(
                "T=1 stock fallback is unavailable on a merged-coda package; "
                "repackage with coda_mode='dual' to serve T=1 and T>=2 together."
            )

        # Resolve optional LoopCD-Hidden omega override
        explicit_omega = extra_body.get("loopcd_omega", payload.get("loopcd_omega"))
        if depth == 1:
            omega = 0.0
        elif explicit_omega is not None:
            omega = float(explicit_omega)
        else:
            omega = self.default_omega

        graph_id = f"ds41_loop_t{depth}"
        return RoutingDecision(
            loop_depth=depth,
            loopcd_omega=omega,
            served_model_name=self.canonical_model,
            requested_model=requested_model,
            enable_thinking=enable_thinking,
            graph_id=graph_id,
            source=source,
            warnings=tuple(warnings),
        )
