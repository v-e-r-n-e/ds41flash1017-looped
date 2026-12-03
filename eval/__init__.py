"""Unified evaluation & benchmark harness for ds41flash1017-looped.

Zero external dependencies (Python 3.9+ stdlib only) so it runs identically on
developer workstations, Modal containers, and (after owner approval) llm-hub.
"""

from __future__ import annotations

__all__ = ["__version__", "CANONICAL_MODEL_NAME", "LCB_LOCKED_DEFAULTS"]

__version__ = "0.1.0"

CANONICAL_MODEL_NAME = "DeepSeek-V4.1-Flash"

# Apples-to-apples LiveCodeBench v6 grading contract matching jasontitus/dsv41-loop-eval
LCB_LOCKED_DEFAULTS = {
    "seed": 42,
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 32768,
    "effort": "high",
    "float_tol": 1e-6,
    "enable_thinking": True,
}
