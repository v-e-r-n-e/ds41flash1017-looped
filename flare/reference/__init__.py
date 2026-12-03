"""Reference Python implementation of Flare native recurrent-depth looping.

Implements the exact mathematical contract of:
- DeepSeek-V4.1-Flash-1017 (L0-L20 shared-KV encoder, L21-L39 128-token SWA consumer
  with 4-stream Single-Pass mHC HyperConnections)
- sliderforthewin/Looped-DeepSeek-V4.1-Flash (R5-A@300 adapter: loop.json,
  entry.safetensors, core/ L24-L35, coda/ L36-L39)
- jasontitus/mlx-stq-trainer (vllm_loop plugin: per-pass SWA KV isolation,
  LoopCD-Hidden omega, bit-exact T=1 stock fallback)
- Tier 2 extensions (parameterized T=3, pass-conditioned MoE router biases,
  per-pass step embeddings)
"""

from __future__ import annotations
