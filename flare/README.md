# `flare/` — Native Recurrent-Depth Engine & Kitchen Packager for NVIDIA Flare

Implements native recurrent-depth looping (`T=1`, `T=2`, parameterized `T=3`) for
`deepseek-ai/DeepSeek-V4.1-Flash-1017` (`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`
rev `1a828e726b79adef9a686afd66a588567e20d96c`) targeting NVIDIA Flare (`Ignition` + `Helios`
Rust runtime) on `4× RTX PRO 6000 Blackwell Max-Q` (`SM120`).

---

## Architecture & Exact Mathematical Contract

Matches `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`R5-A@300`) and
`jasontitus/mlx-stq-trainer` (`vllm_loop`):

1. **Frozen Shared-KV Encoder (`L0–L20`, 21 layers):** Executed **once** per token. Its KV
   cache is frozen before core loops run and **shared 100% across `T=1`, `T=2`, and `T=3`**
   in Flare's `98.8 GiB` host DRAM prefix cache.
2. **Consumer Prelude (`L21–L23`, 3 layers, 128-token SWA KV, 4-stream Single-Pass mHC):**
   Executed once per token; captures immutable 4-stream HyperConnection anchor
   `a ∈ R^{S × 4 × 5120}`.
3. **Recurrent Core (`L24–L35`, 12 layers) with Isolated Per-Pass SWA KV Slots:**
   - **Pass `p = 0`:** Runs `L24–L35` with base weights only on **SWA ring slot `0`**, producing `h_1`.
   - **Pass `p >= 1` (`p = 1..T-1`):**
     - Applies zero-initialized workspace **EntryGate** (`entry.safetensors`):
       `h_in^(p) = a + RMSNorm(h_prev, weight=norm_weight) * gamma_gate (+ step_embed[p-1])`
     - Runs `L24–L35` with **Core LoRA** (`r=16` on attention + shared experts; plus optional
       Tier 2 pass-conditioned MoE router biases) on **isolated SWA ring slot `p`**.
4. **LoopCD-Hidden (`ω`, arXiv:2610.02185):**
   - Applied before Coda readout when `T > 1`: `h_cd = h_last + ω * (h_last - h_first)`.
   - Defaults to `ω = 0.0` on full-precision SM120 GPUs (exact no-op); supports `ω = 0.3` for
     quantized/regularized evaluation.
5. **Coda Readout (`L36–L39`, 4 layers) + Frozen LM Head + DSpark K=7 MTP:**
   - **Dual mode (`--coda-mode dual`):** Runs Coda LoRA as a fused side-branch gated on `T > 1`,
     preserving **bit-exact `T=1` stock fallback** (`max_abs_diff == 0.0`) for low-latency and
     non-thinking (`chat_template_kwargs.enable_thinking: false`) API traffic.
   - **Merge mode (`--coda-mode merge`):** Folds `ΔW = (α/r) * (B @ A)` directly into base `L36–L39`
     weights for zero runtime GEMM cost on dedicated looped packages.
   - **DSpark K=7 MTP:** Supports swapping in a Modal-distilled DSpark draft projection for `T > 1`.

---

## Directory Layout

- `flare/reference/` — Pure Python + NumPy reference engine:
  - `config.py`: `DS41ModelConfig` & `LoopAdapterConfig` (`loop.json` parser with upstream aliases).
  - `swa_kv.py`: `SharedEncoderKVCache`, `IsolatedSwaKVPool` (128-token rings for `L24–L35` only), `PrefixCacheNamespace`, and VRAM budget accounting.
  - `cuda_graph.py`: Static CUDA graph unrolling compiler (`T=1` 40 layers, `T=2` 52 layers, `T=3` 64 layers) + batch ladder `[1, 2, 4, 8, 16, 32]`.
  - `routing.py`: Request-level depth router (`extra_body.loop_depth` > model alias > `reasoning_effort` > default) preserving `DeepSeek-V4.1-Flash` & `chat_template_kwargs.enable_thinking`.
  - `loop_engine.py`: `FlareLoopedEngine` (static graph execution, FP32 + IEEE-754 BF16) + independent `VllmLoopReferenceEngine` for direct parity testing.
- `flare/crates/helios-loop/` — Zero-dependency Rust crate implementing Helios runtime primitives (`config`, `swa_kv`, `graph`, `routing`, `math`, pure-Rust RFC 8032 Ed25519 `signing`, and `flare-verify-pkg` CLI).
- `flare/packager/` — Kitchen packager (`safetensors_io.py`, pure-Python RFC 8032 Ed25519 `signing.py`, `package_loop.py`) producing Flare's metadata-only `model.safetensors` + `weights/` + `deployments/` + `flare-publisher-local.json` + `trust.toml`.
- `flare/ignition/` — Ignition preparation hook (`deepseek_v41_loop.py`) computing static CUDA graph plans and SM120 VRAM budgets.
- `flare/patches/HELIOS_INTEGRATION.md` — Exact integration hooks for `NVIDIA/flare-local-inference`.
- `flare/Dockerfile` — Multi-stage reproducible container build (`rust-builder`, `kitchen-packager`, `runtime`).
- `flare/tests/` — Comprehensive automated verification suite.

---

## Running Tests Locally

```bash
# 1. Python reference, parity, routing, prefix-cache & packager tests (Python 3.9+ / unittest)
python3 -m unittest discover -s flare/tests -p "test_*.py" -v

# 2. Rust helios-loop crate unit tests (including RFC 8032 Ed25519 vectors)
cargo test --manifest-path flare/crates/helios-loop/Cargo.toml
```

## Packaging & Building the Container

```bash
# Generate a local Ed25519 signing seed OUTSIDE git (never commit private keys!)
python3 -c 'import os; print(os.urandom(32).hex())' > ~/.config/flare/local-signing.seed.hex
chmod 600 ~/.config/flare/local-signing.seed.hex

# Package & sign a downloaded adapter directory (e.g. R5-A@300)
python3 -m flare.packager.package_loop package \
  --adapter-dir /path/to/Looped-DeepSeek-V4.1-Flash \
  --output-dir /tmp/ds41-flare-loop-pkg \
  --signing-key-hex-file ~/.config/flare/local-signing.seed.hex \
  --publisher-name "Local Looped Flare Publisher" \
  --publisher-namespace "local-loop-dev" \
  --coda-mode dual

# Offline cryptographic verification (Python & Rust Helios CLI)
python3 -m flare.packager.package_loop verify \
  --manifest /tmp/ds41-flare-loop-pkg/model.safetensors \
  --publisher-keys /tmp/ds41-flare-loop-pkg/flare-publisher-local.json \
  --trust-store /tmp/ds41-flare-loop-pkg/trust.toml

cargo run --manifest-path flare/crates/helios-loop/Cargo.toml --bin flare-verify-pkg -- \
  --manifest /tmp/ds41-flare-loop-pkg/model.safetensors \
  --publisher-keys /tmp/ds41-flare-loop-pkg/flare-publisher-local.json \
  --trust-store /tmp/ds41-flare-loop-pkg/trust.toml

# Build Docker images (do NOT deploy to live llm-hub without explicit owner approval)
docker build -f flare/Dockerfile --target kitchen-packager -t ds41-flare-loop-kitchen:tier1 .
docker build -f flare/Dockerfile --target runtime -t ds41-flare-loop:tier1 .
```
