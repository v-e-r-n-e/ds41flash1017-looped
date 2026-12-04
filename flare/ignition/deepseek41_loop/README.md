# External NVIDIA Hyperflare Ignition Recipe (`deepseek41-loop`)

Builds a native, signed **NVIDIA Flare (Helios)** runtime core for `deepseek-ai/DeepSeek-V4.1-Flash-1017` + `R5-A@300` (`T=2`) that runs directly on the **unmodified `flare run` Rust binary** — no Helios fork required.

## Why It Stays Fast on Native Flare (`SM120`, 4× RTX PRO 6000)

1. **Zero runtime LoRA overhead:**
   - `coda/` (`L36–L39`, 4 layers) LoRAs are folded directly into the base MXFP8 weights (`0` extra VRAM, `0` extra matmuls).
   - `core/` (`L24–L35`, 12 layers) Pass-1 dense MXFP8 projections are folded into a lightweight cloned dense bank (`~660 MB/GPU` at TP4) while sharing **100% of the 384 MXFP4 routed experts by pointer** with Pass 0.
2. **Static 52-layer unrolled SM120 CUDA graphs:**
   - Unrolls `L0..L23 → L24..L35 (Pass 0) → WorkspaceEntry(p1) → L24..L35 (Pass 1) → L36..L39` into static CUDA graphs captured at `ignition export` time.
3. **Isolated `L24–L35` SWA KV slots (`+810 KiB/slot`, `+25.9 MiB` at `C=32`):**
   - Pass 0 writes `layer{24..35}.window`; Pass 1 writes `layer{24..35}_loop1.window`.
4. **Native DSpark K=5/K=7 Speculative Decoding:**
   - Preserves the exact `[L37, L38, L39]` feedback tap into `mtp.{0,1,2}` + `markov_head` + `confidence_head`.

## Offline Verification (macOS / CPU)

```bash
python3 -m flare.ignition.deepseek41_loop.cli --plan --verify-adapter /path/to/R5-A@300
```

## SM120 Export & Serving (Only After Explicit Owner Approval on `llm-hub`)

```bash
# 1. Export signed Flare runtime core on 4x SM120 GPUs using NVIDIA/hyperflare-inference + hyperflare-recipes
python3 -m flare.ignition.deepseek41_loop.cli export deepseek-v4.1-flash-loop --gpus 0,1,2,3

# 2. Serve with the unmodified native `flare` binary (preserving DeepSeek-V4.1-Flash API parity)
flare run <EXPORTED_CORE_PATH> --served-model-name DeepSeek-V4.1-Flash --offline
```
