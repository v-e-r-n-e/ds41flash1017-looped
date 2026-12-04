# Architecture & NVIDIA Flare Roadmap

> How recurrent-depth looping works on `DeepSeek-V4.1-Flash-1017`, why Modal tests on `vllm_loop`, and how the final production model achieves **Flash-fast speed on native NVIDIA Flare**.

[← Back to Home](Home.md)

---

## 1. Recurrent-Depth Architecture (`DeepSeek-V4.1-Flash-1017`, 552B MoE)

- **40 Transformer layers (`L0–L39`):**
  - **Prelude (`L0–L20`):** Runs once (frozen). Includes Engram lookup tables (`L1`, `L14`, ~188.8 GiB offloaded to host RAM).
  - **Recurrent Core (`L21–L36`, 16 layers):** Runs `T` times (`T=1` = Stock bit-exact pass-through; `T=2` = 1 extra loop pass = 56 effective layers, +40% per-token FLOPs).
  - **Loop Entry Adapter:** `gated_rmsnorm` / zero-init gate injecting Pass `t-1` state back into `L21` with isolated `L24–L35` Sliding-Window Attention (SWA) KV cache slots per loop pass.
  - **Coda (`L37–L39`):** Runs once after the final loop pass into the LM head (and DSpark K=7 MTP head in Flare).
- **API Parity (`DeepSeek-V4.1-Flash`):**
  - Always preserves `chat_template_kwargs.enable_thinking`.
  - When `enable_thinking=false`, `T=1` bypass engages with **zero** extra layers and **zero** speed penalty (full `315+ tok/s` Stock Flare speed).

---

## 2. Final Production Runtime: Native NVIDIA Flare (`llm-hub`, `SM120`)

The owner's explicit requirement is that the **final production version runs on native NVIDIA Flare and stays fast**.

### Why Modal Runs `vllm_loop` (~5 tok/s/stream) Right Now
- NVIDIA's `flare` container (`gb202`) requires **`SM120`/`SM121`** GPUs (`llm-hub` 4× RTX PRO 6000 Blackwell Max-Q) and cannot execute on Modal's `SM100` B200s.
- `vllm_loop` requires `--enforce-eager` (disables CUDA graphs and has no DSpark K=7 MTP), so Modal `vllm_loop` is strictly an **accuracy & `<think>` token-count** testbed — never a speed benchmark.

### How Native Flare Keeps It Fast in Production (Updated After Open-Source Hyperflare Audit + Exp 5)
NVIDIA's **`NVIDIA/hyperflare-inference`** (Helios Rust server + Ignition Python exporter) and **`local-inference-lab/hyperflare-recipes`** (`hyperflare_recipes/recipes/deepseek41/`) are **100% open-source** and support **external Python Ignition recipes** that export signed runtime cores served directly by the **unmodified `flare run` Rust binary** — zero Helios fork required!

1. **External Hyperflare Ignition Recipe (`flare/ignition/deepseek41_loop/`, 19/19 Flare tests passing, SHA-256 verified on real `R5-A@300`):**
   - **Zero runtime LoRA overhead:** Folds `coda/` (`L36–L39`, 4 layers) directly into base MXFP8 weights (`0` extra VRAM), and folds Pass-1 `core/` (`L24–L35`, 12 layers) into a cloned dense MXFP8 bank (`~660 MB/GPU` at TP4) while sharing **100% of the 384 MXFP4 routed experts by pointer** between Pass 0 and Pass 1.
   - **Static 52-layer unrolled SM120 CUDA graph:** Captures `L0..L23 → L24..L35 (Pass 0) → WorkspaceEntry(p1) → L24..L35 (Pass 1) → L36..L39` into static CUDA graphs at `ignition export` time.
   - **Isolated `L24–L35` SWA KV slots (`+810 KiB/slot`, `+25.9 MiB` at `C=32`):** Pass 0 uses `layer{24..35}.window`; Pass 1 uses `layer{24..35}_loop1.window`.
2. **Real Stock DSpark K=5/K=7 MTP (`mtp.{0,1,2}` tapping `[L37, L38, L39]`) — Already ~95% Compatible (Exp 5!):**
   - Real `DeepSeek-V4.1-Flash-1017` DSpark is 3 full MoE layers (`mtp.0`–`mtp.2`, 128 experts each, top-3) fed by `mtp.0.main_proj(concat([L37, L38, L39]))` + `mtp.2.markov_head` + `mtp.2.confidence_head`.
   - Exp 5 (`$0.52`, `15,452` tokens) proved **`94.8%` speculative TV overlap** and **`0.9892` cosine similarity** on `mtp.0.main_proj` context under `R5-A@300` (`T=2`), retaining **`~85.5%`** of Stock K=5 chain acceptance **with zero MTP distillation needed**!
   - Expected native Flare speed on `llm-hub`: **`~205–230 tok/s` C1** (vs Stock `315 tok/s`), which combined with `R5-A@300`'s **`-20.0%` shorter `<think>` chains** targets **equal or faster wall-clock `s/solved` than Stock Flare** while scoring **+6% to +12% higher accuracy**!
3. **Standalone Rust Verifier & Packager (`flare/crates/helios-loop/`, 8/8 Rust tests; `flare/packager/package_loop.py`):**
   - Provides offline RFC 8032 Ed25519 verification and local trust-store tooling.
4. **Rollback-Safe `llm-hub` Rig Profile (`rig/use-model-ds41-loop-flare.sh`, `rig/CUTOVER_RUNBOOK.md`, 26/26 tests passing):**
   - Instant 1-command rollback to stock `ds41-flare`. Untouched until owner gives explicit cutover/export approval on `llm-hub`.

### Net Wall-Clock Speed Target (`s/solved`)
At `T=2` (+40% compute/token), native Flare with CUDA graphs + distilled DSpark K=7 MTP runs at `~0.70–0.80×` per-token decode speed of Stock Flare (`~220–250 tok/s` vs `315 tok/s`). Therefore, whenever a looped adapter cuts `<think>` length by **≥ 25–30%**, **total wall-clock seconds per solved problem is actually FASTER than Stock Flare** *while delivering higher accuracy*.
