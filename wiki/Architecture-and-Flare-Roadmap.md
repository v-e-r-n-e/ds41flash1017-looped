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

### How Native Flare Keeps It Fast in Production (Verified Live on `llm-hub` — Exp 6!)
NVIDIA's **`NVIDIA/hyperflare-inference`** (Helios Rust server + Ignition Python exporter) and **`local-inference-lab/hyperflare-recipes`** (`hyperflare_recipes/recipes/deepseek41/`) are **100% open-source** and support **external Python Ignition recipes** that export signed runtime cores served directly by the **unmodified `flare run` Rust binary** — zero Helios fork required!

1. **External Hyperflare Ignition Recipe (`flare/ignition/deepseek41_loop/`, 19/19 Flare tests passing, exported & live on `llm-hub`):**
   - **Zero runtime LoRA overhead:** Folds `coda/` (`L36–L39`, 4 layers) directly into base MXFP8 weights (`0` extra VRAM), and folds Pass-1 `core/` (`L24–L35`, 12 layers) into a cloned dense MXFP8 bank (`~660 MB/GPU` at TP4) while sharing **100% of the 384 MXFP4 routed experts by pointer** between Pass 0 and Pass 1 (`71.721 GiB/rank` resident weights, `74.7 GiB/GPU` loaded, leaving **`56.2 GiB` / `16.8M` KV tokens** across 4× RTX PRO 6000!).
   - **Static 52-layer unrolled SM120 CUDA graphs (`197/197` captured, `44,856` kernels):** Captures `L0..L23 → L24..L35 (Pass 0) → WorkspaceEntry(p1) → L24..L35 (Pass 1) → L36..L39` into static CUDA graphs at `ignition export` time, with `loop_entry` persisted and Pass-1→Pass-0 shared-pointer aliases auto-declared in `declare_weights`.
   - **Isolated `L24–L35` SWA KV slots (`+810 KiB/slot`, `+25.9 MiB` at `C=32`):** Automatically allocated by `pool.py` across logical layers `0..51`.
2. **Real Stock DSpark K=5/K=7 MTP (`mtp.{0,1,2}` tapping `[L49, L50, L51]` = Coda `[L37, L38, L39]`) — Proven Live on SM120!**
   - Exp 5 (`$0.52`) predicted `94.8%` speculative TV overlap and `0.9892` context cosine with zero MTP distillation.
   - Exp 6 verified it on real hardware across `584,703` generated tokens: **`76.54%` depth-1 acceptance**, **`3.101` tokens/speculative round** (`9.86 ms`/round), delivering **`314.1 tok/s` C1** (`-0.3%` vs Stock), **`870.4 tok/s` C8** (`+1.3%` faster than Stock), and **`327.4 tok/s` mean LiveCodeBench decode** (peaking at `487.5 tok/s`).
3. **Standalone Rust Verifier & Packager (`flare/crates/helios-loop/`, 8/8 Rust tests; `flare/packager/package_loop.py`):**
   - Provides offline RFC 8032 Ed25519 verification and local trust-store tooling.
4. **Rollback-Safe `llm-hub` Deployment (`ds41-flare-loop-r5a300` vs stock `ds41-flare`):**
   - Currently live on `http://llm-hub:8000` from `/mnt/archive2/ds41-loop-ignition/` while stock `ds41-flare` and `/mnt/models/flare` remain 100% untouched. Instant rollback: `docker stop ds41-flare-loop-r5a300 && docker start ds41-flare`.

### Measured Native Wall-Clock Speed (`s/solved`)
On real `llm-hub` SM120 hardware (Exp 6), native looped Flare (`T=2`) beat Stock Flare (`T=1`) on **every wall-clock metric**:
- **LiveCodeBench `all33`:** `107.51s → 70.17 s/solved` (**`-34.7%`**, `1.53×` faster) while raising pass@1 `75.8% → 78.8%`
- **LiveCodeBench `hardest13`:** `203.14s → 123.70 s/solved` (**`-39.1%`**, `1.64×` faster) while raising pass@1 `61.5% → 69.2%`
- **Standard 4-task suite (`aime2025`, `ifeval`, `bfcl`, `mmlu_pro`):** `904s → 353s` (**`2.56×` faster**) while raising macro mean `94.21% → 96.76%` (`AIME 2025` **`100.0%`**, `MMLU-Pro` **`94.0%`**).

---

## 3. Ranked Roadmap to Get Even More Out of This Setup

1. **Test `T=3` (`64` logical layers) + `LoopCD-Hidden (ω=0.3)` — DONE (Exp 7, `$0` cloud spend!):**
   - Extended `flare/ignition/deepseek41_loop/patch_hyperflare_recipes.py` to support both `T=2` (52L) and `T=3` (64L) + exact FP32 `LoopCD-Hidden` (`ref=prev`/`first`), exported `v41-000060` (`T=3 + LoopCD ω=0.3`) with Pass-2 → Pass-1 weight pointer-sharing (**`71.725 GiB/rank` = only `+4 MiB` over `T=2`**, **`15.50M` KV tokens = `+0 GB` global KV**!), and proved **`87.9%` LCB `all33`**, **`84.6%` `Hardest-13`**, **`67.05 s/solved`**, **`324.3 tok/s` C1**, and **`77.07%` Stock DSpark depth-1 acceptance** (`3.130` tok/step) on unmodified `life-os/flare:f705086b`!
2. **NVMe Migration on `llm-hub` (`$0`, cuts cold boot from `~65m → ~60s`):**
   - Move the 5 cold HF checkpoints (`1.96 TB`) from `/mnt/models` (WD_BLACK SN8100 PCIe 5.0 NVMe) → `/mnt/archive2/cold-hf-cache/` (leaving symlinks), freeing `~2.4 TB` on NVMe for fast Flare exports (~3–5 min) and instant restarts (~60s).
3. **Publication-grade verification (`$0` on `llm-hub`):**
   - Benchmark Stock `DeepSeek-V4.1-Flash` speed on the **same `life-os/flare:f705086b` image** (2 min) to isolate runtime vs. model speed cleanly, plus run large-`n` benchmarks (`GPQA Diamond 198`, `MMLU-Pro 500`, or `LiveCodeBench 104`) for tight `±2%` error bars.
4. **Optional DSpark `mtp.{0,1,2}` distillation (`~$20–$40` Modal H200):**
   - Pure speed optimization: fine-tune only the 3 tiny MTP layers to push C1 decode even higher (`~350–380 tok/s`) with zero logit change.
5. **Custom Tier 2 RL with unfrozen Pass-2 MoE routers (`$1,000–$2,500` Modal `4× B200`):**
   - Combine `v41-000060`'s coding strength (`87.9%` / `84.6%` R13) with `R5-A@300`'s tool/generalist strength (`98%` BFCL, `100%` AIME, `94%` MMLU-Pro) via multi-domain RLVR + unfrozen Pass-2 routers.
