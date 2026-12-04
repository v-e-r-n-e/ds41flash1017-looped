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

### How Native Flare Keeps It Fast in Production
All four Flare production pieces are already built and unit-tested on `main`:

1. **Native Rust Loop Runtime (`flare/crates/helios-loop/`, 8/8 Rust tests passing):**
   - Static CUDA-graph-friendly loop schedule (eliminates Python eager dispatch overhead).
   - Isolated `L24–L35` SWA KV slots (zero KV recomputation across passes).
   - Bit-exact `T=1` bypass (`max_abs_diff == 0.0`).
2. **DSpark K=7 MTP Head Distillation (`modal/distill_mtp.py`):**
   - Stock Flare relies on its 7-token Multi-Token Prediction (DSpark K=7) draft head to reach **`315 tok/s` C1**.
   - Without distillation, a looped `T=2` model shifts final hidden states and collapses stock MTP acceptance.
   - `modal/distill_mtp.py` (`~$15–$25` on Modal) re-calibrates the K=7 draft head to the `T=2` hidden states so Flare targets **`~200–250 tok/s` C1** at `T=2`.
3. **Signed Flare Packager (`flare/packager/package_loop.py`, 15/15 Flare Python tests passing):**
   - Bundles base Flare layout + `loop.json` + `entry.safetensors` + distilled MTP weights and signs with local RFC 8032 Ed25519 trust keys.
4. **Rollback-Safe `llm-hub` Rig Profile (`rig/use-model-ds41-loop-flare.sh`, `rig/CUTOVER_RUNBOOK.md`, 26/26 tests passing):**
   - Instant 1-command rollback to stock `ds41-flare`. Untouched until Gate 1 proves value and owner gives explicit cutover approval.

### Net Wall-Clock Speed Target (`s/solved`)
At `T=2` (+40% compute/token), native Flare with CUDA graphs + distilled DSpark K=7 MTP runs at `~0.70–0.80×` per-token decode speed of Stock Flare (`~220–250 tok/s` vs `315 tok/s`). Therefore, whenever a looped adapter cuts `<think>` length by **≥ 25–30%**, **total wall-clock seconds per solved problem is actually FASTER than Stock Flare** *while delivering higher accuracy*.
