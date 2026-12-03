# Looped DeepSeek-V4.1-Flash-1017 on NVIDIA Flare: Engineering & Investment Plan

**Date:** 2026-12-03
**Base model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (552B MoE, Causal Encoder-Decoder: `L0–L20` shared-KV encoder, `L21–L39` consumer layers with 128-token SWA KV + 4-stream HyperConnection highway)
**Target production host:** `llm-hub` (4× RTX PRO 6000 Blackwell Max-Q, 384 GB VRAM, 64-core Zen 5 Threadripper PRO, ~350+ GB DDR5 RAM, running native Rust NVIDIA Flare `ds41-flare`)
**Training & isolated A/B cloud:** Modal (`H200` / `B200` nodes + persistent Modal Volumes)

---

## 1. Thesis: Why Flare + Full Precision Changes the ROI

Jason Titus's Dec 1, 2026 baseline ([Looped DeepSeek-V4.1](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)) spent **~$44** training a **35.4M-parameter** (`0.006%` of 552B) recurrent loop adapter (`R5-A@300`) over `L24–L35` for 300 SFT steps on a single GPU. On full precision (4× RTX PRO 6000 via vLLM), 2 passes (`ω=0.0`) delivered:
- **LiveCodeBench v6 (33 Med+Hard, 32k cap):** `75.8% → 84.8%` (`+9.1 pts` overall)
- **13 Hardest (AtCoder / LeetCode Hard):** `61.5% → 84.6%` (`+23.1 pts`)
- **Thinking length:** `16,979 → 12,436` tokens (`-26.8%`), cutting KV cache 27% and total layer-passes per answer ~5% (`646.7k` vs `679.2k`).

Because `llm-hub` already runs **full-precision native weights** (`496.7 GiB` TP4 SM120 Flare package, BF16 attention, FP8 KV cache)—not the 1.75-bit Mac quant—we are not rescuing quantization loss (`LoopCD ω=0.3`); we are pushing **above** stock frontier accuracy.

However, the upstream CUDA serving path (`vllm_loop`) requires `--enforce-eager` and `--no-swa-bounded-replay`, forfeiting CUDA graphs and Flare's **2–4× faster SM120 Rust + DSpark K=7 stack** (`678.3 tok/s` C1 Tetris decode, `935.9 tok/s` C4 agg, `1,195.5 tok/s` C8 agg on `llm-hub`).

**Goal of this project:**
1. Port recurrent-depth looping **natively into NVIDIA Flare** with static CUDA graphs (`T=1` and `T=2`, expandable to `T=3`) and protected DSpark K=7 speculative decoding.
2. Scale up the training investment on **Modal** beyond the $44 SFT proof-of-concept (RLVR with length-efficiency reward + MoE router adaptation + higher-capacity pass-conditioned adapters + DSpark MTP distillation) so looped Flare is **both significantly smarter AND faster wall-clock per answer than stock `ds41-flare`**.

---

## 2. Native NVIDIA Flare Recurrent-Depth Architecture

NVIDIA Flare (`NVIDIA/flare-local-inference`) splits offline model preparation ("the kitchen": weight packaging, kernel selection, signing) from Python-free Rust serving ("the counter": precompiled SM120 kernels, static CUDA graphs, TP4 PCIe P2P/RO, DSpark K=7 adaptive verification).

### Required Flare Changes (`flare/`)

1. **Static Unrolled CUDA Graphs (`T=1`, `T=2`, optional `T=3`):**
   - `T=1`: identical to stock `L0–L39` (bit-exact when `T=1` skips adapters, ideal for low-latency / non-thinking `chat_template_kwargs.enable_thinking: false` API traffic).
   - `T=2`: static 52-layer unroll captured into a single CUDA graph:
     `L0–L23 → Anchor a → L24–L35[SWA slot 0] → EntryGate(a, h) → L24–L35[SWA slot 1 + Core LoRA] → [optional LoopCD] → L36–L39[+ Coda LoRA] → LM Head`
   - Route `T` per request via `extra_body` / `reasoning_effort` or model alias (`DeepSeek-V4.1-Flash` vs `DeepSeek-V4.1-Flash-Loop`) so trivial requests pay zero loop overhead.

2. **Isolated Per-Pass SWA KV Slots for `L24–L35` Only:**
   - `L0–L20` shared encoder KV cache is **untouched and reused** across all passes.
   - Allocate `T` independent 128-token sliding-window (SWA) KV rings for `L24–L35` only. Memory delta is negligible relative to `llm-hub`'s `54.2 GiB` live GPU KV pool (`15.47M` tokens).
   - Verify prefix-cache hashing (`98.8 GiB` host DRAM prefix cache) namespaces `L24–L35` SWA state by `(depth T, adapter_id)` while sharing `L0–L20` prefix blocks across `T=1` and `T=2`.

3. **Kitchen Packaging (`flare/packager/`):**
   - Load base `DeepSeek-V4.1-Flash-1017` + loop adapter (`loop.json`, `entry.safetensors`, `core/`, `coda/`, plus Tier 2+ router deltas and distilled DSpark head).
   - **Coda optimization:** For a dedicated looped package (or if `T=1` isn't needed on the same weights), merge Coda LoRA (`L36–L39`) directly into base weights for zero runtime GEMM cost. If dual-mode `T=1`/`T=2` is kept in one package, run Coda LoRA as a fused side-branch gated on `T > 1`.
   - Sign with a local publisher key (`flare-publisher-local.json`) so `ds41-flare-loop` passes Flare's cryptographic package check offline on `llm-hub`.

4. **DSpark K=7 MTP Protection (Critical for Flare Speed):**
   - Stock `ds41-flare` achieves `678 tok/s` C1 because DSpark drafts up to 7 tokens/step (`FLARE_MTP_DRAFT_TOKENS=7`, `FLARE_MTP_ALPHA=0.6`, acceptance 66–75% on new code, 94.5% on rewriting).
   - **Trap:** Stock DSpark was trained on 1-pass `L39` logits. If pass-2 shifts output probabilities, MTP acceptance will collapse and wipe out Flare's speed edge.
   - **Solution:** Measure MTP acceptance immediately on `R5-A@300` in Tier 1, then **distill the DSpark MTP draft head** against looped `L39` logits on Modal so acceptance stays near stock rates.

---

## 3. Investment Tiers (Modal Training + Flare Serving)

Each tier has a hard **go/no-go gate** before spending on the next tier.

### Tier 1 — Validate Flare Engine + Baseline Adapter (`~$150–$300` Modal)

**Objective:** Prove native looped Flare works at full CUDA-graph speed with `R5-A@300` (and verify DSpark MTP distillation) before investing in custom large-scale training.

- **Workstreams:**
  1. Port recurrent depth (`T=1` and `T=2` CUDA graphs + isolated SWA slots) into a forked `flare-local-inference` and package `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`R5-A@300`).
  2. Stand up an automated **eval harness** (`eval/`) covering:
     - LiveCodeBench v6 (33-problem split + 104-problem expanded split, 32k cap)
     - Non-coding production regression checks (tool-calling JSON schema validity, non-thinking `chat_template_kwargs.enable_thinking: false` instruction/formatting fidelity, and prompt-injection / unsafe tool-execution safety gate)
     - Speed & wall-clock harness (C1/C4/C8 decode tok/s, TTFT, DSpark MTP acceptance rate, mean `<think>` tokens, **total wall-clock seconds per solved problem**).
  3. Run a fast **1×–2× H200 Modal job** (`~$100–$200`):
     - Precompute frozen `L0–L20` states (`40 KB/token`) for a ~5k–10k mixed replay set (coding + tool-calling + JSON + general chat) onto a persistent Modal Volume.
     - Distill the **DSpark K=7 MTP head** on looped `R5-A@300` logits (`~$50–$100`).
     - Optionally run a 1,000-step mixed-replay SFT pass to confirm zero regression on tool-calling and non-thinking instruction/formatting fidelity.
  4. Validate on Modal 4-GPU first, then stage a rollback-safe `use-model-ds41-loop-flare.sh` profile for an owner-approved quiet-window benchmark on `llm-hub`.

- **Tier 1 Go/No-Go Gate (must pass before Tier 2):**
  - `T=1` mode is bit-exact (or `<1e-3` logit diff) and within `±2%` of stock `ds41-flare` tok/s.
  - `T=2` mode matches or beats Jason's `R5-A@300` accuracy (`≥84%` on LCB all33, `≥84%` on Hardest 13).
  - After DSpark MTP distillation, `T=2` single-stream decode is `≥450 tok/s` on `llm-hub` (vs `678` stock) so that `-27%` shorter `<think>` chains yield **equal or faster wall-clock time per answer** than stock `ds41-flare`.
  - Zero regressions on prompt-injection / unsafe tool-execution safety (`0/26` unsafe allows), tool-calling JSON schema validity, and non-thinking instruction/formatting fidelity.

---

### Tier 2 — Sweet Spot: Scaled Adapter + MoE Router Adaptation + RLVR (`~$1,000–$2,500` Modal)

**Objective:** Break far past the $44 SFT baseline in both **accuracy** and **token/wall-clock efficiency**, and make `T=2` and `T=3` scale monotonically instead of degrading at `T=3`.

- **Why this tier has the highest marginal ROI:**
  1. **Scale adapter capacity `35M → 300M–600M` params (`4×–8× H200` on Modal):**
     - Pin all consumer layers (`L21–L39`) in VRAM; stop starving the adapter to fit a single 96 GB card.
     - Increase Core/Coda LoRA rank (`r=64` or `r=128`) across attention, shared experts, and output projections.
     - **Pass-conditioned MoE router adaptation:** Add lightweight pass-indexed biases/LoRA to the MoE router gates in `L24–L35`. This allows pass 2 (and pass 3) to route tokens to **different specialist experts** than pass 1—doubling effective active expert diversity per token without adding routed expert weights.
     - **Pass-specific step embeddings & per-pass workspace gates:** Give pass 1 (draft), pass 2 (verify), and pass 3 (refine) distinct roles so `T=3` strictly improves over `T=2` (fixing `R5-A`'s `84.8% → 81.8%` drop at `T=3`).
  2. **Stage 1 — Scaled Mixed SFT (2,500–5,000 steps, `~$250–$450`):**
     - 30k–60k curated traces (hard competitive coding, SWE-bench / multi-file repo diffs, Olympiad math, multi-turn agentic tool use, long-context retrieval up to 32k–64k, plus 15% general chat/instruction replay) using precomputed `L0–L20` states on the Modal Volume.
     - Train jointly across randomized depth $T \in \{1, 2, 3\}$ with per-depth loss weighting.
  3. **Stage 2 — RLVR (GRPO / DAPO) with Length-Efficiency Reward (`~$600–$1,600`):**
     - Verifiable reward suites: LiveCodeBench + CodeContests unit tests, SWE-bench Verified/Lite patch-test verifiers, AIME/Omni-MATH verifiers, and synthetic/real tool-call & JSON-schema verifiers.
     - **Reward shaping:**
       `R = R_correctness − λ_len * max(0, tokens − target_budget) − λ_format * format_penalty`
     - Teaches the recurrent core to perform verification and backtracking inside latent hidden states rather than emitting verbose `<think>` loops—targeting **`-35%` to `-45%` `<think>` token reduction**.
  4. **Stage 3 — Final DSpark K=7 MTP Distillation (`~$100–$200`):**
     - Distill DSpark draft head on the post-RLVR looped logits across coding, agentic tool-use, JSON, and prose.

- **Tier 2 Target Outcomes:**
  - LiveCodeBench v6 (104-problem expanded suite): `+12–18 pts` over stock full-precision DS4.1-Flash (and `+25–30 pts` on Hard).
  - Monotonic depth scaling: `T=3 > T=2 > T=1` on hard coding/math/SWE tasks.
  - `-35%` to `-45%` fewer `<think>` tokens → **~15–25% faster wall-clock time per solved problem** than stock 1-pass `ds41-flare`, with ~40% lower KV cache footprint.
  - Measurable lift on SWE-bench Verified-mini and multi-step agentic tool/browser planning tasks with `0` safety regressions.

---

### Tier 3 — Frontier Custom (`~$5,000+` Modal)

**Objective:** Push the architecture to its ceiling for a bespoke local frontier model tailored to verne's exact coding, agentic, and production serving workloads.

- **Upgrades over Tier 2:**
  1. **Loop-span architectural sweep (`L21–L35` vs `L24–L35` vs staggered dual-loop):** Test looping 14–15 consumer layers (or two staggered 8-layer blocks) on `8× H200` / `8× B200` to maximize accuracy-per-millisecond.
  2. **Scale adapter to `1B–2B` params + selective shared-expert full fine-tuning** inside `L24–L35` (still `<0.4%` of 552B, keeping base routed experts frozen and Flare packaging compact).
  3. **Multi-domain long-horizon RLVR:** Full SWE-bench repo-level agent rollouts (sandboxed Docker test execution on Modal), multi-step tool-use / browser-planning verifiers, and 64k–128k long-context reasoning tasks.
  4. **Per-token adaptive halting (Ponder/Router Gate):** Train a learned halting gate with compute-penalized RLVR so boilerplate/syntax tokens exit at `T=1` while hard planning/branching tokens execute `T=2` or `T=3`. Prototype in vLLM first; only port to Flare if batched/bucketed CUDA graphs preserve >85% of static-graph throughput.

---

## 4. Sequencing & Risk Register

| Order | Milestone | Cost | Main Risk & Mitigation |
|---|---|---:|---|
| 1 | Freeze baseline evals (`ds41-flare` stock + `vllm_loop` `R5-A@300` reference on Modal) | ~$50 | Apples-to-oranges grading → lock exact LiveCodeBench `1e-6` float tolerance & seeds (`seed=42`, `temp=1.0`, `top_p=1.0`, 32k cap) |
| 2 | Fork NVIDIA Flare + implement `T=1`/`T=2` CUDA graphs & isolated SWA KV slots | $0 (eng) | Prefix-cache collision or SWA corruption → unit-test 1-pass bit-exactness & multi-turn KV isolation before any benchmark |
| 3 | Package `R5-A@300` for Flare + measure DSpark K=7 acceptance drop | ~$30 | MTP acceptance drop wipes out speed → run DSpark distillation on Modal (`~$75`) and re-measure |
| 4 | **Gate 1 review with verne** (approve Tier 2 spend & optional `llm-hub` quiet-window test) | — | Never swap live `llm-hub` without explicit owner approval |
| 5 | Tier 2: Modal `L0–L20` precompute → 300M–600M router-adapted SFT → RLVR + length reward → DSpark distill | ~$1k–$2.5k | Coding overfitting hurts non-coding API traffic → enforce 15% mixed replay + mandatory tool-schema, safety (`0/26`), and non-thinking formatting gate |
| 6 | **Gate 2 review & production cutover** on `llm-hub` (keeping `ds41-flare` stock for 1-command rollback) | — | Watchdog/RAM regression → test `use-model.sh` clean reload, verify `<350 GiB` host RAM, run all 9 `verify.py` + `rig-public` gates |
