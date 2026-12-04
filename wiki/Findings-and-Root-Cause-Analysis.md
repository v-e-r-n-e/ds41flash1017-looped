# Findings & Root-Cause Analysis

> Plain-English + technically grounded conclusions from every experiment. Updated whenever new data lands.

[← Back to Home](Home.md)

---

## 1. What Went Wrong in Tier 1 (`sft_tier1_pilot`) — Why We Didn't Get an Immediate Massive Boost

### The Short Version
Our Tier 1 looped model **did not get dumber** — it got **too chatty inside `<think>`**.
- On every LiveCodeBench problem where it finished thinking before the 32,768-token cutoff, it went **22 / 22 (100.0% PASS)** (compared to Stock's `25 / 26 = 96.2%`), and it even solved one hard problem (`arc194_b`) that Stock couldn't finish.
- It also passed **100%** of production regression checks (`6/6` tools, `6/6` non-thinking with `0` leaks, `0/26` unsafe tool calls) and went **14 / 14 (100%)** on the AIME 2025 questions that finished before the HTTP client timeout.
- **100% of our 11 LiveCodeBench failures (`11 / 11`) were 32,768-token truncations** — the model ran out of tokens while still thinking and never reached the Python code block. On average, its `<think>` chains were **+26.1% longer** than Stock (`19,566` vs `15,511` tokens), which knocked out 4 problems (`abc389_g`, `abc397_g`, `arc192_e`, `3674`) that Stock had finished in 14k–23k tokens.

### The 4 Concrete Root Causes

1. **Pure SFT teaches imitation of long chains — never conciseness.**
   - In Tier 1, we trained with standard cross-entropy SFT loss on `nvidia/OpenCodeReasoning` traces, which are already long, rambling chain-of-thought logs.
   - Cross-entropy SFT has **zero reward signal** saying: *"You now have 2× internal depth (`L21–L36` looped twice) — pack more reasoning into each hidden state and emit FEWER `<think>` tokens."*
   - Without RLVR (correctness reward + `<think>` length penalty) or distillation onto deliberately compressed reasoning traces, SFT alone has no reason to shorten `<think>`.

2. **Tiny Tier 1 training budget (`1.75M` tokens, `500` steps, `$9.60` compute) on a `552B` model.**
   - We intentionally kept Tier 1 tiny (`59 min` on `2× H200`) to stay inside our proof-first `$300` cap.
   - `500` steps is enough for a zero-initialized loop entry gate (`alpha = 0 → learned`) to wake up smoothly without breaking the base model — which is why loss dropped cleanly (`0.9724 → 0.3390`) and safety stayed `0/26` — but it is far too small to fundamentally re-teach a 552B reasoning model how to compress 20k-token planning chains into latent recursion.

3. **Frozen MoE routers (`0.01%` of parameters adapted).**
   - In Tier 1, only `62.82M` parameters (`r=32` LoRA + loop entry/coda norms) were trainable; all 384 routed experts and **all MoE router gates stayed 100% frozen**.
   - When the hidden state loops back into `L21` for Pass 2 (`T=2`), the frozen routers cannot easily distinguish Pass 2 from Pass 1, so they route Pass 2 through mostly the same experts rather than dedicating Pass 2 to verification/compression.

4. **Lightly-trained `T=2` distribution shift causes "second-guessing" inside `<think>`.**
   - A lightly adapted looped state has slightly higher token entropy on hard edge cases. For a DeepSeek-style reasoning model, slightly higher uncertainty triggers more self-checking loops in text (*"Wait, let me double-check this case..."*), adding 5k–10k extra `<think>` tokens — which pushes borderline hard problems (14k–23k on Stock) past the 32,768 cutoff.

---

## 2. Why Running `R5-A@300` (Exp 4) Next Is the Exact Right Diagnostic

Running `R5-A@300` (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`) on the **identical** Modal `4× B200` `vllm_loop` container and `all33` harness answers two critical questions for `~$50`:

| Exp 4 (`R5-A@300`) Outcome | What It Proves | Best Next Move |
|---|---|---|
| **`R5-A@300` beats Stock** (e.g., `≥ 27/33` & `< 14k` think tok) | 1. Our `vllm_loop` serving stack is 100% bug-free.<br>2. Looping `DeepSeek-V4.1-Flash` genuinely works — the gap in Exp 3 was purely our SFT-only Tier 1 training recipe. | Immediately consider **DSpark K=7 MTP distillation + native NVIDIA Flare packaging** on `R5-A@300` (or Tier 2 RLVR to push even further). |
| **`R5-A@300` ties or loses to Stock** (e.g., `≤ 25/33` or longer `<think>`) | Either the published gain doesn't reproduce under apples-to-apples locked grading, OR `vllm_loop` itself has a serving/scaling discrepancy we need to inspect before spending another dime. | **Stop Tier 2 spend** (`$1,000–$2,500` saved) and audit `vllm_loop` vs `R5-A@300` weights before deciding if looping is worth pursuing at all. |

---

## 3. Infrastructure & Engineering Lessons Learned

- **NVIDIA Flare GPU architecture lock:** `ghcr.io/local-inference-lab/flare` (`gb202`) targets **`SM120`/`SM121`** workstation GPUs (`llm-hub` RTX PRO 6000 Blackwell Max-Q), NOT Modal datacenter `B200` (`SM100`) or `H200` (`SM90`). Use Modal `vllm_loop` for accuracy evals and `llm-hub` Flare for production serving & speed evals.
- **Pure-PyTorch `deepseek_v41` + Triton speedup:** `DeepSeek-V4.1-Flash-1017` is not in HuggingFace `transformers`. Our custom pure-PyTorch loader + fused Triton MXFP4 grouped GEMM + Sinkhorn kernels sped up `2× H200` training by **57×** (`6.7 min/step` → `6.8 s/step`, `515 tok/s`).
- **Batching eager `vllm_loop` on `4× B200`:** Because `vllm_loop` disables CUDA graphs (`--enforce-eager`), decode is Python-dispatch-bound (~200 ms/step). With **9.1M FP8 KV cache tokens** available on `4× B200`, raising `--lcb-concurrency` from `6` → `33` jumped throughput **7×** (`25.2` → `178.2 tok/s`) at `0.3–0.7%` KV utilization, saving ~$95 per eval run.
- **Persistent SM100 JIT cache (`/vol/results/_jit_cache`):** Copying `/root/.cache/{flashinfer,vllm}` + `/root/.triton` to/from Modal Volume cut `4× B200` boot time from **58 min → ~32 min** while avoiding FUSE file-lock contention across TP4 workers.
- **`inspect_ai` non-streaming timeout caveat:** `inspect_ai`'s OpenAI client uses `stream=False` with a 600s HTTP timeout; on `~5 tok/s/stream` eager `vllm_loop`, long-thinking AIME problems (>3,000 tok) time out and retry. Run `inspect_evals` against fast **NVIDIA Flare** (315 tok/s) rather than slow eager `vllm_loop`.
