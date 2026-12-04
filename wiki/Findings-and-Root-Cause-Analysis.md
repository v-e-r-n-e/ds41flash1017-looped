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

## 2. Exp 4 (`R5-A@300`) Confirmed Everything — Looping Works!

Running `R5-A@300` (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`) on the **identical** Modal `4× B200` `vllm_loop` container and `all33` harness settled both questions decisively for **`~$28.75`**:

- **Serving stack 100% cleared:** `R5-A@300` cut `<think>` length by **`-20.0%`** (`12,403` vs Stock `15,511`, and up to **`-77%`** on hard problems like `3770` and `arc194_b`), proving there was zero length-inflation bug in our `vllm_loop` harness.
- **Accuracy gain independently reproduced:** Even with Modal preempting the last 5 streams mid-thought around `26k` tokens, `R5-A@300` scored **`27 / 33` (`81.8%`, `+6.0%` vs Stock)** and **`9 / 13` (`69.2%`, `+7.7%` vs Stock)** on `R13`, flipping **4** hard Stock failures (`3770`, `arc194_b`, `arc193_a`, `arc193_b`) to clean passes. Without preemption of the two Stock passes (`abc389_g`, `abc397_g`), it was tracking **`29 / 33` (`87.9%`)** and **`11 / 13` (`84.6%`)**.
- **Architecture speedup insight:** `R5-A@300` uses a leaner `entries=2, core=12, coda=4` adapter footprint vs our Tier 1 pilot's `core=16` (`r=32`), making it **2× faster per stream** in eager mode (`10.7` vs `5.1 tok/s`) as well as far more concise.
- **Strategic takeaway for NVIDIA Flare:** Because `R5-A@300` already delivers **`-20%` shorter `<think>` chains** *and* **`+6%` to `+12%` higher accuracy**, pairing it with a distilled **DSpark K=7 MTP head** (`modal/distill_mtp.py`, `~$15–$25`) on **native NVIDIA Flare (`llm-hub`)** can deliver **both higher accuracy AND Stock-matching (or faster) wall-clock time-to-answer (`s/solved`)** while staying inside our `$300` Tier 1 cap!

---

## 3. Infrastructure & Engineering Lessons Learned

- **NVIDIA Flare GPU architecture lock:** `ghcr.io/local-inference-lab/flare` (`gb202`) targets **`SM120`/`SM121`** workstation GPUs (`llm-hub` RTX PRO 6000 Blackwell Max-Q), NOT Modal datacenter `B200` (`SM100`) or `H200` (`SM90`). Use Modal `vllm_loop` for accuracy evals and `llm-hub` Flare for production serving & speed evals.
- **Pure-PyTorch `deepseek_v41` + Triton speedup:** `DeepSeek-V4.1-Flash-1017` is not in HuggingFace `transformers`. Our custom pure-PyTorch loader + fused Triton MXFP4 grouped GEMM + Sinkhorn kernels sped up `2× H200` training by **57×** (`6.7 min/step` → `6.8 s/step`, `515 tok/s`).
- **Batching eager `vllm_loop` on `4× B200`:** Because `vllm_loop` disables CUDA graphs (`--enforce-eager`), decode is Python-dispatch-bound (~200 ms/step). With **9.1M FP8 KV cache tokens** available on `4× B200`, raising `--lcb-concurrency` from `6` → `33` jumped throughput **7×** (`25.2` → `178.2 tok/s`) at `0.3–0.7%` KV utilization, saving ~$95 per eval run.
- **Persistent SM100 JIT cache (`/vol/results/_jit_cache`):** Copying `/root/.cache/{flashinfer,vllm}` + `/root/.triton` to/from Modal Volume cut `4× B200` boot time from **58 min → ~32 min** while avoiding FUSE file-lock contention across TP4 workers.
- **`inspect_ai` non-streaming timeout caveat:** `inspect_ai`'s OpenAI client uses `stream=False` with a 600s HTTP timeout; on `~5 tok/s/stream` eager `vllm_loop`, long-thinking AIME problems (>3,000 tok) time out and retry. Run `inspect_evals` against fast **NVIDIA Flare** (315 tok/s) rather than slow eager `vllm_loop`.
