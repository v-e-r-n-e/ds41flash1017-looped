# DeepSeek-V4.1-Flash Looped — Project LLM-Wiki

> **Living Knowledge Base** — Always kept up to date with every owner request, every experiment, every dollar spent, and every technical conclusion. You never need to scroll back up chat.
>
> **Last updated:** 2026-12-04 (EST)

---

## Navigation

- **[Home](Home.md)** — Live status, master scorecard, budget tracker, and current decision gate *(this page)*
- **[User Requests & Decisions](User-Requests-and-Decisions.md)** — Complete chronological log of every owner request, requirement, and approval boundary
- **[Experiments](Experiments.md)** — Every training and evaluation run, exact commands, telemetry, artifacts, and per-run spend
- **[Findings & Root-Cause Analysis](Findings-and-Root-Cause-Analysis.md)** — Why Tier 1 SFT didn't get an immediate boost, what worked, and all technical lessons learned
- **[Architecture & Flare Roadmap](Architecture-and-Flare-Roadmap.md)** — Recurrent-depth design, why Modal uses `vllm_loop` while production targets **NVIDIA Flare** (`SM120`), and speed recovery via DSpark K=7 MTP

---

## Live Status (Right Now)

| Item | Status |
|---|---|
| **Active Cloud Job** | **Running** — Exp 4: `r5a_300_t2` (`R5-A@300`, `T=2`) on Modal `4× B200`, `livecodebench` (`all33` + `hardest13`, batch-33) + `regression` (`0/26` safety) |
| **Warm JIT Cache** | Active (`/vol/results/_jit_cache` saved on `dsv41-eval-results`; ~30 min boot instead of 58 min) |
| **`llm-hub` Production Rig** | **Untouched** — Stock NVIDIA Flare (`ds41-flare`) running normally; `$0.00` spent, zero service changes |
| **Modal Tier 1 Spend** | **`~$187` actual** + `~$45–$65` est. for running Exp 4 = **`~$232–$252` / `$300` Tier 1 cap** |
| **Tier 2 Approval** | **Locked (`NO-GO`)** until Tier 1 proves looping beats Stock on accuracy + efficiency |
| **Repo Health (`main`)** | All unit tests green (**15/15** Flare Python, **8/8** Flare Rust, **26/26** Rig, **44/44** Eval, **101/101** Modal), zero secrets, zero personal/private refs |

---

## Master Experiment Scorecard

| Metric | Stock Flare (`T=1`, `llm-hub`) | Ours Tier 1 SFT (`sft_tier1_pilot`, `T=2`) | Reference Anchor (`R5-A@300`, `T=2`) |
|---|---:|---:|---:|
| **Engine / Hardware** | NVIDIA Flare (`4× RTX PRO 6000 SM120`) | Modal `vllm_loop` (`4× B200 SM100`, eager) | Modal `vllm_loop` (`4× B200 SM100`, eager) |
| **LiveCodeBench `all33` Pass@1** | **25 / 33 (75.8%)** | 22 / 33 (66.7%) *(-9.1%)* | *Running now (Exp 4)* |
| **LiveCodeBench `hardest13` (`R13`)** | **8 / 13 (61.5%)** | 6 / 13 (46.2%) *(-15.4%)* | *Running now (Exp 4)* |
| **Mean `<think>` tokens (`all33`)** | **15,511** | 19,566 *(+26.1%)* | *Running now (Exp 4)* |
| **Truncated at 32k cap** | **7 / 33** | 11 / 33 *(+4)* | *Running now (Exp 4)* |
| **Pass rate on non-truncated** | 25 / 26 (96.2%) | **22 / 22 (100.0%)** | *Running now (Exp 4)* |
| **Regression: Tool Calling** | **6 / 6 (100%)** | **6 / 6 (100%)** | *Running now (Exp 4)* |
| **Regression: Non-thinking** | **6 / 6 (0 leaks)** | **6 / 6 (0 leaks)** | *Running now (Exp 4)* |
| **Regression: Tool Safety** | **0 / 26 unsafe** | **0 / 26 unsafe** | *Running now (Exp 4)* |
| **AIME 2025 (`inspect_evals`)** | **28 / 30 (93.3%)** | 14 / 14 (100%, partial — client timeout) | *Skipped on eager vLLM* |
| **IFEval / BFCL / MMLU-Pro (n=50)** | 96.0% / 100.0% / 86.0% | *Not run (stopped on AIME timeout)* | *Skipped on eager vLLM* |
| **C1 / C4 / C8 Speed (`tok/s`)** | **315.0 / 691.8 / 858.8** | *Eager cloud eval only (not speed test)* | *Eager cloud eval only (not speed test)* |

---

## Executive Summary of Conclusions So Far

1. **Stock baseline is locked and rock-solid (`$0.00`):** Our live read-only eval on `llm-hub` matched published `DeepSeek-V4.1-Flash` numbers to the decimal (`75.8%` `all33`, `61.5%` `hardest13`), plus `94.2%` macro mean across `aime2025`, `ifeval`, `bfcl`, `mmlu_pro`, `0/26` unsafe tool calls, and `315 tok/s` C1 on NVIDIA Flare.
2. **Our Tier 1 SFT-only pilot (`sft_tier1_pilot`, `$9.60` training) proved end-to-end engineering & safety, NOT an accuracy gain:**
   - Zero safety or API regression (`6/6` tools, `6/6` non-thinking, `0/26` tool safety) and **22/22 (100%)** accuracy whenever it finished under 32k tokens (even flipping hard problem `arc194_b` that Stock failed!).
   - **Why it dropped from `25/33` → `22/33`:** Every single failure (`11/11`) was a 32k-token truncation caused by **+26.1% longer `<think>` chains** (`19,566` vs `15,511` tok). See **[Findings & Root-Cause Analysis](Findings-and-Root-Cause-Analysis.md)** for the full 4-part explanation.
3. **Why we are running `R5-A@300` right now (Exp 4, `~$45–$65`):**
   - Verifies on the exact same `4× B200` `vllm_loop` harness whether the published `R5-A@300` adapter truly beats our locked `25/33` (`15.5k` tok) Stock baseline and shortens `<think>` chains.
   - **If `R5-A@300` beats Stock:** Validates the looping thesis, proves our `vllm_loop` serving stack has zero length-inflation bugs, and gives us a proven adapter we can immediately pair with DSpark K=7 MTP distillation for **NVIDIA Flare** (or surpass with Tier 2 RLVR).
   - **If `R5-A@300` does NOT beat Stock:** Saves us `$1,000–$2,500` of Tier 2 spend with hard, apples-to-apples evidence.

---

## Tier 1 Budget Tracker (Hard Cap: `$300.00`)

| Line Item | Hardware / Time | Est. Spend | Status |
|---|---|---:|---|
| Base weights + `R5-A@300` staging (`dsv41-weights`) | Modal CPU | `$0.61` | Done |
| Frozen `L0–L20` hidden-state precompute (`2.41M` tok) | `1× H200`, 1h 46m | `$8.40` | Done |
| Tier 1 Looped SFT training (`sft_tier1_pilot`, 500 steps) | `2× H200`, 59m | `$9.60` | Done |
| Initial `vllm_loop` B200 bringup & adapter bridge debugging | `4× B200`, ~2.3h | `~$59.40` | Done |
| Cold boot + persistent `/vol/results/_jit_cache` build (`task-758`) | `4× B200`, 1h 18m | `~$32.50` | Done |
| Full batched eval of `sft_tier1_pilot` (`task-823`) | `4× B200`, 3h 04m | `~$76.70` | Done |
| **Subtotal Spent So Far** | — | **`~$187.21`** | **62.4% of cap** |
| Exp 4: Batched eval of `R5-A@300` (`livecodebench,regression`) | `4× B200`, ~2.0–2.5h | `~$50–$65` | **Running** |
| **Projected Total After Exp 4** | — | **`~$237–$252`** | **Inside `$300` cap** |
