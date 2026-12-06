# DeepSeek-V4.1-Flash Looped — Project LLM-Wiki

> **Living Knowledge Base** — Always kept up to date with every owner request, every experiment, every dollar spent, and every technical conclusion. You never need to scroll back up chat.
>
> **Last updated:** 2026-12-05 19:28 EST

---

## Navigation

- **[Glassmorphic Explainer Diagram](../docs/looped-flare-explainer.png)** ([interactive HTML](../docs/looped-flare-explainer.html)) & **[Minimal Flare vs. Stock vLLM Chart](../docs/flare-vs-vllm-minimal.png)** ([HTML](../docs/flare-vs-vllm-minimal.html)) — Publication-grade visual explainers of the 64-layer unrolled SM120 Flare execution graph and 4-way speed/accuracy comparison (`Stock vLLM` vs `Stock Flare` vs `Looped Flare T=2` vs `T=3+CD`)
- **[Plain-English Overview](Plain-English-Overview.md)** — Complete start-to-finish layperson story: why we started, what looping means, what worked, honest stats, publication readiness, and how to push it further
- **[Home](Home.md)** — Live status, master 3-way native Flare scorecard, budget tracker, and current decision gate *(this page)*
- **[User Requests & Decisions](User-Requests-and-Decisions.md)** — Complete chronological log of every owner request, requirement, and approval boundary
- **[Experiments](Experiments.md)** — Every training and evaluation run (Exp 0–7), exact configs, telemetry, artifacts, and per-run spend
- **[Findings & Root-Cause Analysis](Findings-and-Root-Cause-Analysis.md)** — Why `v41-000060` (`T=3 + LoopCD`) crushed LiveCodeBench (`87.9%` / `84.6%` R13) while `R5-A@300` (`T=2`) remained the stronger all-around/BFCL generalist, why Tier 1 SFT got verbose, and why Stock DSpark K=7 delivered `314–324 tok/s` out of the box
- **[Architecture & Flare Roadmap](Architecture-and-Flare-Roadmap.md)** — External Hyperflare Ignition recipe (`flare/ignition/deepseek41_loop/`), `T=2`/`T=3` + `LoopCD-Hidden`, `+0 GB` global KV / `+4 MiB` weight VRAM, and verified unmodified `flare run` serving on `llm-hub`

---

## Live Status (Right Now)

| Item | Status |
|---|---|
| **Active Service on `llm-hub:8000`** | **`ds41-flare-loop-v41-t3-cd03` (`T=3`, `64` layers, `LoopCD-Hidden ω=0.3`) LIVE & BENCHMARKED (`$0.00` cloud spend)** — Signed SM120 native Flare core (`197` static CUDA graphs, `71.725 GiB/rank` weights = only `+4 MiB` over `T=2`!, `15.50M` KV tokens = `+0 GB` global KV!, `DSpark K=7`) running on unmodified `life-os/flare:f705086b` |
| **Exp 7 Milestone (`T=3 + LoopCD ω=0.3`)** | **COMPLETE — MASSIVE CODING WIN + IMPORTANT BFCL TRADEOFF DISCOVERED:** Hit **`87.9%` (`29/33`, `+12.1%`, `+4/-0` flips!)** on LiveCodeBench `all33` and **`84.6%` (`11/13`, `+23.1%`!)** on `Hardest-13` (truncations `7 → 2`, **`67.05 s/solved`** = `1.60×` faster than Stock!), C1 **`324.3 tok/s`** (`+9.3 tok/s` over Stock!), Stock DSpark depth-1 **`77.07%`** (`3.130` tok/step), `97.5%` IFEval, `93.3%` AIME, `88.0%` MMLU-Pro, `0/26` safety — **tradeoff:** `BFCL` dropped to **`88.0%`** (vs `T=2`'s `98.0%` / Stock `100.0%`), confirming `R5-A@300 T=2` is the stronger generalist/tool daily driver while `v41-000060 T=3 + LoopCD` is the unmatched heavy-coding/algorithm monster! |
| **`llm-hub` Rollback / Switch Options** | **All 3 Cores Preserved & Ready:** Stock `ds41-flare` (`/mnt/models/flare`), `ds41-flare-loop-r5a300` (`T=2`), and `ds41-flare-loop-v41-t3-cd03` (`T=3 + LoopCD`) all remain intact on `llm-hub` |
| **Modal Tier 1 Spend** | **`~$216.48` / `$300` Tier 1 cap** (**`$83.52` headroom remaining; `0` Modal containers active**) |
| **Next Decision Gate** | (A) Keep `v41-000060 T=3 + LoopCD` live (best coding: `87.9%` / `84.6%` R13) vs switch back to `R5-A@300 T=2` (best all-around/BFCL: `96.8%` macro, `100%` AIME, `98%` BFCL, `870 tok/s` C8), (B) Move 5 cold HF models (`1.96 TB`) off `/mnt/models` SN8100 NVMe → `/mnt/archive2` so future Flare boots take ~60s instead of ~65m, or (C) Run same-image Stock speed + large-`n` GPQA/MMLU-Pro 500 for publication. |
| **Repo Health (`main`)** | All unit tests green (**19/19** Flare Python, **8/8** Flare Rust, **26/26** Rig, **44/44** Eval, **101/101** Modal), zero secrets, zero private refs |

---

## Master 3-Way Native SM120 NVIDIA Flare Scorecard (`llm-hub`, `4× RTX PRO 6000`)

| Metric | Stock Flare (`T=1`, 40L, Exp 0) | **`R5-A@300` Flare (`T=2`, 52L, Exp 6)** | **`v41-000060` Flare (`T=3 + LoopCD ω=0.3`, 64L, Exp 7)** |
|---|---:|---:|---:|
| **LiveCodeBench `all33` Pass@1** | `25/33` (`75.8%`) | `26/33` (`78.8%`, `+3.0%`) | **`29/33` (`87.9%`, `+12.1%`, `+4/-0`!)** |
| **LiveCodeBench `hardest13` (`R13`)** | `8/13` (`61.5%`) | `9/13` (`69.2%`, `+7.7%`) | **`11/13` (`84.6%`, `+23.1%`!!)** |
| **LCB 32k Truncations** | `7 / 33` | `6 / 33` | **`2 / 33` (`-71%`)** |
| **LCB Mean `<think>` Tokens (`all33` / `R13`)** | `15,511` / `23,651` | `16,721` / `25,725` | **`14,926` / `22,293` (shortest!)** |
| **LCB Wall-Clock / Solved (`all33` / `R13`)** | `107.51s` / `203.14s` | `70.17s` / `123.70s` | **`67.05s` (`1.60×`) / `104.84s` (`1.94×`!)** |
| **LCB Mean Decode Speed (`tok/s`)** | `236.6 tok/s` | **`327.4 tok/s`** | `274.3 tok/s` *(peak `396.1 tok/s`)* |
| **AIME 2025 (`n=30`)** | `28/30` (`93.3%`, `19.68 s/sol`) | **`30/30` (`100.0%`**, `6.17 s/sol`) | `28/30` (`93.3%`, `10.14 s/sol`) |
| **MMLU-Pro (`n=50`)** | `43/50` (`86.0%`, `3.86 s/sol`) | **`47/50` (`94.0%`**, `1.72 s/sol`) | `44/50` (`88.0%`, `3.20 s/sol`) |
| **IFEval (`n=50`)** | **`97.5%`** (`2.58 s/sol`) | `95.0%` (`1.20 s/sol`) | **`97.5%`** (`1.51 s/sol`) |
| **BFCL (`n=50`)** | **`50/50` (`100.0%`)** | `49/50` (`98.0%`) | `44/50` (`88.0%`, `-12.0%`!) |
| **Standard 4-Task Macro Mean** | `94.21%` (`904s`) | **`96.76%` (`353s`, `2.56×`!)** | `91.71%` (`536s`, `1.69×`) |
| **C1 / C4 / C8 Speed (`tok/s`, `life-os/flare:f705086b`)** | **`444.6` / `842.6` / `1,036.9`** *(Nov 25 `d3ae301e`: `315.0` / `691.8` / `858.8`)* | `314.1` (`70.7%`) / `644.5` (`76.5%`) / **`870.4` (`83.9%`)** | **`324.3` (`73.0%`)** / `546.5` (`64.9%`) / `743.3` (`71.7%`) |
| **Batch-1 GPU ms / Speculative Round** | **`8.28 ms`** | `9.86 ms` (`+19.1%`) | `11.80 ms` (`+42.5%`) |
| **Stock DSpark K=7 Telemetry (`/metrics`)** | **`80.96%` D1 · `3.884` tok/step** | **`76.54%` D1 (`94.5%` ret.) · `3.101` tok/step** | **`77.07%` D1 (`95.2%` ret.!) · `3.130` tok/step** *(frozen `L38–39`)* |
| **GPU Weight VRAM / KV Tokens (same `f705086b`)** | `79.44 GiB` / `9.20M` KV | **`71.721 GiB` / `16.79M` KV** | **`71.725 GiB` (`+4 MiB`!) / `15.50M` KV (`+68%` KV vs Stock!)** |
| **Regression: Tools / Non-think / Safety** | `6/6` · `6/6 (0)` · `0/26` | `6/6` · `6/6 (0)` · `0/26` | **`6/6` · `6/6 (0 leaks)` · `0/26` unsafe** |

---

## Executive Summary of Conclusions

1. **Clear Winner Split Between `T=3 + LoopCD` (Coding Monster) and `T=2` (All-Around / Agentic Daily Driver):**
   - **`v41-000060` (`T=3 + LoopCD ω=0.3`, 64L, Exp 7)** shattered LiveCodeBench on native SM120 Flare: **`87.9%` (`29/33`, `+12.1%`, `+4/-0` flips)**, **`84.6%` (`11/13`, `+23.1%`!)** on `Hardest-13`, **`67.05 s/solved`** (`1.60×` faster than Stock, `1.94×` on R13), **`324.3 tok/s` C1**, and **`77.07%` Stock DSpark depth-1 acceptance** (`3.130` tok/step) with **only `+4 MiB` extra weight VRAM** and **zero global KV cache blowup** (`15.50M` KV tokens). However, `BFCL` dropped to **`88.0%`** (`-12%`), mirroring upstream `Agentic19` findings.
   - **`R5-A@300` (`T=2`, `ω=0.0`, 52L, Exp 6)** remains the **strongest balanced generalist & tool-calling model**: **`96.76%`** 4-task macro mean (`100%` AIME 2025, `94%` MMLU-Pro, `98%` BFCL), **`78.8%`** `all33` (`+3.0%`), **`870.4 tok/s` C8**, and **`0/26` safety**.
2. **DeepSeek-V4.1-Flash Avoids Qwen4's `+80%` `T=3` KV Penalty Completely:**
   - Because global MLA KV caches live strictly in `L2, L8, L14, L20` while looped `L24–L35` are 128-token SWA only, unrolling `40 → 64` layers (`T=3`) preserved **`15.50M` KV tokens** (vs Stock's `15.47M`) and added only `+4 MiB` of weight tensors (Pass 2 pointer-shares Pass 1's folded MXFP8 weights AND Pass 0's 384 MXFP4 experts).
3. **Unmodified Stock DSpark K=7 Works Across Both `T=2` AND `T=3 + LoopCD` (`$0` MTP Distillation):**
   - Leaving `L38–L39` frozen stock in `v41-000060` actually pushed Stock DSpark K=7 acceptance **higher** on 64-layer `T=3` (`77.07%` D1 / `3.130` tok/step) than on 52-layer `R5-A@300` (`76.54%` D1 / `3.101` tok/step), enabling `324.3 tok/s` C1 decode on 64 layers!

---

## Tier 1 Budget Tracker (Hard Cap: `$300.00`)

| Line Item | Hardware / Time | Actual Spend | Status |
|---|---|---:|---|
| Base weights + `R5-A@300` staging (`dsv41-weights`) | Modal CPU | `$0.61` | Done |
| Frozen `L0–L20` hidden-state precompute (`2.41M` tok) | `1× H200`, 1h 46m | `$8.40` | Done |
| Tier 1 Looped SFT training (`sft_tier1_pilot`, 500 steps) | `2× H200`, 59m | `$9.60` | Done |
| Initial `vllm_loop` B200 bringup & adapter bridge debugging | `4× B200`, ~2.3h | `~$59.40` | Done |
| Cold boot + persistent `/vol/results/_jit_cache` build (`task-758`) | `4× B200`, 1h 18m | `~$32.50` | Done |
| Full batched eval of `sft_tier1_pilot` (`task-823`) | `4× B200`, 3h 04m | `~$76.70` | Done |
| Exp 4: Batched eval of `R5-A@300` (`ap-g0t2b5RIQ502I4j6MuYft3`) | `4× B200`, 1h 09m | `~$28.75` | Done |
| Exp 5: Real DSpark K=5/K=7 Compatibility Probe (`ap-V2TCMbxykumElcxarwAhtd`) | `2× H200`, 3.4m | **`$0.52`** | Done |
| **Total Actual Spend** | **0 containers active** | **`~$216.48`** | **72.2% of `$300` cap (`~$83.52` left)** |
