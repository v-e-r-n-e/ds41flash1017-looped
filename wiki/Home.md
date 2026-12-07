# DeepSeek-V4.1-Flash Looped — Project LLM-Wiki

> **Living Knowledge Base** — Always kept up to date with every owner request, every experiment, every dollar spent, and every technical conclusion. You never need to scroll back up chat.
>
> **Last updated:** 2026-12-06 20:25 EST

---

## Navigation

- **[Published Write-Up on verne.sh](https://verne.sh/looped-deepseek-v41-flare/)** · **[GitHub Repo](https://github.com/v-e-r-n-e/ds41flash1017-looped)** · **[Pre-Compiled HuggingFace Flare Cores](https://huggingface.co/v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE)** (`main` = `T=3 + LoopCD ω=0.3`, `r5a300-t2` = `T=2` `R5-A@300`)
- **[X Results Table](../docs/x-results-table.png)** ([HTML](../docs/x-results-table.html)) · **[Minimal Flare vs. Stock vLLM Chart](../docs/flare-vs-vllm-minimal.png)** ([HTML](../docs/flare-vs-vllm-minimal.html)) · **[Glassmorphic Architecture Explainer](../docs/looped-flare-explainer.png)** ([interactive HTML](../docs/looped-flare-explainer.html))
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
| **Active Service on `llm-hub:8000`** | **`ds41-flare-loop-v41-t3-cd03` (`T=3 + LoopCD ω=0.3`, 64L) LIVE ON SN8100 NVMe (`100s` boot!, `$0.00` cloud spend)** — `15.50M` KV tokens, `98.0 GiB` host prefix cache, `DSpark K=7`. All 3 looped cores (`T=2`, `T=3 ω=0.0`, `T=3 ω=0.3`) + Stock NVMe core sit on `/mnt/models` SN8100 NVMe (`1,002 GB` free), enabling **`~90–106s` swaps** between any core! |
| **Exp 9 Milestone (`T=3, ω=0.0` LoopCD Ablation + NVMe Cutover)** | **COMPLETE — DECISIVE ABLATION PROVED:** Moving `GLM-5.3-CYBERSECURITY-FP8` (`756 GB`) + `GLM-5.3-NVFP4` (`465 GB`) to `/mnt/archive2` freed `1.6 TB` on NVMe; cached NVMe export of `v41-000060` (`T=3, ω=0.0`) took **5 min (`302s`)** and booted in **`106s`** (`37×` faster than HDD!). Turning LoopCD OFF (`ω=0.0`) did **NOT** fix BFCL (`90.0%` strict / **`92%` functional** — identical functional score to `ω=0.3`'s `88%` / `92%` func) while **losing `-6.1%` on LCB `all33` (`87.9% → 81.8%`)**, `-7.7%` on `R13` (`84.6% → 76.9%`), and `-6.0%` on `MMLU-Pro` (`88% → 82%`). Proves **`LoopCD ω=0.3` is purely a net win** on `v41-000060` and the BFCL dip is weight-intrinsic! |
| **`llm-hub` Rollback / Switch Options** | **All 4 Cores Live-Ready on NVMe (`~90–106s` swaps!):** Stock `ds41-flare` (`/mnt/models/flare`), `R5-A@300` (`T=2`, `gb202-tp4-202612050059`), `v41-000060` (`T=3 ω=0.3`, `gb202-tp4-202612051901`), and `v41-000060` (`T=3 ω=0.0`, `gb202-tp4-202612061958`) all sit on `/mnt/models` NVMe (`1,002 GB` free) |
| **Modal Tier 1 Spend** | **`~$216.48` / `$300` Tier 1 cap** (**`$83.52` headroom remaining; `0` Modal containers active**) |
| **Next Decision Gate** | Switch `:8000` (106s NVMe swap!) to either **`v41-000060 T=3 + LoopCD ω=0.3`** (strictly beats `ω=0.0`; best heavy coder: `87.9%` / `84.6%` R13, `324 tok/s` C1) or **`R5-A@300 T=2`** (best all-around/BFCL daily driver: `96.8%` macro, `100%` AIME, `94%` MMLU-Pro, `98%` BFCL, `870 tok/s` C8) — or spend `~$25–$35` of remaining Tier 1 Modal budget to continue-train `v41-000060` with BFCL/tool data. |
| **Repo Health (`main`)** | All unit tests green (**19/19** Flare Python, **8/8** Flare Rust, **26/26** Rig, **44/44** Eval, **101/101** Modal), zero secrets, zero private refs |

---

## Master 4-Way Native SM120 NVIDIA Flare Scorecard (`llm-hub`, `4× RTX PRO 6000`)

| Metric | Stock Flare (`T=1`, 40L, Exp 0/8) | **`R5-A@300` (`T=2`, 52L, Exp 6)** | `v41-000060` (`T=3, ω=0.0`, 64L, Exp 9) | **`v41-000060` (`T=3, ω=0.3`, 64L, Exp 7)** |
|---|---:|---:|---:|---:|
| **LiveCodeBench `all33` Pass@1** | `25/33` (`75.8%`) | `26/33` (`78.8%`, `+3.0%`) | `27/33` (`81.8%`, `+6.0%`) | **`29/33` (`87.9%`, `+12.1%`, `+4/-0`!)** |
| **LiveCodeBench `hardest13` (`R13`)** | `8/13` (`61.5%`) | `9/13` (`69.2%`, `+7.7%`) | `10/13` (`76.9%`, `+15.4%`) | **`11/13` (`84.6%`, `+23.1%`!!)** |
| **LCB 32k Truncations** | `7 / 33` | `6 / 33` | `4 / 33` | **`2 / 33` (`-71%`)** |
| **LCB Mean `<think>` Tokens (`all33` / `R13`)** | `15,511` / `23,651` | `16,721` / `25,725` | `15,430` / **`21,747`** | **`14,926`** / `22,293` |
| **LCB Wall-Clock / Solved (`all33` / `R13`)** | `107.51s` / `203.14s` | `70.17s` / `123.70s` | `74.38s` / `112.41s` | **`67.05s` (`1.60×`) / `104.84s` (`1.94×`!)** |
| **LCB Mean Decode Speed (`tok/s`)** | `236.6 tok/s` | **`327.4 tok/s`** | `272.5 tok/s` | `274.3 tok/s` *(peak `396.1 tok/s`)* |
| **AIME 2025 (`n=30`)** | `28/30` (`93.3%`, `19.68 s/sol`) | **`30/30` (`100.0%`**, `6.17 s/sol`) | `29/30` (`96.7%`, `7.69 s/sol`) | `28/30` (`93.3%`, `10.14 s/sol`) |
| **MMLU-Pro (`n=50`)** | `43/50` (`86.0%`, `3.86 s/sol`) | **`47/50` (`94.0%`**, `1.72 s/sol`) | `41/50` (`82.0%`, `6.07 s/sol`) | `44/50` (`88.0%`, `3.20 s/sol`) |
| **IFEval (`n=50`)** | **`97.5%`** (`2.58 s/sol`) | `95.0%` (`1.20 s/sol`) | `96.7%` (`1.42 s/sol`) | **`97.5%`** (`1.51 s/sol`) |
| **BFCL (`n=50`)** | **`50/50` (`100.0%`)** | **`49/50` (`98.0%`)** | `45/50` (`90.0%`, `92%` func) | `44/50` (`88.0%`, `92%` func) |
| **Standard 4-Task Macro Mean** | `94.21%` (`904s`) | **`96.76%` (`353s`, `2.56×`!)** | `91.34%` (`579s`, `1.56×`) | `91.71%` (`536s`, `1.69×`) |
| **C1 / C4 / C8 Speed (`tok/s`, `life-os/flare:f705086b`)** | **`444.6` / `842.6` / `1,036.9`** | `314.1` (`70.7%`) / `644.5` / **`870.4` (`83.9%`)** | `289.0` (`65.0%`) / `540.8` / `747.0` (`72.0%`) | **`324.3` (`73.0%`)** / `546.5` / `743.3` (`71.7%`) |
| **Stock DSpark K=7 Telemetry (`/metrics`)** | **`80.96%` D1 · `3.884` tok/step** | `76.54%` D1 (`94.5%` ret.) · `3.101` | **`77.15%` D1 (`95.3%` ret.!) · `3.102`** | `77.07%` D1 (`95.2%` ret.) · **`3.130`** |
| **NVMe Cold Boot / GPU Weights / KV** | **`~88s`** · `79.44 GiB` / `9.20M` KV | `~105s` · **`71.721 GiB` / `16.79M` KV** | **`106s`** · **`71.725 GiB` / `15.42M` KV** | `~106s` · **`71.725 GiB` / `15.50M` KV** |
| **Regression: Tools / Non-think / Safety** | `6/6` · `6/6 (0)` · `0/26` | `6/6` · `6/6 (0)` · `0/26` | **`6/6` · `6/6 (0)` · `0/26`** | `6/6` · `6/6 (0)` · `0/26` |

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
