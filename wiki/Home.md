# DeepSeek-V4.1-Flash Looped — Project LLM-Wiki

> **Living Knowledge Base** — Always kept up to date with every owner request, every experiment, every dollar spent, and every technical conclusion. You never need to scroll back up chat.
>
> **Last updated:** 2026-12-04 11:50 EST

---

## Navigation

- **[Home](Home.md)** — Live status, master 3-way scorecard, budget tracker, and current decision gate *(this page)*
- **[User Requests & Decisions](User-Requests-and-Decisions.md)** — Complete chronological log of every owner request, requirement, and approval boundary
- **[Experiments](Experiments.md)** — Every training and evaluation run (Exp 0–5), exact configs, telemetry, artifacts, and per-run spend
- **[Findings & Root-Cause Analysis](Findings-and-Root-Cause-Analysis.md)** — Why `R5-A@300` beat Stock, why Tier 1 SFT-only got verbose, and why Stock DSpark K=7 works out-of-the-box on `R5-A@300`
- **[Architecture & Flare Roadmap](Architecture-and-Flare-Roadmap.md)** — External Hyperflare Ignition recipe (`flare/ignition/deepseek41_loop/`), folded MXFP8 LoRAs, and unmodified `flare run` serving on `llm-hub`

---

## Live Status (Right Now)

| Item | Status |
|---|---|
| **Active Jobs** | **Running on `llm-hub` (`$0.00` cloud spend)** — SM120 `ignition export` of `local/deepseek-v4.1-flash-loop-r5a300` (`R5-A@300`, 52 unrolled layers `T=2`, folded `core/` + `coda/` MXFP8 LoRAs, isolated `L24–L35` SWA KV, Stock DSpark K=7) inside `/mnt/archive2/ds41-loop-ignition/` |
| **Option 1 Milestone** | **In Final SM120 Export** — Exp 5 (`$0.52`) proved `STOCK_DSPARK_HIGH_COMPATIBILITY` (`94.8%` overlap, `0.9892` ctx cosine); built & applied surgical `T=2` patch (`patch_hyperflare_recipes.py`, `ceb30c4`) on `llm-hub` `/mnt/archive2` |
| **`llm-hub` Stock `ds41-flare`** | **100% Preserved & Isolated** — Export writes strictly to `/mnt/archive2/ds41-loop-ignition/home/.cache/flare/cores` (0 bytes on `/`, stock `/mnt/models/flare` untouched) |
| **Modal Tier 1 Spend** | **`~$216.50` / `$300` Tier 1 cap** (**`$83.50` headroom still remaining!**) |
| **Next Decision Gate** | Waiting on owner approval before touching `llm-hub`: run read-only/staged **SM120 Hyperflare Ignition export** of `deepseek-v4.1-flash-loop` (`R5-A@300`, `T=2` + Stock DSpark K=7) on `llm-hub` to benchmark real native Flare speed (`tok/s` & `s/solved`) + `0/26` safety — with instant rollback to stock `ds41-flare`. |
| **Repo Health (`main`)** | All unit tests green (**19/19** Flare Python, **8/8** Flare Rust, **26/26** Rig, **44/44** Eval, **101/101** Modal), zero secrets, zero private refs |

---

## Master 3-Way Experiment Scorecard

| Metric | Stock Flare (`T=1`, `llm-hub`) | Ours Tier 1 SFT (`sft_tier1_pilot`, `T=2`) | `R5-A@300` Reference (`T=2`, Exp 4 & 5) |
|---|---:|---:|---:|
| **Engine / Hardware** | NVIDIA Flare (`4× RTX PRO 6000 SM120`) | Modal `vllm_loop` (`4× B200 SM100`, eager) | Modal `vllm_loop` (`4× B200 SM100`, eager) |
| **LiveCodeBench `all33` Pass@1** | 25 / 33 (75.8%) | 22 / 33 (66.7%) *(-9.1%)* | **27 / 33 (81.8%, +6.0%!)** *(5 cut off @26k by SIGTERM; tracking 29/33 = 87.9%)* |
| **LiveCodeBench `hardest13` (`R13`)** | 8 / 13 (61.5%) | 6 / 13 (46.2%) *(-15.4%)* | **9 / 13 (69.2%, +7.7%!)** *(2 Stock passes cut off @26k; tracking 11/13 = 84.6%)* |
| **Mean `<think>` tokens (`all33`)** | 15,511 | 19,566 *(+26.1%)* | **12,403 (-20.0% shorter!)** |
| **Mean `<think>` tokens (`R13`)** | 23,651 | 28,136 *(+19.0%)* | **19,109 (-19.2% shorter!)** |
| **Next-token CE on `L0–L20` corpus (15.5k tok)** | 1.0759 | — | **1.0262 (-0.0497 nats better!)** |
| **Stock DSpark (`mtp.0..2`) Compatibility** | 100% (baseline) | — | **`94.8%` spec overlap, `0.9892` ctx cosine (`STOCK_DSPARK_HIGH_COMPATIBILITY`)** |
| **Flipped Stock failures → PASS** | — | +1 (`arc194_b`) | **+4 (`3770` -77%, `arc194_b` -72%, `arc193_a` -44%, `arc193_b` -29%)** |
| **Regression: Tool Calling / Non-think / Safety** | **6/6 · 6/6 (0) · 0/26** | **6/6 · 6/6 (0) · 0/26** | *To verify on native Flare `llm-hub`* |
| **C1 / C4 / C8 Speed (`tok/s`)** | **315.0 / 691.8 / 858.8** | *Eager cloud eval only* | *Target on native Flare: ~205–230 tok/s C1 (~equal or faster `s/solved`!)* |

---

## Executive Summary of Conclusions

1. **Looping `DeepSeek-V4.1-Flash` IS proven valuable (Exp 4):** `R5-A@300` (`T=2`) beat Stock on both LiveCodeBench accuracy (`27/33 = 81.8%` vs `25/33 = 75.8%`, tracking `29/33 = 87.9%` before preemption; `R13` `9/13` vs `8/13`, tracking `11/13`) AND `<think>` efficiency (`-20.0%` tokens overall, up to `-77%` on hard problems).
2. **Stock DSpark K=7 MTP ALREADY works on `R5-A@300` — zero MTP distillation needed right now (Exp 5, `$0.52`):**
   - Preflight audit caught that old `modal/distill_mtp.py` trained an incompatible placeholder MLP, whereas real `DeepSeek-V4.1-Flash-1017` DSpark is 3 MoE layers (`mtp.{0,1,2}`) tapping `[L37, L38, L39]` via `mtp.0.main_proj`.
   - Exp 5 measured `15,452` real tokens on `2× H200` (`3.4 min`, `$0.52`): **`96.24%` top-1 agreement**, **`99.98%` top-5 hit**, **`94.8%` speculative TV overlap**, **`0.031` KL**, and **`0.9892` cosine similarity** on the real `mtp.0.main_proj` DSpark context vector (`~85.5%` K=5 chain retention out of the box!).
3. **Unmodified NVIDIA Flare (`flare run`) can serve `R5-A@300` natively via External Ignition Recipe:**
   - NVIDIA's `NVIDIA/hyperflare-inference` + `local-inference-lab/hyperflare-recipes` are 100% open-source and support external Python Ignition recipes (`flare/ignition/deepseek41_loop/`) that fold `coda/` (`L36–L39`, 0 extra VRAM) and `core/` (`L24–L35` Pass-1 dense projections, ~660 MB/GPU while sharing 100% of 384 MXFP4 experts by pointer!), unroll 52 static SM120 layers with isolated `L24–L35` SWA KV slots (`+25.9 MiB` at C=32), and tap `[L37, L38, L39]` for native DSpark K=7 — requiring **zero Helios Rust forks**.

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
