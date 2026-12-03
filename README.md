# ds41flash1017-looped

Native **NVIDIA Flare** recurrent-depth looping + scaled **Modal** post-training (SFT → MoE router adaptation → RLVR → DSpark K=7 MTP distillation) for `deepseek-ai/DeepSeek-V4.1-Flash-1017` targeting verne's `llm-hub` inference rig (4× RTX PRO 6000 Blackwell Max-Q, 384 GB VRAM).

## Start here

- [PLAN.md](PLAN.md) — Architecture, Flare native loop implementation, Modal training pipeline, and the three investment tiers (`Tier 1: $150–$300`, `Tier 2: $1,000–$2,500`, `Tier 3: $5,000+`) with go/no-go acceptance gates.
- [SWARM_BRIEF.md](SWARM_BRIEF.md) — Ready-to-run Neon `/swarm` coordinator brief, worker roster, workspace layout, and parallel workstreams.
- [CONTEXT.md](CONTEXT.md) — Exact `llm-hub` hardware/runtime pins, `flare.env` / `runtime.env` baselines, upstream repos, and non-negotiable household serving guardrails.

## Directory layout

```text
flare/   NVIDIA Flare Rust runtime fork/patches + custom signed package builder ("kitchen" & "counter")
modal/   Modal apps for L0–L20 frozen-state precompute, SFT/RLVR training, DSpark MTP distillation, and 4-GPU A/B evals
eval/    Matched LiveCodeBench, SWE/coding, tool-use, Majordomo auto-approver, and tok/s wall-clock benchmarks
rig/     Candidate ops/rig profiles (use-model-ds41-loop-flare.sh, flare-loop.env) staged here before PR/sync to life-os
```
