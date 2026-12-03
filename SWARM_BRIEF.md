# Neon Swarm Kickoff Brief — `ds41flash1017-looped`

Paste or point a fresh `/swarm` coordinator in `~/dev/models/ds41flash1017-looped` at this file.

---

## Mission

Implement native recurrent-depth looping for `deepseek-ai/DeepSeek-V4.1-Flash-1017` on **NVIDIA Flare** (preserving static CUDA graphs, PCIe P2P/RO, and DSpark K=7 speculative decode) and build the **Modal** training/distillation/eval pipeline for Tiers 1–3 described in `PLAN.md`, targeting verne's `llm-hub` rig (`4× RTX PRO 6000 Blackwell Max-Q`).

Read `CONTEXT.md` and `PLAN.md` in full before spawning workers.

---

## Hard Safety & Budget Guardrails

1. **NEVER touch live `llm-hub` (`ssh llm-hub@llm-hub`, `use-model.sh`, `sync-rig.sh`, or Docker containers on the rig) without verne's explicit approval.** All `rig/` scripts are written and unit-tested locally here first.
2. **Enforce Tier 1 budget cap (`≤ $300` Modal spend) until Gate 1 passes and verne approves Tier 2 (`$1,000–$2,500`).** Every Modal app must accept `--dry-run`, `--max-steps`, and log estimated GPU-hours/cost before launching multi-GPU jobs.
3. **Never commit secrets, Modal tokens, HF tokens, or Flare private signing keys.** Use Modal Secrets and `.env` (gitignored).
4. **Preserve rollback parity:** Any `llm-hub` profile must keep canonical model ID `DeepSeek-V4.1-Flash`, `chat_template_kwargs.enable_thinking`, and coexist cleanly alongside stock `ds41-flare` and `ds41-flash`.

---

## Recommended Swarm Roster (5 Workers)

Spawn authors with `workspace: "share"` (clean per-worker working copies) and verifiers/readers with `workspace: "inherit"`.

### 1. `flare-engine` (`workspace: "share"`)
- **Owns:** `flare/`
- **Job:**
  - Clone/inspect `NVIDIA/flare-local-inference` (and check exact compatibility with `ghcr.io/local-inference-lab/flare` / `DeepSeek-V4.1-Flash-1017-FLARE` revision `1a828e72`).
  - Inspect `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`loop.json`, `entry.safetensors`, `core/`, `coda/`) and `jasontitus/mlx-stq-trainer/vllm_loop` to capture the exact mathematical contract (4-stream HyperConnection anchor, zero-init workspace entry gate, `L24–L35` Core LoRA, `L36–L39` Coda LoRA, LoopCD-Hidden `ω`, per-pass SWA KV slot isolation).
  - Implement:
    1. Per-pass 128-token SWA KV slot allocation for `L24–L35` (while sharing `L0–L20` encoder KV untouched).
    2. Static CUDA graph unrolling for `T=1` (bit-exact stock) and `T=2` (and parameterized `T=3` for Tier 2).
    3. Request-level depth routing (`reasoning_effort` / `extra_body.loop_depth` / model alias).
    4. Kitchen packager script (`flare/packager/`) that merges/bundles adapter weights + signs with a local publisher key (`flare-publisher-local.json`).
- **Done for Tier 1 when:** Unit tests prove `T=1` numerical parity against stock, `T=2` matches `vllm_loop` reference logits (`max_abs_diff < 1e-2` BF16) on a synthetic/real prompt, and a Docker image + packager script build cleanly.

### 2. `modal-trainer` (`workspace: "share"`)
- **Owns:** `modal/`
- **Job:**
  - Build clean, resumable Modal apps (`modal/volume_stage.py`, `modal/precompute_l20.py`, `modal/distill_mtp.py`, `modal/train_sft.py`, `modal/train_rlvr.py`):
    - **Volume staging:** Cache `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`1bae0e1088993b9b82de08f59de5be5a34e42170`) and `sliderforthewin/Looped-DeepSeek-V4.1-Flash` on a Modal Volume (`dsv41-weights`).
    - **Frozen L20 state precompute:** Single-GPU (`H200`) job saving `40 KB/token` Layer-20 states to a Modal Volume (`dsv41-l20-cache`) for fast iteration.
    - **Tier 1 DSpark K=7 MTP distillation:** Distill the DSpark draft head against looped `R5-A@300` logits on mixed coding + tool-use + prose + JSON prompts so Flare's speculative decode acceptance stays high.
    - **Tier 2 scaled trainer (ready behind Gate 1):** `4×–8× H200` PyTorch/FSDP trainer supporting:
      - `300M–600M` pass-conditioned Core/Coda LoRA (`r=64–128`)
      - **Pass-conditioned MoE router adaptation** (pass-indexed router bias/LoRA in `L24–L35`)
      - Randomized depth training $T \in \{1, 2, 3\}$ with step embeddings
      - **GRPO / DAPO RLVR** with verifiable unit-test rewards + length-efficiency penalty.
- **Done for Tier 1 when:** `modal/volume_stage.py`, `modal/precompute_l20.py`, and `modal/distill_mtp.py` pass dry-run/unit tests and have clear cost estimates + launch commands; Tier 2 SFT + RLVR scaffolding is tested on a tiny synthetic batch.

### 3. `eval-harness` (`workspace: "share"`)
- **Owns:** `eval/`
- **Job:**
  - Build a unified, reproducible benchmark & regression suite (`eval/run_eval.py`) that can target any OpenAI-compatible endpoint (Modal `vllm_loop`, Modal Flare, or `llm-hub` after approval):
    - **Coding accuracy:** LiveCodeBench v6 (33-problem split matching `jasontitus/dsv41-loop-eval` with `1e-6` float tolerance, `seed=42`, `temp=1.0`, `top_p=1.0`, `32,768` cap, `--effort high`, plus the 104-problem expanded split).
    - **Wall-clock & speed telemetry:** C1 / C4 / C8 decode tok/s, TTFT, mean `<think>` tokens, **wall-clock seconds per solved problem**, and DSpark K=7 draft acceptance rate (matching `ops/rig/ds41/bench_concurrency.py` & `benchmark.py --acceptance`).
    - **Non-coding production regression gates:** Tool-calling JSON schema validity, non-thinking (`chat_template_kwargs.enable_thinking: false`) instruction/formatting fidelity, and prompt-injection / unsafe tool-execution safety checks (`0/26` unsafe allows).
  - Produce side-by-side comparison tables (`eval/report.py`) comparing Stock Flare vs `vllm_loop` vs Looped Flare (pre- and post-MTP distillation).
- **Done for Tier 1 when:** Harness runs cleanly against a mock/reference endpoint, unit tests pass, and `modal/eval_runner.py` can spin up isolated 4-GPU Modal A/B runs on demand.

### 4. `rig-ops` (`workspace: "share"`)
- **Owns:** `rig/`
- **Job:**
  - Prepare drop-in candidate files for `~/dev/tools/life-os/ops/rig/` (without modifying `life-os` yet):
    - `rig/flare-loop.env` & `rig/flare-publisher-local.json.tmpl`
    - `rig/use-model-ds41-loop-flare.sh` (mirrors `use-model-ds41-flare.sh` safety checks: PCIe P2P/RO check, `≥291 GiB` host RAM check after stopping previous Engram container, `FLARE_MEMORY_LIMIT=-1G`, `FLARE_PREFIX_CACHE_MEMORY=112G`, `FLARE_MTP_ALPHA=0.6`, `FLARE_SCHEDULER_POLICY=throughput`, `--served-model-name DeepSeek-V4.1-Flash`).
    - `rig/use-model-ds41-loop-vllm.sh` (fallback vLLM `dsv41_loop` profile mounting existing `/home/llm-hub/hf-cache` snapshot for instant zero-re-download comparison).
    - `rig/test_ds41_loop_profiles.py` (unit tests matching `ops/rig/tests/test_ds41_flare.py`).
    - `rig/CUTOVER_RUNBOOK.md` (exact watchdog pause, deploy, `verify.py`, `rig-public.sh verify`, and 1-command rollback to `ds41-flare`).
- **Done for Tier 1 when:** All scripts pass `bash -n`, `shellcheck` (if installed), and pytest unit tests locally.

### 5. `verifier` (`workspace: "inherit"`)
- **Owns:** Independent math/spec verification, code review, and integration checks across `flare/`, `modal/`, `eval/`, `rig/`.
- **Job:**
  - Cross-check `flare-engine`'s loop math & KV-slot indexing against `jasontitus/mlx-stq-trainer` and `sliderforthewin/Looped-DeepSeek-V4.1-Flash`.
  - Verify `modal-trainer` cost estimates, gradient checkpointing / VRAM budgets, and zero secret leaks.
  - Run all unit tests across all four directories after merging worker branches, and compile the **Gate 1 Readiness Report** for verne before any cloud spend >$50 or any `llm-hub` swap.

---

## Execution Order

1. **Wave 1 (Parallel):** Spawn `flare-engine`, `modal-trainer`, `eval-harness`, `rig-ops` simultaneously.
2. **Wave 2 (Verify & Integrate):** `verifier` reviews all 4 tracks; coordinator merges into `main` in `~/dev/models/ds41flash1017-looped`.
3. **Wave 3 (Tier 1 Modal Run — ask verne to confirm spend ≤$300):** Stage volume → run `vllm_loop` reference vs Looped Flare A/B on Modal → distill DSpark MTP head → re-eval.
4. **Gate 1 Decision:** Present comparison table (`Stock Flare` vs `vllm_loop` vs `Looped Flare + MTP Distill`) to verne for approval of:
   - Quiet-window test on `llm-hub`, and/or
   - Launching Tier 2 (`$1,000–$2,500` MoE router adaptation + RLVR + length reward).
