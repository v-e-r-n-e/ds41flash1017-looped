# `modal/` — Modal Training, Distillation & Isolated A/B Eval Suite

Owned by `modal-trainer`. Implements Tiers 1–2 Modal pipelines for `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`1bae0e1088993b9b82de08f59de5be5a34e42170`) and `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`R5-A@300`) with strict budget caps, VRAM verification, `--dry-run`, `--max-steps`, and zero committed secrets.

## Files

| File | Tier | Purpose |
|---|---:|---|
| `_sdk.py` | Shared | Safe Modal SDK loader (avoids local `modal/` package shadowing; provides offline dry-run stubs). |
| `config.py` | Shared | Exact HF/Flare pins, `DS41_ARCH` (`4 * 5120 * 2 = 40,960 B/tok` L20 state), hard tier caps (`TIER1_MAX_USD=$300`, `TIER2_MAX_USD=$2500`), secret-leak scanner. |
| `cost.py` | Shared | Modal H200 (`$4.54+$0.25=$4.79/hr`) & B200 (`$6.25+$0.30=$6.55/hr`) estimator, hard budget & `--tier2-approved` guardrails, per-GPU VRAM budget verifier (including ~188.8 GiB host-RAM Engram accounting). |
| `volume_stage.py` | Tier 1 | Resumable CPU-only stager caching pinned base weights & loop adapter onto Modal Volume `dsv41-weights` via `huggingface_hub[hf_xet]>=1.0.0` (`HF_XET_HIGH_PERFORMANCE=1`) with fast size+mtime/HF-verified manifests (plus opt-in parallel `--verify-sha256`). |
| `precompute_l20.py` | Tier 1 | Single-GPU (`1× H200`) layer-streamed frozen `L0–L20` (`40 KiB/tok`) precompute onto `dsv41-l20-cache`, sharded & resumable, enforcing `≥15%` `general_instruct` replay. |
| `distill_mtp.py` | Tier 1 | DSpark `K=7` MTP head Top-K KL + CE distillation against looped `R5-A@300` `L39` logits across coding, tool-use, JSON, and prose (with local synthetic forward/backward smoke test). |
| `weights_io.py` | Shared | Blockwise FP8 (`weight_scale_inv`) & OCP MXFP4 (E2M1+UE8M0) dequantizers, 196B Engram CPU offload wrapper, on-the-fly `QuantizedFrozenLinear`, and canonical `vllm_loop` + `flare/packager/package_loop.py` adapter checkpoint exporter. |
| `models.py` | Tier 1 & 2 | Tier 1 pilot (`r=16`, ~35M–70M params) and Tier 2 scaled (`r=64–128` → `307M–593M` params) pass-conditioned Core/Coda LoRA, MoE router adaptation (`L24–L35`), zero-init 4-stream RMSNorm EntryGate, step embeddings, LoopCD-Hidden, and bit-exact `T=1` stock parity. |
| `train_sft.py` | Tier 1 & 2 | Resumable looped SFT trainer supporting BOTH fast **Tier 1 custom looped pilot** (`--tier 1`, `1×–2× H200`, 300–600 steps, `~$40–$55` inside `≤ $300` cap) AND **Tier 2 scaled** (`--tier 2 --tier2-approved`, `4×–8× H200`, `≤ $2,500`), exporting `vllm_loop` + `flare/packager` checkpoints to `/vol/checkpoints/<run>/adapter/`. |
| `train_rlvr.py` | Tier 2 | `4×–8× H200` GRPO/DAPO RLVR trainer gated behind `--tier2-approved` with subprocess Python unit-test + JSON/tool-schema verifiers, frozen SFT reference KL penalty, and `R = R_correctness - λ_len * max(0, tokens - target_budget) - λ_format * format_penalty`. |
| `eval_runner.py` | Tier 1 | Isolated `4× B200`/`4× H200` Modal A/B runner for `stock_vllm` (pure `vllm>=0.34.0`, `T=1`), `vllm_loop` (zero-fork `dsv41_loop` plugin with `--adapter-path` for custom `/vol/checkpoints/...` or staged `R5-A@300`), and `stock`/`flare_loop` (SM120/SM121 workstation reference), with persistent `dsv41-eval-results` (`/vol/results`), `inspect-ai`/`inspect-evals`, and guaranteed `SIGTERM` → `SIGKILL` teardown. |
| `tests/` | All | Automated `unittest` suite covering dry-runs, budget caps, VRAM checks, secret hygiene, synthetic forward/backward smoke tests, zero-`NotImplementedError` Tier 1 checks, and end-to-end mocked server eval lifecycles. |

## Estimated Cost & VRAM Table

Rates include GPU compute + conservative container CPU/RAM overhead (`H200`: `$4.79/hr`, `B200`: `$6.55/hr`, CPU staging: `$0.95/hr`, Volume storage: `$0.15/GB-mo`).

| Tier | Workload | Hardware | Est. Wall Hrs | GPU-Hrs | Peak VRAM / GPU | Est. USD |
|---|---|---|---:|---:|---:|---:|
| **Tier 1** | `volume_stage.py` | CPU (16 vCPU, 64 GiB) | 1.5 | 0.0 | — | $24.17 (incl. 7d storage) |
| **Tier 1** | `precompute_l20.py` (5k–10k mixed replay) | `1× H200` (141 GB) | 12.0 | 12.0 | 73.4 GB / 141 GB | $71.48 |
| **Tier 1** | `distill_mtp.py` (Phase A `4× H200` 1h + Phase B `1× H200` 12h) | `4×` → `1× H200` | 13.0 | 16.0 | 84.1 / 43.1 GB | $76.64 |
| **Tier 1** | `eval_runner.py` (A/B stock vs `vllm_loop` vs Flare) | `4× B200` (720 GB) | 3.0 | 12.0 | 97.4 GB / 180 GB | $78.60 |
| **Tier 1 Total** | **Hard Cap: `$300.00`** | | | **40.0** | | **$250.89 (`≤ $300`)** |
| **Tier 2** | `precompute_l20.py` (30k–60k traces) | `2× H200` | 18.0 | 36.0 | 45.8 GB / 141 GB | $256.44 |
| **Tier 2** | `train_sft.py` (3,500 steps, 450M adapter) | `4× H200` | 18.0 | 72.0 | 104.8 GB / 141 GB | $344.88 |
| **Tier 2** | `train_rlvr.py` (1,200 GRPO/DAPO steps) | `8× H200` | 30.0 | 240.0 | 87.4 GB / 141 GB | $1,149.60 |
| **Tier 2** | Post-RLVR `distill_mtp.py` (final K=7 MTP) | `2× H200` | 14.0 | 28.0 | 33.1 GB / 141 GB | $134.12 |
| **Tier 2 Total** | **Hard Cap: `$2,500.00` (Gated `--tier2-approved`)** | | | **376.0** | | **$1,885.04 (`≤ $2,500`)** |

## Local Verification & Dry-Run Commands (Zero Cloud Spend)

```bash
# Run full unit test & synthetic forward/backward smoke suite
python3 -m unittest discover -s modal/tests -v

# Dry-run every Modal app locally
python3 modal/volume_stage.py --dry-run
python3 modal/precompute_l20.py --dry-run
python3 modal/distill_mtp.py --dry-run
python3 modal/train_sft.py --tier 1 --dry-run
python3 modal/train_sft.py --dry-run
python3 modal/train_rlvr.py --dry-run
python3 modal/eval_runner.py --profile stock_vllm --gpu B200 --dry-run
python3 modal/eval_runner.py --profile vllm_loop --loop-depth 2 --gpu B200 --dry-run
python3 modal/eval_runner.py --profile vllm_loop --loop-depth 2 --adapter-path /vol/checkpoints/sft_tier2/final --gpu B200 --dry-run
python3 modal/eval_runner.py --profile flare_loop --loop-depth 2 --use-distilled-mtp --dry-run

# Local synthetic forward/backward smoke tests
python3 modal/precompute_l20.py --local-smoke --max-steps 3
python3 modal/distill_mtp.py --local-smoke --max-steps 25
python3 modal/train_sft.py --local-smoke --max-steps 20
python3 modal/train_rlvr.py --local-smoke --max-steps 20
```

> **Guardrail:** Live cloud launches are blocked by default until owner approval is granted (`DS41_ALLOW_PAID_MODAL=1`), Modal Secrets (`hf-token`) are configured, and Tier 2 jobs additionally require `--tier2-approved`.
