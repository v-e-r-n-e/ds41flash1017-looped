# Technical Context: `llm-hub`, Flare Baseline & Upstream References

Snapshot extracted from `~/dev/tools/life-os` on **2026-12-03** (commit `b85232c1` + working tree). Do not hardcode secrets from `life-os`; read-only reference only.

---

## 1. `llm-hub` Hardware & Live Serving State

- **GPUs:** 4× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120` / `gb202`), **384 GB total VRAM** (96 GB/card, 300 W board power), PCIe P2P / Relaxed Ordering (`RO=1`) / Resizable BAR (`ForceP2P=0x11`).
- **CPU & Host RAM:** 64-core Zen 5 Threadripper PRO, 384 GiB ECC DDR5 RAM (~`188.8 GiB` RAM-resident Engram tables + `112 GiB` Flare host prefix cache = `98.8 GiB` usable / `196,222` slots + `~57 GiB` free host RAM).
- **Storage:** `/mnt/models` (`483 GiB` free as of 2026-11-28), `/home/llm-hub/hf-cache` (already holds `deepseek-ai/DeepSeek-V4.1-Flash-1017` snapshot), `/mnt/archive1` & `/mnt/archive2` (`7.3 TiB` free each).
- **Co-resident services (must not be disrupted or starved):**
  - `:8000` Main LLM (`DeepSeek-V4.1-Flash`, canonical served name)
  - `:8002` Qwen3-ASR-1.7B Hybrid INT8 (CPU, 48 threads, `0 MiB` GPU VRAM, ~430 ms release→final)
  - `:8012` Parakeet-0.6B INT8 sherpa-onnx (CPU, `0 MiB` GPU VRAM)
  - `:8003` Polisher proxy (`Dictator` cleanup; uses `chat_template_kwargs.enable_thinking`)
  - `:8040` `Buddy` kids' voice companion proxy
  - `rig-public` (LiteLLM proxy, public entry, Gatus status page)

---

## 2. Pinned Runtime Configurations (from `life-os/ops/rig/ds41/`)

### Live NVIDIA Flare (`flare.env`, live since 2026-11-27)
```bash
FLARE_IMAGE=ghcr.io/local-inference-lab/flare@sha256:d3ae301eb499dfbf5c143aa2447d59c388a4e3bfe1b5f6a9977efc1c205729db
FLARE_REPO=local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE
FLARE_REVISION=1a828e726b79adef9a686afd66a588567e20d96c   # 496.7 GiB on /mnt/models/flare
FLARE_MODEL=DeepSeek-V4.1-Flash
FLARE_CONTEXT=1048576
FLARE_MAX_CONCURRENCY=32
FLARE_MTP_DRAFT_TOKENS=7
FLARE_MTP_BUDGET=128
FLARE_MTP_ALPHA=0.6
FLARE_SCHEDULER_POLICY=throughput
FLARE_MEMORY_LIMIT=-1G
FLARE_PREFIX_CACHE_MEMORY=112G
FLARE_HOME=/mnt/models/flare
```
- **Live GPU KV pool:** `54.2 GiB` (`15,466,496` KV tokens, `120,832` pages, `1,464` snapshot slots).
- **Important caveats:**
  - `--prefix-cache-disk` is kept OFF (requires `io_uring_setup`, blocked by Docker default seccomp).
  - `--lossless-kv-compression` (`ZKV1`/`GKV1`) is omitted on revision `1a828e72` (exported without codec layout).
  - Flare requires `chat_template_kwargs.enable_thinking` (not `thinking`).

### Rollback vLLM (`runtime.env`)
```bash
DS41_IMAGE=sha256:82026313c47ce64d7c803dc09b2eaf4e9e13c611f5fb53ba78cf36018d5fc000
DS41_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1017
DS41_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170
DS41_MODEL=DeepSeek-V4.1-Flash
DS41_CONTEXT=131072
DS41_SPECULATION='{"method":"dspark","num_speculative_tokens":7,"draft_tensor_parallel_size":4,"attention_backend":"B12X","draft_sample_method":"greedy","rejection_sample_method":"standard","enable_adaptive_verification":true}'
```

---

## 3. Verified `llm-hub` Baselines to Beat / Protect

From `life-os/ops/rig/ds41/README.md` (2026-11-27, after PCIe P2P/RO + CPU ASR migration + `throughput` + `MTP_ALPHA=0.6`):
- **Cold prefill:** 10K = `35,366 tok/s` (`0.28 s` TTFT); 41K = `35,391 tok/s` (`1.16 s` TTFT)
- **Matched 1,024-token coding A/B:**
  - C1 Tetris: `678.3 tok/s` decode (`653.4` e2e, `59 ms` TTFT)
  - C1 Python B+ tree: `561.0 tok/s` decode
  - C4 aggregate: `935.9 tok/s` (`299.0`/user)
  - C8 aggregate: `1,195.5 tok/s` (`207.0`/user)
  - C16 aggregate (earlier `default` policy): `909.3 tok/s` (`131.0` med/user)
- **DSpark K=7 draft acceptance (vLLM 1017 reference):** prose `16–19%`, new code `66–75%`, rewriting `94.5%`, JSON `42–44%`.
- **Mandatory rig health gates before declaring a profile healthy:**
  - `ops/rig/ds41/verify.py` (9 gates)
  - `rig-polisher.sh verify`
  - `rig-public.sh verify` (11 gates)
  - Simultaneous `:8000` / `:8002` / `:8012` checks

---

## 4. Upstream Looped DeepSeek-V4.1 & Flare References

- **Blog post:** https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/ (Dec 1, 2026, Jason Titus)
- **Adapter weights (HF):** `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`R5-A@300`, `R5-A@250`, `R4-B'@200`; `loop.json`, `entry.safetensors`, `core/`, `coda/`)
- **Trainer & zero-fork vLLM plugin (`vllm_loop`):** `jasontitus/mlx-stq-trainer`
- **Eval kit & LiveCodeBench splits (`bench_data/`):** `jasontitus/dsv41-loop-eval`
- **LoopCD paper (Apple):** arXiv:2610.02185 (Loop-wise Contrastive Decoding; `ω=0.0` best on FP GPUs, `ω=0.3` rescues low-bit quants)
- **NVIDIA Flare Rust runtime:** `NVIDIA/flare-local-inference` / `ghcr.io/local-inference-lab/flare`

---

## 5. verne's Standing Rules (from `life-os`)

1. **`llm-hub` is a render target:** Code is committed in `life-os` and pushed via `ops/deploy/sync-rig.sh`; never hand-edit files on `llm-hub`.
2. **Explicit approval required** before flipping live checkpoint, quant, or serving engine on `llm-hub`.
3. **Bulk/experimental work yields to live household use** (`Majordomo`, `Dictator`, `Buddy`).
4. **Compare apples-to-apples:** Measure workload-specific delivered throughput, acceptance rate, AND wall-clock seconds per solved problem—never substitute synthetic peak numbers.
