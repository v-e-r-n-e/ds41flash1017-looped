# ds41flash1017-looped

**Native SM120 NVIDIA Flare recurrent-depth looping (`T=2` and `T=3 + LoopCD-Hidden`) for `DeepSeek-V4.1-Flash-1017` (552B MoE) — zero Rust forks, `+4 MiB` extra weights for `T=3`, `95.2%` unmodified Stock DSpark K=7 retention, and `100s` NVMe cold boots.**

- **Full write-up & raw reproducible JSON logs:** [verne.sh/looped-deepseek-v41-flare](https://verne.sh/looped-deepseek-v41-flare/)
- **Pre-compiled `gb202-tp4` Flare cores (`100s` boot, zero compilation):** [huggingface.co/v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE](https://huggingface.co/v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE) (`main` = `T=3 + LoopCD`, `r5a300-t2` = `T=2`)
- **Living technical wiki:** [wiki/Home.md](wiki/Home.md) · [Plain-English Overview](wiki/Plain-English-Overview.md) · [Experiments Log](wiki/Experiments.md)

![Fig 1 — Speed vs Hard Coding Frontier](docs/chart-1-frontier.png)

![Fig 2 — Throughput, Stock DSpark K=7 Retention & KV Capacity](docs/chart-2-speed.png)

![Fig 3 — Hard Coding vs Generalist & Tool Use](docs/chart-3-accuracy.png)

---

## Key Results (4× RTX PRO 6000 Blackwell Max-Q, Same Hardware)

- **1.9×–2.4× faster than Stock `T=1` vLLM (~30× faster than eager `vllm_loop`):** Even 64-layer **`T=3 + LoopCD (ω=0.3)`** runs at **`324.3 tok/s` C1 / `743.3 tok/s` C8** (vs Stock vLLM's `169.0` C1 / `359.2` C8 and eager `vllm_loop`'s `~10.7 tok/s` C1).
- **Big hard-coding lift (`v41-000060`, `T=3 + LoopCD ω=0.3`):** LiveCodeBench `all33` climbs **`75.8% → 87.9%`** (`+12.1 pp`, `+4/-0` flips), `Hardest-13` climbs **`61.5% → 84.6%`** (`+23.1 pp`), 32k truncations drop **`7 → 2`**, and wall-clock per solved problem drops **`107.5s → 67.1s`** (`1.60×` faster).
- **Clear specialization split:** **`R5-A@300` (`T=2`, 52L)** is the stronger generalist & tool-calling daily driver (**`96.8%`** 4-task macro: **`100%` AIME 2025, `94%` MMLU-Pro, `98%` BFCL**, **`870.4 tok/s` C8**), while **`v41-000060` (`T=3 + LoopCD ω=0.3`, 64L)** dominates hard coding but trades `BFCL` (`88%` strict / `92%` functional).
- **Controlled `ω=0.0` vs `ω=0.3` ablation:** Turning `LoopCD` off (`ω=0.0`) did **not** fix BFCL (`90%` strict / `92%` functional) while losing `-6.1 pp` on LCB `all33` (`87.9% → 81.8%`) and `-6.0 pp` on `MMLU-Pro` (`88% → 82%`) — proving `LoopCD ω=0.3` is purely a net win on `v41-000060` and the BFCL dip is weight-intrinsic.
- **`$0` Stock DSpark K=7 retention (`95.2%`):** Leaving the final two coda layers (`L38–L39`) frozen stock keeps unmodified Stock `mtp.{0,1,2}` at **`77.07%` D1** (`3.130` tok/step) vs Stock's `80.96%` — zero MTP distillation needed.
- **Zero global KV blowup + `+4 MiB` weights for `T=3`:** Pass 1 & Pass 2 pointer-share 100% of the 384 MXFP4 experts (and Pass 2 pointer-shares Pass 1's folded MXFP8 dense weights), and because global MLA KV lives only in `L2, L8, L14, L20` while `L24–L35` are 128-token SWA, `T=3` keeps **`15.50M` live GPU KV tokens (`21×` Stock vLLM)**.

---

## Which Path Should You Use?

| Your Hardware | Recommended Path | Expected Speed |
| :--- | :--- | :--- |
| **4× RTX PRO 6000 Blackwell (`SM120`)** | **Option A:** Pre-compiled HF Flare core (`100s` boot) or **Option B:** `scripts/export_looped_flare.sh` | **`314–324 tok/s` C1 · `743–870` C8** |
| **Other Blackwell (`SM120`/`SM121`, e.g., 8× PRO 6000)** | **Option B:** `scripts/export_looped_flare.sh --gpus 0,1,2,3,4,5,6,7` | Native Flare speed |
| **Apple Silicon (Mac Studio M3/M4 Ultra, 512 GB)** | Jason Titus's MLX stack (`jasontitus/mlx-stq-trainer`) | Native MLX |
| **Cloud H200 / B200 (`SM90`/`SM100`)** | `modal/` eval & training scripts (`vllm_loop`, eager mode) | `~11 tok/s` C1 · `~178 tok/s` batched C=33 |

---

## Quickstart (4× RTX PRO 6000 Blackwell)

### Option A — Build & Sign Locally From Source (2 Commands, Any SM120 Topology)

Requires `deepseek-ai/DeepSeek-V4.1-Flash-1017` in your HuggingFace cache and ≥600 GB free NVMe space:

```bash
git clone https://github.com/v-e-r-n-e/ds41flash1017-looped.git
cd ds41flash1017-looped

# Export T=3 + LoopCD (w=0.3) — or pass --mode t2 for R5-A@300 generalist/tools
WORK_DIR=/mnt/models/ds41-loop-ignition \
HF_CACHE=/mnt/models/hf-cache \
bash scripts/export_looped_flare.sh --mode t3-cd03
```

The script clones `hyperflare-recipes` (`d248db6`), downloads the adapter from `sliderforthewin/Looped-DeepSeek-V4.1-Flash`, applies [patch_hyperflare_recipes.py](flare/ignition/deepseek41_loop/patch_hyperflare_recipes.py) (including all 5 SM120 container/export fixes), runs `ignition export`, and prints the exact `docker run ... flare run` command with your locally generated publisher key fingerprint.

*(First run compiles the SM120 `b12x` kernel cache once; subsequent adapter or `ω` re-exports take **~5 minutes** on NVMe and add only ~3 GB via SHA-256 hardlink deduplication.)*

### Option B — Pre-Compiled `gb202-tp4` Core (Zero Compilation, `~100s` NVMe Boot)

Published live at **[huggingface.co/v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE](https://huggingface.co/v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE)** (`--revision main` for `T=3 + LoopCD ω=0.3`, `--revision r5a300-t2` for `T=2` generalist) — see [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md) for the exact 1-command download and `flare run` launch.

---

## Repository Layout

```text
flare/ignition/deepseek41_loop/   External Hyperflare Ignition patcher (T=2, T=3, LoopCD-Hidden, zero-copy pointer sharing)
scripts/export_looped_flare.sh    Reproducible 1-command SM120 Ignition exporter + serve command generator
scripts/upload_flare_core_hf.sh   Safe HuggingFace uploader for pre-compiled gb202-tp4 Flare cores (public key only)
eval/                             Matched LiveCodeBench v6, inspect_evals (AIME/MMLU-Pro/IFEval/BFCL), speed & safety harness
modal/                            Modal cloud scripts: frozen L0-L20 cache, pure-PyTorch+Triton SFT, DSpark probe, B200 vllm_loop eval
docs/                             Editorial benchmark charts (PNG + HTML), interactive architecture explainer, HF model card
wiki/                             Complete living engineering wiki (scorecard, every experiment, root-cause findings, decisions)
```

---

## Credits

- **Base model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Recurrent-depth loop adapters (`R5-A@300`, `v41-000060`) & eval splits:** [Jason Titus](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`, `jasontitus/dsv41-loop-eval`)
- **Inference runtime & Ignition compiler:** NVIDIA / Local Inference Lab (`flare` & `hyperflare-recipes`)
