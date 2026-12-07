---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
tags:
  - deepseek
  - nvidia-flare
  - sm120
  - blackwell
  - recurrent-depth
  - moe
  - speculative-decoding
---

# DeepSeek-V4.1-Flash-1017 Looped — Pre-Compiled Native NVIDIA Flare Core (`gb202-tp4`)

Pre-compiled, ready-to-serve **native SM120 NVIDIA Flare** cores for recurrent-depth looped **`DeepSeek-V4.1-Flash-1017` (552B MoE)** using [Jason Titus's loop adapters](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) — compiled with **zero Flare Rust forks**, **197 static SM120 CUDA graphs**, **100% pointer-shared 384 MXFP4 experts (`+4 MiB` extra weights for `T=3`)**, **zero global KV-cache blowup (`15.5M` KV tokens)**, and unmodified Stock **`DSpark K=7`** (`95.2%` depth-1 retention).

- **Full write-up & raw reproducible JSON logs:** [verne.sh/looped-deepseek-v41-flare](https://verne.sh/looped-deepseek-v41-flare/)
- **Source Ignition recipe & benchmarks:** [github.com/v-e-r-n-e/ds41flash1017-looped](https://github.com/v-e-r-n-e/ds41flash1017-looped)

## Available Revisions / Branches

| Branch | Adapter | Depth | LoopCD | Best For | LiveCodeBench `all33` / `R13` | 4-Task Macro | BFCL | C1 / C8 (`tok/s`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`main`** *(default)* | `v41-000060` | `T=3` (64L) | `ω=0.3` | **Heavy coding & algorithms** | **`87.9%` / `84.6%`** | `91.7%` | `88%` (`92%` fn) | **`324.3` / `743.3`** |
| **`r5a300-t2`** | `R5-A@300` | `T=2` (52L) | `ω=0.0` | **All-around generalist & tools** | `78.8%` / `69.2%` | **`96.8%`** (`100%` AIME) | **`98.0%`** | `314.1` / **`870.4`** |

*(Reference on identical 4× RTX PRO 6000 hardware: Stock vLLM `T=1` = `169.0` C1 / `359.2` C8, `75.8%` LCB; Stock Flare `T=1` = `444.6` C1 / `1,036.9` C8, `75.8%` LCB, `94.2%` macro.)*

## Hardware Requirements (Strict)

This pre-compiled Flare core is hardware-locked to **`gb202-tp4`**:
- **GPUs:** 4× NVIDIA RTX PRO 6000 Blackwell (`SM120`, 96 GB VRAM each, PCIe P2P / Resizable BAR / `RO=1` recommended)
- **Host RAM:** ≥320 GB (384 GB recommended: `188.8 GiB` RAM-resident Engram tables + `98 GiB` host prefix cache)
- **Disk:** ~480 GB on NVMe (boots in **~100 seconds** off Gen5 NVMe)
- **Runtime:** Unmodified NVIDIA Flare container (`ghcr.io/local-inference-lab/flare`, tested on `f705086b`)

If you have a different Blackwell GPU count (e.g., 8× PRO 6000), build from our 2-command recipe in [`ds41flash1017-looped`](https://github.com/v-e-r-n-e/ds41flash1017-looped) instead.

## 1-Command Quickstart (`~100s` NVMe Boot)

```bash
# 1. Download the pre-compiled core (~477 GB)
huggingface-cli download v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE \
  --revision main \
  --local-dir /mnt/models/ds41-looped-flare-t3

# (For the T=2 generalist/tool-calling branch, use --revision r5a300-t2)

# 2. Launch on unmodified NVIDIA Flare
mkdir -p /mnt/models/ds41-looped-flare-home
docker run -d --name ds41-flare-looped \
  --gpus all --ipc=host --shm-size=64g --ulimit memlock=-1:-1 \
  --restart unless-stopped -p 8000:8000 \
  -v /mnt/models/ds41-looped-flare-home:/home/flare \
  -v /mnt/models/ds41-looped-flare-t3:/core:ro \
  ghcr.io/local-inference-lab/flare:latest \
  run /core/model.safetensors --offline --publisher-keys /core/publisher.json \
  --gpus 0,1,2,3 --host 0.0.0.0 --port 8000 --served-model-name DeepSeek-V4.1-Flash \
  --max-concurrency 32 --mtp-draft-tokens 7 --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 128 --mtp-adaptive-verification-alpha 0.6 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 112G --kv-cache-limit memory --memory-limit -2G \
  --dangerously-approve-key b2cfaa887eca64887bb58552dfd5fd4b918232710722969bbf2f7aeaf894cbdf \
  --dangerously-accept-publisher local-development
```

> **Note on signing key:** `publisher.json` contains **only the public Ed25519 key** (`SHA-256: b2cfaa887eca64887bb58552dfd5fd4b918232710722969bbf2f7aeaf894cbdf`) used to sign this community export. If you prefer to verify and sign with your own key, run `scripts/export_looped_flare.sh` from source.

## Credits & License

- **Base model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (MIT)
- **Recurrent-depth loop adapters (`R5-A@300`, `v41-000060`):** [Jason Titus](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`)
- **Inference runtime & Ignition compiler:** NVIDIA / Local Inference Lab (`flare` & `hyperflare-recipes`)
