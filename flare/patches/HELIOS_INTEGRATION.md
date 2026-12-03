# Integrating `helios-loop` into Upstream `NVIDIA/flare-local-inference`

This document specifies the exact integration touchpoints between our standalone Rust crate
[`flare/crates/helios-loop/`](../crates/helios-loop/) + Ignition recipe
[`flare/ignition/deepseek_v41_loop.py`](../ignition/deepseek_v41_loop.py) and upstream
`NVIDIA/flare-local-inference` (`ghcr.io/local-inference-lab/flare@sha256:d3ae301eb499dfbf5c143aa2447d59c388a4e3bfe1b5f6a9977efc1c205729db`).

---

## 1. Cargo Workspace Hook (`helios/Cargo.toml` & `flare/Cargo.toml`)

Add `helios-loop` as a path dependency in the upstream `NVIDIA/flare-local-inference` workspace:

```toml
[dependencies]
helios-loop = { path = "../helios-loop" }
```

## 2. Helios Runtime Integration Points (`helios/src/`)

| Upstream Helios Subsystem | Integration Hook | `helios-loop` Symbol |
|---|---|---|
| **Package Loader & Signature Check** | Verify `flare.loop.*` manifest metadata, sibling `weights/*.safetensors` SHA-256 digests, Ed25519 signature against `--publisher-keys` (`flare-publisher-local.json`), and `--trust-store` (`trust.toml`) under `--offline`. | `signing::verify_flare_runtime_package` |
| **KV Cache Allocator** | Keep `L0–L20` shared-KV encoder blocks untouched. Allocate `T_max` independent 128-token SWA ring buffers per core layer `L24–L35` (`max_depth=3` adds `< 128 MiB` at `C=32` FP8 vs `54.2 GiB` live GPU KV pool). | `swa_kv::IsolatedSwaSlotTable` |
| **Host/GPU Prefix Cache** | Hash `L0–L20` blocks by `(base_revision, token_ids)` only so `T=1`, `T=2`, and `T=3` share 100% of encoder prefix hits. Namespace `L24–L35` SWA snapshots by `(base_revision, depth_t, adapter_id, omega_bits, token_tail)`. | `swa_kv::PrefixCacheHasher` |
| **CUDA Graph Registry** | Load pre-captured static graphs `deployments/graph_t1.json` (40 layers, bit-exact stock), `graph_t2.json` (52 layers), and `graph_t3.json` (64 layers) across batch ladder `[1, 2, 4, 8, 16, 32]`. Dispatch zero-branch graph replay by `(graph_id, batch_bucket)`. | `graph::compile_static_graph` |
| **OpenAI HTTP Frontend** | Resolve per-request depth from `extra_body.loop_depth` > model alias (`DeepSeek-V4.1-Flash` / `DeepSeek-V4.1-Flash-Loop` / `DeepSeek-V4.1-Flash-Loop3`) > `reasoning_effort` > server default (`FLARE_LOOP_DEFAULT_DEPTH`). Preserve `chat_template_kwargs.enable_thinking` and always return canonical `model: "DeepSeek-V4.1-Flash"`. | `routing::DepthRouter` |
| **DSpark K=7 MTP Speculative Decode** | Swap the DSpark MTP draft head projection to `weights/dspark_mtp.safetensors` when `depth > 1` and a distilled head is present; keep stock DSpark head for `T=1`. | `GraphOpKind::DSparkMtpDraft` |

## 3. CLI & Environment Variable Alignment (with `rig/flare-loop.env`)

- `--served-model-name DeepSeek-V4.1-Flash`
- `--publisher-keys /models/flare-publisher-local.json`
- `--trust-store /models/trust.toml`
- `--offline`
- `--loop-default-depth ${FLARE_LOOP_DEFAULT_DEPTH:-2}` (with `T=1` always selectable per-request in `dual` coda mode)
- `--loop-cd-omega ${FLARE_LOOP_CD_OMEGA:-0.0}`
- `--prefix-cache-disk` MUST remain **OFF** (Docker default seccomp blocks `io_uring_setup`).
- `--lossless-kv-compression` MUST remain **omitted** on base revision `1a828e72` unless explicitly re-exported with `ZKV1`/`GKV1` codec layout.
