# `llm-hub` Quiet-Window Cutover & Rollback Runbook (`ds41-flare-loop`)

> **STOP — OWNER APPROVAL REQUIRED**
> Never run any command in this runbook against `llm-hub` (`ssh llm-hub@llm-hub`), never run `sync-rig.sh`, and never swap live containers without explicit approval from verne after Gate 1 passes on Modal.
> `llm-hub` is a render target: commit candidate files to `~/dev/tools/life-os` and deploy via `ops/deploy/sync-rig.sh` (never hand-edit files directly on `llm-hub`).

---

## 0. Pre-Cutover Checklist (Must All Be True Before Starting)

- [ ] **Owner sign-off:** verne approved the quiet-window cutover after reviewing the Gate 1 comparison report (`Stock Flare` vs `vllm_loop` vs `Looped Flare + MTP Distill`).
- [ ] **Quiet window confirmed:** No active household use of `Majordomo`, `Dictator` (`:8003`), or `Buddy` (`:8040`).
- [ ] **Storage headroom verified on `llm-hub`:** Stock `/mnt/models/flare` (`496.7 GiB`, rev `1a828e726b79adef9a686afd66a588567e20d96c`) MUST remain completely untouched for 1-command rollback. Check `df -h /mnt/models /mnt/archive1` first — `/mnt/models` had `483 GiB` free on 2026-11-28, so if `/mnt/models/flare-loop` exceeds available space on `/mnt/models`, place the package on `/mnt/archive1/flare-loop` (7.3 TiB free) and bind/symlink `/mnt/models/flare-loop` or update `FLARE_HOME` in `flare-loop.env` (never delete `/mnt/models/flare`).
- [ ] **Local publisher public key provisioned:** Render `/mnt/models/flare-loop/flare-publisher-local.json` from `rig/flare-publisher-local.json.tmpl` containing **ONLY** the 32-byte Ed25519 public key array (`[b0, ..., b31]`). Keep the private signing key offline on a trusted workstation — never place it in git or on `llm-hub`.
- [ ] **Container image & revision pinned:** `FLARE_IMAGE` (pinned `@sha256:...` digest) and `FLARE_REVISION` in `flare-loop.env` updated to the signed Gate 1 build.
- [ ] **Guardrails preserved:** `FLARE_MODEL=DeepSeek-V4.1-Flash`, `FLARE_PREFIX_CACHE_DISK=0`, `FLARE_LOSSLESS_KV_COMPRESSION=0`, `FLARE_MEMORY_LIMIT=-1G`, `FLARE_PREFIX_CACHE_MEMORY=112G`, `FLARE_MTP_ALPHA=0.6`, `FLARE_SCHEDULER_POLICY=throughput`.

---

## 1. Stage Candidate Files in `life-os` & Sync via `sync-rig.sh`

Run on the workstation (NOT directly on `llm-hub`):

```bash
# 1. Copy verified drop-in files into life-os
cp rig/flare-loop.env ~/dev/tools/life-os/ops/rig/ds41/flare-loop.env
cp rig/flare-publisher-local.json.tmpl ~/dev/tools/life-os/ops/rig/ds41/flare-publisher-local.json.tmpl
cp rig/use-model-ds41-loop-flare.sh ~/dev/tools/life-os/ops/rig/use-model-ds41-loop-flare.sh
cp rig/use-model-ds41-loop-vllm.sh ~/dev/tools/life-os/ops/rig/use-model-ds41-loop-vllm.sh
cp rig/test_ds41_loop_profiles.py ~/dev/tools/life-os/ops/rig/tests/test_ds41_loop_profiles.py
# NOTE: During life-os PR integration, also register `ds41-flare-loop` and `ds41-loop-vllm`
# in `ops/rig/use-model.sh`'s Engram container stop list so stock profile switches stop them automatically.

# 2. Verify locally inside life-os before committing
bash -n ~/dev/tools/life-os/ops/rig/use-model-ds41-loop-flare.sh
bash -n ~/dev/tools/life-os/ops/rig/use-model-ds41-loop-vllm.sh
python3 -m unittest ~/dev/tools/life-os/ops/rig/tests/test_ds41_loop_profiles.py

# 3. Commit in life-os and deploy to llm-hub via sync-rig.sh
cd ~/dev/tools/life-os
git status
# Review diff carefully — confirm zero secrets or untracked flare-publisher-local.json
git commit -m "ops/rig: stage ds41-flare-loop and ds41-loop-vllm profiles"
./ops/deploy/sync-rig.sh
```

---

## 2. Capture Pre-Cutover Baseline & Pause Watchdog

SSH into `llm-hub` (`ssh llm-hub@llm-hub`) only after `sync-rig.sh` succeeds:

```bash
# Record baseline state before touching anything
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
free -h
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
nvidia-smi topo -p2p r

# Verify co-resident services are healthy before cutover
curl -fsS http://127.0.0.1:8002/health || curl -fsS http://127.0.0.1:8002/v1/models
curl -fsS http://127.0.0.1:8012/health || curl -fsS http://127.0.0.1:8012/
curl -fsS http://127.0.0.1:8003/health || curl -fsS http://127.0.0.1:8003/v1/models
curl -fsS http://127.0.0.1:8040/health || curl -fsS http://127.0.0.1:8040/

# Pause the llm-hub watchdog so planned container stop does not trigger auto-recovery
# (Check exact timer/service unit name on host first)
systemctl list-timers --all '*watchdog*' '*rig*' '*llm*'
sudo systemctl stop llm-hub-watchdog.timer llm-hub-watchdog.service 2>/dev/null || true
# Confirm watchdog is inactive before proceeding
systemctl is-active llm-hub-watchdog.timer || echo "watchdog paused"
```

---

## 3. Preflight Dry-Run & Profile Switch (`ds41-flare-loop`)

Run non-destructive checks first, then execute the cutover:

```bash
# 1. Dry-run preflight (validates config, publisher public key, PCIe P2P/RO/BAR, co-resident endpoints)
# Note: while stock ds41-flare is still running, MemAvailable is ~57 GiB (< 291 GiB), so --dry-run
# and --check-only will intentionally report insufficient available RAM until ds41-flare is stopped
# (confirming the >= 291 GiB guardrail is active). After stopping ds41-flare (or during the live
# switch below, which stops ds41-flare first), MemAvailable rises to ~357 GiB >= 291 GiB.
~/ops/rig/use-model-ds41-loop-flare.sh --dry-run

# 2. Live cutover (stops previous Engram container first, verifies >=291 GiB available RAM
#    and <350 GiB projected total RAM, then launches ds41-flare-loop on :8000)
~/ops/rig/use-model-ds41-loop-flare.sh

# 3. Tail startup logs until model weights + Engram tables + CUDA graphs are ready
docker logs -f --tail 100 ds41-flare-loop
```

### Optional: Fallback Zero-Re-Download vLLM Comparison (`ds41-loop-vllm`)

To run a matched side-by-side comparison against `vllm_loop` using the already cached `/home/llm-hub/hf-cache` snapshot (`deepseek-ai/DeepSeek-V4.1-Flash-1017` rev `1bae0e1088993b9b82de08f59de5be5a34e42170`):

```bash
~/ops/rig/use-model-ds41-loop-vllm.sh --dry-run
~/ops/rig/use-model-ds41-loop-vllm.sh --loop-depth 2
```

---

## 4. Mandatory Health Gates (ALL Required Before Declaring Profile Healthy)

Do **NOT** declare the cutover healthy or re-enable the watchdog until every single gate below passes:

```bash
# Gate A: Core DS4.1 serving verification (9 gates, including DeepSeek-V4.1-Flash model ID
#         and chat_template_kwargs.enable_thinking compatibility)
python3 ~/ops/rig/ds41/verify.py

# Gate B: Dictator Polisher proxy (:8003, exercises chat_template_kwargs.enable_thinking)
~/ops/rig/rig-polisher.sh verify

# Gate C: Public LiteLLM + Gatus stack (11 gates)
~/ops/rig/rig-public.sh verify

# Gate D: Simultaneous co-resident service health (:8000 Main LLM, :8002 Qwen3-ASR,
#         :8012 Parakeet, :8040 Buddy) — verify ASR remains CPU-only (0 MiB GPU VRAM)
curl -fsS http://127.0.0.1:8000/v1/models | grep -q 'DeepSeek-V4.1-Flash'
curl -fsS http://127.0.0.1:8002/health
curl -fsS http://127.0.0.1:8012/health
curl -fsS http://127.0.0.1:8040/health
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# Gate E: Host RAM ceiling check (must stay strictly < 350 GiB total used on 384 GiB host)
free -g
awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{used=(t-a)/1048576; printf "Used host RAM: %.1f GiB (limit < 350 GiB)\n", used; exit (used >= 350)}' /proc/meminfo
```

Also run a matched concurrency & acceptance spot-check (`ops/rig/ds41/bench_concurrency.py` and `benchmark.py --acceptance`) and verify:
- `T=1` decode tok/s within `±2%` of stock `ds41-flare` (`678.3 tok/s` C1 Tetris baseline).
- `T=2` decode tok/s `≥ 450 tok/s` C1 so `-27%` shorter `<think>` chains yield equal or faster wall-clock time per answer.
- Simultaneous `:8002` Qwen3-ASR latency stays ~430 ms release→final with `0 MiB` GPU VRAM.

---

## 5. Resume Watchdog

Only after **all** gates in Section 4 pass:

```bash
sudo systemctl start llm-hub-watchdog.timer
systemctl is-active llm-hub-watchdog.timer
```

---

## 6. Instant 1-Command Rollback to Stock `ds41-flare`

Stock `/mnt/models/flare` (`rev 1a828e726b79adef9a686afd66a588567e20d96c`) and stock `flare.env` are never modified by `ds41-flare-loop` or `ds41-loop-vllm`.

### Primary Rollback (1 command — Stock NVIDIA Flare `ds41-flare`)

Because stock `use-model.sh` may not yet list candidate containers (`ds41-flare-loop` / `ds41-loop-vllm`) until registered in `life-os`, always stop/remove them first so `:8000` and `≥291 GiB` host RAM are released before `use-model.sh ds41-flare` runs:

```bash
# Ensure watchdog stays paused during rollback
sudo systemctl stop llm-hub-watchdog.timer llm-hub-watchdog.service 2>/dev/null || true

# 1-command rollback: release candidate Engram container & immediately launch stock ds41-flare
docker rm -f ds41-flare-loop ds41-loop-vllm 2>/dev/null || true && sleep 2 && ~/ops/rig/use-model.sh ds41-flare
```

### Secondary Fallback (Stock vLLM `ds41-flash`)

```bash
docker rm -f ds41-flare-loop ds41-loop-vllm 2>/dev/null || true && sleep 2 && ~/ops/rig/use-model.sh ds41-flash
```

### Post-Rollback Verification (Mandatory)

```bash
python3 ~/ops/rig/ds41/verify.py
~/ops/rig/rig-polisher.sh verify
~/ops/rig/rig-public.sh verify
curl -fsS http://127.0.0.1:8000/v1/models | grep -q 'DeepSeek-V4.1-Flash'
curl -fsS http://127.0.0.1:8002/health
curl -fsS http://127.0.0.1:8012/health
sudo systemctl start llm-hub-watchdog.timer
```

---

## 7. Immediate Abort / Rollback Triggers

Roll back immediately via Section 6 if **any** of the following occur:

| Condition | Threshold / Signal | Action |
|---|---|---|
| Core health gate failure | Any of 9 gates in `ops/rig/ds41/verify.py` fails | Immediate rollback to `ds41-flare` |
| Polisher / thinking API regression | `rig-polisher.sh verify` fails or `chat_template_kwargs.enable_thinking` rejected | Immediate rollback to `ds41-flare` |
| Public gateway regression | Any of 11 gates in `rig-public.sh verify` fails | Immediate rollback to `ds41-flare` |
| Host RAM pressure | Total used host RAM `≥ 350 GiB` or OOM / swap thrashing | Immediate rollback to `ds41-flare` |
| Co-resident ASR/Buddy disruption | `:8002` / `:8012` / `:8040` unhealthy, ASR uses `> 0 MiB` GPU VRAM, or `:8002` latency regresses | Immediate rollback to `ds41-flare` |
| DSpark MTP acceptance collapse | `T=2` single-stream decode `< 450 tok/s` or wall-clock/answer slower than stock | Roll back to `ds41-flare`; re-run Modal MTP distillation |
| Container crash loop / seccomp error | `io_uring_setup` failure or repeated restarts | Immediate rollback to `ds41-flare` |
