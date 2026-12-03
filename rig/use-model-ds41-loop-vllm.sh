#!/usr/bin/env bash
# =============================================================================
# use-model-ds41-loop-vllm.sh — Fallback vLLM dsv41_loop comparison profile
# =============================================================================
# Mounts the existing local /home/llm-hub/hf-cache snapshot of
# deepseek-ai/DeepSeek-V4.1-Flash-1017 (rev 1bae0e1088993b9b82de08f59de5be5a34e42170)
# read-only with HF_HUB_OFFLINE=1 for instant zero-re-download comparison against
# stock ds41-flare and native looped Flare (ds41-flare-loop).
#
# Usage:
#   ./use-model-ds41-loop-vllm.sh [--dry-run] [--check-only] [--adapter-dir PATH] [--loop-depth N]
#
# Guardrails:
#   - Zero re-download: refuses to start if pinned HF snapshot is missing locally.
#   - NEVER touches /mnt/models/flare (stock ds41-flare 1-command rollback preserved).
#   - NEVER stops co-resident services (:8002 Qwen3-ASR, :8012 Parakeet, :8003 Polisher, :8040 Buddy).
#   - Stops previous Engram LLM container FIRST, then verifies >=291 GiB available host RAM
#     and <350 GiB projected total host RAM before launch.
#   - Preserves canonical --served-model-name DeepSeek-V4.1-Flash.
#   - Passes upstream vllm_loop required flags: --enforce-eager --no-swa-bounded-replay.
# =============================================================================

set -euo pipefail

DRY_RUN=0
CHECK_ONLY=0

# Pinned defaults matching CONTEXT.md runtime.env
DS41_IMAGE="${DS41_IMAGE:-sha256:82026313c47ce64d7c803dc09b2eaf4e9e13c611f5fb53ba78cf36018d5fc000}"
DS41_REPO="${DS41_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
DS41_REVISION="${DS41_REVISION:-1bae0e1088993b9b82de08f59de5be5a34e42170}"
DS41_MODEL="${DS41_MODEL:-DeepSeek-V4.1-Flash}"
DS41_CONTEXT="${DS41_CONTEXT:-131072}"
DS41_HF_CACHE="${DS41_HF_CACHE:-/home/llm-hub/hf-cache}"
DS41_LOOP_ADAPTER_DIR="${DS41_LOOP_ADAPTER_DIR:-/mnt/models/loop-adapters/R5-A@300}"
DS41_LOOP_PLUGIN_DIR="${DS41_LOOP_PLUGIN_DIR:-/mnt/models/vllm-loop-plugin}"
DS41_LOOP_DEPTH="${DS41_LOOP_DEPTH:-2}"
DS41_LOOP_CD_OMEGA="${DS41_LOOP_CD_OMEGA:-0.0}"
DS41_LOOP_CONTAINER_NAME="${DS41_LOOP_CONTAINER_NAME:-ds41-loop-vllm}"
DS41_BIND_HOST="${DS41_BIND_HOST:-127.0.0.1}"
DS41_PORT="${DS41_PORT:-8000}"
DS41_EXPECTED_GPU_COUNT="${DS41_EXPECTED_GPU_COUNT:-4}"
DS41_MIN_HOST_RAM_GIB="${DS41_MIN_HOST_RAM_GIB:-291}"
DS41_ESTIMATED_ENGRAM_RAM_GIB="${DS41_ESTIMATED_ENGRAM_RAM_GIB:-189}"
DS41_MAX_TOTAL_HOST_RAM_GIB="${DS41_MAX_TOTAL_HOST_RAM_GIB:-350}"
DS41_CORESIDENT_ENDPOINTS="${DS41_CORESIDENT_ENDPOINTS:-http://127.0.0.1:8002,http://127.0.0.1:8012,http://127.0.0.1:8003,http://127.0.0.1:8040}"

# Injectable probe commands/paths for deterministic local unit testing
RIG_DOCKER_BIN="${RIG_DOCKER_BIN:-docker}"
RIG_NVIDIA_SMI_BIN="${RIG_NVIDIA_SMI_BIN:-nvidia-smi}"
RIG_LSPCI_BIN="${RIG_LSPCI_BIN:-lspci}"
RIG_CURL_BIN="${RIG_CURL_BIN:-curl}"
RIG_MEMINFO_FILE="${RIG_MEMINFO_FILE:-/proc/meminfo}"
RIG_NVIDIA_PARAMS_FILE="${RIG_NVIDIA_PARAMS_FILE:-/proc/driver/nvidia/params}"
RIG_REQUIRE_FORCE_P2P="${RIG_REQUIRE_FORCE_P2P:-1}"
RIG_SKIP_CORESIDENT_PROBE="${RIG_SKIP_CORESIDENT_PROBE:-0}"

PREVIOUS_ENGRAM_CONTAINERS=(
  "ds41-flare"
  "ds41-flash"
  "ds41-flare-loop"
  "ds41-loop-vllm"
  "vllm-ds41"
)

PROTECTED_SERVICES=(
  "qwen3-asr"
  "parakeet"
  "polisher"
  "dictator-polisher"
  "buddy"
  "rig-public"
  "litellm"
)

log() {
  printf '[ds41-loop-vllm] %s\n' "$*"
}

die() {
  printf '[ds41-loop-vllm] ERROR: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: use-model-ds41-loop-vllm.sh [OPTIONS]

Options:
  --dry-run             Run preflight checks, simulate container stop, check RAM,
                        and print the exact docker run command without mutating Docker.
  --check-only          Run preflight checks only and exit without stopping or starting containers.
  --adapter-dir PATH    Path to loop adapter directory containing loop.json and entry.safetensors.
  --loop-depth N        Recurrent loop depth (1, 2, or 3; default: 2).
  --cd-omega VAL        LoopCD-Hidden omega (default: 0.0 for full-precision Blackwell GPUs).
  -h, --help            Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --adapter-dir)
      [ "$#" -ge 2 ] || die "--adapter-dir requires a path argument"
      DS41_LOOP_ADAPTER_DIR="$2"
      shift 2
      ;;
    --loop-depth)
      [ "$#" -ge 2 ] || die "--loop-depth requires an integer argument"
      DS41_LOOP_DEPTH="$2"
      shift 2
      ;;
    --cd-omega)
      [ "$#" -ge 2 ] || die "--cd-omega requires a numeric argument"
      DS41_LOOP_CD_OMEGA="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1"
      ;;
  esac
done

strip_trailing_slashes() {
  local p="$1"
  while [ "${#p}" -gt 1 ] && [ "${p%/}" != "${p}" ]; do
    p="${p%/}"
  done
  printf '%s' "${p}"
}

validate_config() {
  log "Validating vLLM dsv41_loop configuration..."

  if [ "${DS41_MODEL}" != "DeepSeek-V4.1-Flash" ]; then
    die "DS41_MODEL must remain canonical 'DeepSeek-V4.1-Flash' for API/Polisher/Buddy compatibility (got '${DS41_MODEL}')"
  fi

  if [ "${DS41_LOOP_CONTAINER_NAME}" = "ds41-flare" ] || [ "${DS41_LOOP_CONTAINER_NAME}" = "ds41-flash" ]; then
    die "DS41_LOOP_CONTAINER_NAME (${DS41_LOOP_CONTAINER_NAME}) must not overwrite stock profile name"
  fi

  local svc
  for svc in "${PROTECTED_SERVICES[@]}"; do
    if [ "${DS41_LOOP_CONTAINER_NAME}" = "${svc}" ]; then
      die "DS41_LOOP_CONTAINER_NAME (${DS41_LOOP_CONTAINER_NAME}) collides with protected co-resident service '${svc}'"
    fi
  done

  # Ensure stock /mnt/models/flare is never mounted or touched
  local norm_cache norm_adapter
  norm_cache="$(strip_trailing_slashes "${DS41_HF_CACHE}")"
  norm_adapter="$(strip_trailing_slashes "${DS41_LOOP_ADAPTER_DIR}")"
  case "${norm_cache}" in
    /mnt/models/flare|/mnt/models/flare/*)
      die "DS41_HF_CACHE (${DS41_HF_CACHE}) must not point into stock /mnt/models/flare"
      ;;
  esac
  case "${norm_adapter}" in
    /mnt/models/flare|/mnt/models/flare/*)
      die "DS41_LOOP_ADAPTER_DIR (${DS41_LOOP_ADAPTER_DIR}) must not point into stock /mnt/models/flare"
      ;;
  esac

  # Validate loop depth is 1, 2, or 3
  case "${DS41_LOOP_DEPTH}" in
    1|2|3) ;;
    *) die "Unsupported DS41_LOOP_DEPTH=${DS41_LOOP_DEPTH} (expected 1, 2, or 3)" ;;
  esac

  # Zero-re-download guarantee: verify pinned HF snapshot exists locally
  local snapshot_rel="hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/${DS41_REVISION}"
  local snapshot_host="${norm_cache}/${snapshot_rel}"
  if [ ! -d "${snapshot_host}" ]; then
    die "Pinned HF cache snapshot not found at ${snapshot_host}; refusing to launch to prevent re-download"
  fi
  CONTAINER_MODEL_PATH="/root/.cache/huggingface/${snapshot_rel}"

  # Verify loop adapter weights/manifest exist locally
  [ -d "${DS41_LOOP_ADAPTER_DIR}" ] || die "Loop adapter directory not found: ${DS41_LOOP_ADAPTER_DIR}"
  [ -f "${DS41_LOOP_ADAPTER_DIR}/loop.json" ] || die "Missing loop.json in ${DS41_LOOP_ADAPTER_DIR}"
  [ -f "${DS41_LOOP_ADAPTER_DIR}/entry.safetensors" ] || die "Missing entry.safetensors in ${DS41_LOOP_ADAPTER_DIR}"

  log "Config OK (snapshot=${snapshot_host}, adapter=${DS41_LOOP_ADAPTER_DIR}, depth=${DS41_LOOP_DEPTH}, omega=${DS41_LOOP_CD_OMEGA})."
}

check_pcie_p2p_ro_bar() {
  log "Running GPU / PCIe P2P / Relaxed Ordering (RO=1) / Resizable BAR preflight checks..."

  command -v "${RIG_NVIDIA_SMI_BIN}" >/dev/null 2>&1 || die "nvidia-smi not found (${RIG_NVIDIA_SMI_BIN})"
  command -v "${RIG_LSPCI_BIN}" >/dev/null 2>&1 || die "lspci not found (${RIG_LSPCI_BIN})"

  local gpu_csv
  gpu_csv="$("${RIG_NVIDIA_SMI_BIN}" --query-gpu=name,memory.total,pci.bus_id --format=csv,noheader)" \
    || die "Failed to query GPUs via ${RIG_NVIDIA_SMI_BIN}"

  local gpu_count
  gpu_count="$(printf '%s\n' "${gpu_csv}" | awk 'NF > 0 { c++ } END { print c + 0 }')"
  if [ "${gpu_count}" -ne "${DS41_EXPECTED_GPU_COUNT}" ]; then
    die "Expected ${DS41_EXPECTED_GPU_COUNT} GPUs, found ${gpu_count}"
  fi

  if [ "${RIG_REQUIRE_FORCE_P2P}" = "1" ]; then
    [ -r "${RIG_NVIDIA_PARAMS_FILE}" ] || die "Cannot read NVIDIA driver params file: ${RIG_NVIDIA_PARAMS_FILE}"
    if ! grep -Eq 'ForceP2P=0x11' "${RIG_NVIDIA_PARAMS_FILE}"; then
      die "NVIDIA driver params (${RIG_NVIDIA_PARAMS_FILE}) missing ForceP2P=0x11"
    fi
  fi

  local topo_out bad_p2p
  topo_out="$("${RIG_NVIDIA_SMI_BIN}" topo -p2p r)" || die "Failed to run '${RIG_NVIDIA_SMI_BIN} topo -p2p r'"
  bad_p2p="$(printf '%s\n' "${topo_out}" | awk '
    /^GPU[0-9]+[[:space:]]/ {
      row_idx = substr($1, 4) + 0
      for (i = 2; i <= NF; i++) {
        col_idx = i - 2
        if (col_idx != row_idx && $i != "OK") {
          print $1 "->GPU" col_idx "=" $i
        }
      }
    }
  ')"
  if [ -n "${bad_p2p}" ]; then
    die "PCIe P2P read check failed (non-OK links): ${bad_p2p}"
  fi
  if ! printf '%s\n' "${topo_out}" | grep -Eq '^GPU0[[:space:]]'; then
    die "Unexpected output from '${RIG_NVIDIA_SMI_BIN} topo -p2p r' (no GPU0 row found)"
  fi

  local bdf short_bdf lspci_out
  while IFS=',' read -r _name _mem bdf; do
    bdf="$(printf '%s' "${bdf}" | awk '{$1=$1; print}')"
    [ -n "${bdf}" ] || continue
    short_bdf="$(printf '%s' "${bdf}" | sed 's/^0000\([0-9A-Fa-f]\{4\}:\)/\1/')"
    lspci_out="$("${RIG_LSPCI_BIN}" -vvv -s "${short_bdf}")" \
      || die "Failed to inspect PCIe config space for GPU ${short_bdf}"

    if ! printf '%s\n' "${lspci_out}" | grep -Eq 'DevCtl:.*RlxdOrd\+'; then
      die "PCIe Relaxed Ordering (RO=1 / RlxdOrd+) NOT enabled on GPU ${short_bdf}"
    fi

    if ! printf '%s\n' "${lspci_out}" | grep -Eq 'Resizable BAR'; then
      die "PCIe Resizable BAR capability not detected on GPU ${short_bdf}"
    fi

    if ! printf '%s\n' "${lspci_out}" | grep -Eq 'BAR [0-9]+: current size: (64|96|128|256)GB'; then
      die "PCIe Resizable BAR does not show >=64GB active BAR size on GPU ${short_bdf}"
    fi
  done <<< "${gpu_csv}"

  log "Hardware preflight OK (${gpu_count} GPUs, P2P=OK, ForceP2P=0x11, RO=1/RlxdOrd+, Resizable BAR active)."
}

check_coresident_services() {
  local stop_name prot_name
  for stop_name in "${PREVIOUS_ENGRAM_CONTAINERS[@]}"; do
    for prot_name in "${PROTECTED_SERVICES[@]}"; do
      if [ "${stop_name}" = "${prot_name}" ]; then
        die "Internal safety violation: stop list contains protected service '${prot_name}'"
      fi
    done
  done

  if [ "${RIG_SKIP_CORESIDENT_PROBE}" = "1" ]; then
    log "Skipping live co-resident HTTP probe (RIG_SKIP_CORESIDENT_PROBE=1)."
    return 0
  fi

  log "Verifying co-resident services (:8002 Qwen3-ASR, :8012 Parakeet, :8003 Polisher, :8040 Buddy)..."
  local old_ifs="${IFS}"
  IFS=','
  local ep
  for ep in ${DS41_CORESIDENT_ENDPOINTS}; do
    [ -n "${ep}" ] || continue
    if "${RIG_CURL_BIN}" -fsS --max-time 3 "${ep}/health" >/dev/null 2>&1 \
      || "${RIG_CURL_BIN}" -fsS --max-time 3 "${ep}/v1/models" >/dev/null 2>&1 \
      || "${RIG_CURL_BIN}" -fsS --max-time 3 "${ep}/" >/dev/null 2>&1; then
      log "  co-resident reachable: ${ep}"
    else
      log "  WARNING: co-resident endpoint did not respond on probe: ${ep} (will not be touched)"
    fi
  done
  IFS="${old_ifs}"
}

stop_previous_engram_containers() {
  log "Step 1: Stopping previous Engram LLM container(s) on :${DS41_PORT} before host RAM check..."
  local name
  for name in "${PREVIOUS_ENGRAM_CONTAINERS[@]}"; do
    if [ "${DRY_RUN}" = "1" ]; then
      log "[dry-run] Would stop/remove previous Engram container if running: ${RIG_DOCKER_BIN} rm -f ${name}"
    else
      if "${RIG_DOCKER_BIN}" ps -a --format '{{.Names}}' | grep -Fxq "${name}"; then
        log "Stopping and removing previous Engram container: ${name}"
        "${RIG_DOCKER_BIN}" stop --time 30 "${name}" >/dev/null 2>&1 || true
        "${RIG_DOCKER_BIN}" rm -f "${name}" >/dev/null 2>&1 || true
      fi
    fi
  done

  if [ "${DRY_RUN}" = "0" ]; then
    sleep 2
  fi
}

check_host_ram_budget() {
  log "Step 2: Checking host RAM headroom (>=${DS41_MIN_HOST_RAM_GIB} GiB available, <${DS41_MAX_TOTAL_HOST_RAM_GIB} GiB projected total)..."
  [ -r "${RIG_MEMINFO_FILE}" ] || die "Cannot read meminfo file: ${RIG_MEMINFO_FILE}"

  local mem_total_kib mem_avail_kib
  mem_total_kib="$(awk '/^MemTotal:/ { print $2; exit }' "${RIG_MEMINFO_FILE}")"
  mem_avail_kib="$(awk '/^MemAvailable:/ { print $2; exit }' "${RIG_MEMINFO_FILE}")"

  [ -n "${mem_total_kib}" ] || die "MemTotal missing in ${RIG_MEMINFO_FILE}"
  [ -n "${mem_avail_kib}" ] || die "MemAvailable missing in ${RIG_MEMINFO_FILE}"

  local total_gib avail_gib other_used_gib projected_total_gib
  total_gib="$(( mem_total_kib / 1048576 ))"
  avail_gib="$(( mem_avail_kib / 1048576 ))"
  other_used_gib="$(( total_gib - avail_gib ))"
  # vLLM comparison profile does not allocate Flare's 112 GiB host prefix cache
  projected_total_gib="$(( other_used_gib + DS41_ESTIMATED_ENGRAM_RAM_GIB ))"

  log "Host RAM: total=${total_gib} GiB, available=${avail_gib} GiB, co-resident/OS=${other_used_gib} GiB, projected_total=${projected_total_gib} GiB"

  if [ "${avail_gib}" -lt "${DS41_MIN_HOST_RAM_GIB}" ]; then
    die "Insufficient available host RAM: ${avail_gib} GiB < required ${DS41_MIN_HOST_RAM_GIB} GiB (ensure previous Engram container is stopped)"
  fi

  if [ "${projected_total_gib}" -ge "${DS41_MAX_TOTAL_HOST_RAM_GIB}" ]; then
    die "Projected total host RAM (${projected_total_gib} GiB) meets/exceeds co-resident safety ceiling (${DS41_MAX_TOTAL_HOST_RAM_GIB} GiB)"
  fi

  log "Host RAM budget OK (available ${avail_gib} GiB >= ${DS41_MIN_HOST_RAM_GIB} GiB; projected total ${projected_total_gib} GiB < ${DS41_MAX_TOTAL_HOST_RAM_GIB} GiB)."
}

build_docker_cmd() {
  DOCKER_CMD=(
    "${RIG_DOCKER_BIN}" run -d
    --name "${DS41_LOOP_CONTAINER_NAME}"
    --restart unless-stopped
    --gpus all
    --ipc=host
    --ulimit memlock=-1
    --ulimit stack=67108864
    -p "${DS41_BIND_HOST}:${DS41_PORT}:8000"
    -v "${DS41_HF_CACHE}:/root/.cache/huggingface:ro"
    -v "${DS41_LOOP_ADAPTER_DIR}:/mnt/loop-adapter:ro"
  )

  if [ -d "${DS41_LOOP_PLUGIN_DIR}" ]; then
    DOCKER_CMD+=(
      -v "${DS41_LOOP_PLUGIN_DIR}:/opt/vllm_loop:ro"
      -e "PYTHONPATH=/opt/vllm_loop"
    )
  fi

  DOCKER_CMD+=(
    -e "HF_HOME=/root/.cache/huggingface"
    -e "HF_HUB_OFFLINE=1"
    -e "TRANSFORMERS_OFFLINE=1"
    -e "VLLM_PLUGINS=dsv41_loop"
    -e "DSV41_LOOP_ADAPTER=/mnt/loop-adapter"
    -e "DSV41_LOOP_DEPTH=${DS41_LOOP_DEPTH}"
    -e "DSV41_LOOP_CD_OMEGA=${DS41_LOOP_CD_OMEGA}"
    -e "NVIDIA_VISIBLE_DEVICES=all"
    -e "NCCL_P2P_DISABLE=0"
    "${DS41_IMAGE}"
    vllm serve "${CONTAINER_MODEL_PATH}"
    --served-model-name "${DS41_MODEL}"
    --host 0.0.0.0
    --port 8000
    --tensor-parallel-size "${DS41_EXPECTED_GPU_COUNT}"
    --max-model-len "${DS41_CONTEXT}"
    --enforce-eager
    --no-swa-bounded-replay
    --trust-remote-code
  )
}

main() {
  validate_config
  check_pcie_p2p_ro_bar
  check_coresident_services

  if [ "${CHECK_ONLY}" = "1" ]; then
    check_host_ram_budget
    log "Check-only complete: all preflight checks passed (no containers stopped or started)."
    exit 0
  fi

  stop_previous_engram_containers
  check_host_ram_budget

  build_docker_cmd

  if [ "${DRY_RUN}" = "1" ]; then
    log "[dry-run] Planned docker run command:"
    printf '  '
    printf '%q ' "${DOCKER_CMD[@]}"
    printf '\n'
    log "[dry-run] Complete (no containers modified; /home/llm-hub/hf-cache mounted :ro with HF_HUB_OFFLINE=1; stock /mnt/models/flare untouched)."
    exit 0
  fi

  log "Launching ${DS41_LOOP_CONTAINER_NAME} serving ${DS41_MODEL} (vLLM dsv41_loop, depth=${DS41_LOOP_DEPTH}) on ${DS41_BIND_HOST}:${DS41_PORT}..."
  "${DOCKER_CMD[@]}"
  check_coresident_services
  log "Container ${DS41_LOOP_CONTAINER_NAME} launched. Run mandatory gates: ops/rig/ds41/verify.py, rig-polisher.sh verify, rig-public.sh verify."
}

main
