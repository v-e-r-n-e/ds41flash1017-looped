#!/usr/bin/env bash
# =============================================================================
# use-model-ds41-loop-flare.sh — Rollback-safe llm-hub switcher for Looped Flare
# =============================================================================
# Mirrors use-model-ds41-flare.sh safety checks while keeping stock ds41-flare
# (/mnt/models/flare) and co-resident services (:8002/:8012/:8003/:8040) intact.
#
# Usage:
#   ./use-model-ds41-loop-flare.sh [--dry-run] [--check-only] [--env-file PATH] [--allow-lossless-kv]
#
# Guardrails:
#   - NEVER touches /mnt/models/flare (stock ds41-flare 1-command rollback preserved).
#   - NEVER stops co-resident services (:8002 Qwen3-ASR, :8012 Parakeet, :8003 Polisher, :8040 Buddy).
#   - Stops previous Engram LLM container FIRST, then verifies >=291 GiB available host RAM
#     and <350 GiB projected total host RAM before launching.
#   - Preserves canonical --served-model-name DeepSeek-V4.1-Flash and
#     chat_template_kwargs.enable_thinking API compatibility.
#   - Blocks --prefix-cache-disk (requires io_uring_setup, blocked by Docker seccomp).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${FLARE_LOOP_ENV_FILE:-}"
DRY_RUN=0
CHECK_ONLY=0
ALLOW_LOSSLESS_KV=0

# Injectable probe commands/paths for deterministic local unit testing
RIG_DOCKER_BIN="${RIG_DOCKER_BIN:-docker}"
RIG_NVIDIA_SMI_BIN="${RIG_NVIDIA_SMI_BIN:-nvidia-smi}"
RIG_LSPCI_BIN="${RIG_LSPCI_BIN:-lspci}"
RIG_CURL_BIN="${RIG_CURL_BIN:-curl}"
RIG_PYTHON_BIN="${RIG_PYTHON_BIN:-python3}"
RIG_MEMINFO_FILE="${RIG_MEMINFO_FILE:-/proc/meminfo}"
RIG_NVIDIA_PARAMS_FILE="${RIG_NVIDIA_PARAMS_FILE:-/proc/driver/nvidia/params}"
RIG_REQUIRE_FORCE_P2P="${RIG_REQUIRE_FORCE_P2P:-1}"
RIG_SKIP_CORESIDENT_PROBE="${RIG_SKIP_CORESIDENT_PROBE:-0}"

# Only main LLM (:8000) Engram containers may ever be stopped by this script.
PREVIOUS_ENGRAM_CONTAINERS=(
  "ds41-flare"
  "ds41-flash"
  "ds41-flare-loop"
  "ds41-loop-vllm"
  "vllm-ds41"
)

# Protected co-resident services that MUST NEVER be stopped or disrupted.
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
  printf '[ds41-loop-flare] %s\n' "$*"
}

die() {
  printf '[ds41-loop-flare] ERROR: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: use-model-ds41-loop-flare.sh [OPTIONS]

Options:
  --dry-run             Run preflight checks, simulate container stop, check RAM,
                        and print the exact docker run command without mutating Docker.
  --check-only          Run preflight checks only and exit without stopping or starting containers.
  --env-file PATH       Path to flare-loop.env (default: <script_dir>/flare-loop.env
                        or <script_dir>/ds41/flare-loop.env).
  --allow-lossless-kv   Explicitly allow --lossless-kv-compression when FLARE_LOSSLESS_KV_COMPRESSION=1.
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
    --env-file)
      [ "$#" -ge 2 ] || die "--env-file requires a path argument"
      ENV_FILE="$2"
      shift 2
      ;;
    --allow-lossless-kv)
      ALLOW_LOSSLESS_KV=1
      shift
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

if [ -z "${ENV_FILE}" ]; then
  if [ -f "${SCRIPT_DIR}/flare-loop.env" ]; then
    ENV_FILE="${SCRIPT_DIR}/flare-loop.env"
  elif [ -f "${SCRIPT_DIR}/ds41/flare-loop.env" ]; then
    ENV_FILE="${SCRIPT_DIR}/ds41/flare-loop.env"
  else
    die "Env file not found at ${SCRIPT_DIR}/flare-loop.env or ${SCRIPT_DIR}/ds41/flare-loop.env (pass --env-file PATH)"
  fi
fi

[ -f "${ENV_FILE}" ] || die "Env file not found: ${ENV_FILE}"

# Load pinned env file
set -a
# shellcheck disable=SC1090
. "${ENV_FILE}"
set +a

# Apply defaults for optional pins
FLARE_BIND_HOST="${FLARE_BIND_HOST:-127.0.0.1}"
FLARE_PORT="${FLARE_PORT:-8000}"
FLARE_CONTAINER_NAME="${FLARE_CONTAINER_NAME:-ds41-flare-loop}"
FLARE_PREFIX_CACHE_DISK="${FLARE_PREFIX_CACHE_DISK:-0}"
FLARE_LOSSLESS_KV_COMPRESSION="${FLARE_LOSSLESS_KV_COMPRESSION:-0}"
FLARE_EXPECTED_GPU_COUNT="${FLARE_EXPECTED_GPU_COUNT:-4}"
FLARE_MIN_HOST_RAM_GIB="${FLARE_MIN_HOST_RAM_GIB:-291}"
FLARE_ESTIMATED_ENGRAM_RAM_GIB="${FLARE_ESTIMATED_ENGRAM_RAM_GIB:-189}"
FLARE_MAX_TOTAL_HOST_RAM_GIB="${FLARE_MAX_TOTAL_HOST_RAM_GIB:-350}"
FLARE_LOOP_DEFAULT_DEPTH="${FLARE_LOOP_DEFAULT_DEPTH:-2}"
FLARE_LOOP_MAX_DEPTH="${FLARE_LOOP_MAX_DEPTH:-2}"
FLARE_LOOP_CD_OMEGA="${FLARE_LOOP_CD_OMEGA:-0.0}"
FLARE_LOOP_MODEL_ALIAS="${FLARE_LOOP_MODEL_ALIAS:-DeepSeek-V4.1-Flash-Loop}"
FLARE_LOOP_ADAPTER_ID="${FLARE_LOOP_ADAPTER_ID:-R5-A@300}"
FLARE_PUBLISHER_KEYS_CONTAINER="${FLARE_PUBLISHER_KEYS_CONTAINER:-/etc/flare/flare-publisher-local.json}"
FLARE_TRUST_STORE_CONTAINER="${FLARE_TRUST_STORE_CONTAINER:-/etc/flare/trust-store.json}"
FLARE_OFFLINE="${FLARE_OFFLINE:-1}"
FLARE_CORESIDENT_ENDPOINTS="${FLARE_CORESIDENT_ENDPOINTS:-http://127.0.0.1:8002,http://127.0.0.1:8012,http://127.0.0.1:8003,http://127.0.0.1:8040}"

strip_trailing_slashes() {
  local p="$1"
  while [ "${#p}" -gt 1 ] && [ "${p%/}" != "${p}" ]; do
    p="${p%/}"
  done
  printf '%s' "${p}"
}

validate_config() {
  log "Validating runtime configuration from ${ENV_FILE}..."

  # Required env variables
  local req_vars=(
    FLARE_IMAGE
    FLARE_REPO
    FLARE_REVISION
    FLARE_MODEL
    FLARE_CONTEXT
    FLARE_MAX_CONCURRENCY
    FLARE_MTP_DRAFT_TOKENS
    FLARE_MTP_BUDGET
    FLARE_MTP_ALPHA
    FLARE_SCHEDULER_POLICY
    FLARE_MEMORY_LIMIT
    FLARE_PREFIX_CACHE_MEMORY
    FLARE_HOME
    FLARE_PUBLISHER_KEYS_HOST
  )
  local v
  for v in "${req_vars[@]}"; do
    eval "[ -n \"\${${v}:-}\" ]" || die "Required variable ${v} is unset or empty in ${ENV_FILE}"
  done

  # Canonical API model name check
  if [ "${FLARE_MODEL}" != "DeepSeek-V4.1-Flash" ]; then
    die "FLARE_MODEL must remain canonical 'DeepSeek-V4.1-Flash' for API/Polisher/Buddy compatibility (got '${FLARE_MODEL}')"
  fi

  # Seccomp safety guardrail: --prefix-cache-disk MUST remain OFF
  if [ "${FLARE_PREFIX_CACHE_DISK}" != "0" ]; then
    die "FLARE_PREFIX_CACHE_DISK must be 0 (--prefix-cache-disk requires io_uring_setup, blocked by Docker default seccomp)"
  fi

  # Lossless KV compression opt-in guardrail
  if [ "${FLARE_LOSSLESS_KV_COMPRESSION}" != "0" ] && [ "${ALLOW_LOSSLESS_KV}" != "1" ]; then
    die "FLARE_LOSSLESS_KV_COMPRESSION=1 requires explicit --allow-lossless-kv flag (only valid for packages exported with ZKV1/GKV1 codec layout)"
  fi

  # Coexistence with stock ds41-flare (/mnt/models/flare MUST remain untouched)
  local normalized_home
  normalized_home="$(strip_trailing_slashes "${FLARE_HOME}")"
  case "${normalized_home}" in
    /mnt/models/flare|/mnt/models/flare/*)
      die "FLARE_HOME (${FLARE_HOME}) overlaps stock /mnt/models/flare; use isolated /mnt/models/flare-loop for 1-command rollback"
      ;;
  esac

  if [ ! -d "${FLARE_HOME}" ]; then
    die "FLARE_HOME directory does not exist: ${FLARE_HOME}"
  fi

  # Container name isolation
  if [ "${FLARE_CONTAINER_NAME}" = "ds41-flare" ] || [ "${FLARE_CONTAINER_NAME}" = "ds41-flash" ]; then
    die "FLARE_CONTAINER_NAME (${FLARE_CONTAINER_NAME}) must not overwrite stock profile name (ds41-flare / ds41-flash)"
  fi

  local svc
  for svc in "${PROTECTED_SERVICES[@]}"; do
    if [ "${FLARE_CONTAINER_NAME}" = "${svc}" ]; then
      die "FLARE_CONTAINER_NAME (${FLARE_CONTAINER_NAME}) collides with protected co-resident service '${svc}'"
    fi
  done

  # Validate loop depth bounds
  if [ "${FLARE_LOOP_DEFAULT_DEPTH}" -lt 1 ] || [ "${FLARE_LOOP_DEFAULT_DEPTH}" -gt "${FLARE_LOOP_MAX_DEPTH}" ]; then
    die "Invalid loop depth configuration: default=${FLARE_LOOP_DEFAULT_DEPTH}, max=${FLARE_LOOP_MAX_DEPTH}"
  fi

  validate_publisher_keys
  log "Configuration guardrails OK (model=${FLARE_MODEL}, home=${FLARE_HOME}, depth=${FLARE_LOOP_DEFAULT_DEPTH}/${FLARE_LOOP_MAX_DEPTH})."
}

validate_publisher_keys() {
  local key_file="${FLARE_PUBLISHER_KEYS_HOST}"
  [ -f "${key_file}" ] || die "Publisher verification key file not found: ${key_file} (provision from rig/flare-publisher-local.json.tmpl)"

  if grep -q '__REPLACE_WITH_' "${key_file}"; then
    die "Publisher key file ${key_file} still contains template placeholder (__REPLACE_WITH_)"
  fi

  if grep -Eqi '(PRIVATE KEY|"private_key"|"secret_key"|"signing_key")' "${key_file}"; then
    die "Refusing to use ${key_file}: detected private/secret key material (public keys only!)"
  fi

  if command -v "${RIG_PYTHON_BIN}" >/dev/null 2>&1; then
    "${RIG_PYTHON_BIN}" - "${key_file}" <<'PY' || die "Publisher key file ${key_file} failed schema validation"
import json
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as fh:
    data = json.load(fh)

if not isinstance(data, list) or len(data) == 0:
    raise SystemExit("publishers.json must be a non-empty JSON array")

for idx, entry in enumerate(data):
    if not isinstance(entry, dict):
        raise SystemExit(f"entry {idx} must be a JSON object")
    for field in ("name", "namespace", "public_key"):
        if field not in entry:
            raise SystemExit(f"entry {idx} missing required field {field!r}")
    pk = entry["public_key"]
    if not isinstance(pk, list) or len(pk) != 32 or not all(not isinstance(b, bool) and isinstance(b, int) and 0 <= b <= 255 for b in pk):
        raise SystemExit(f"entry {idx} public_key must be a 32-byte Ed25519 u8 integer array")
PY
  fi
  log "Publisher key file validated: ${key_file}"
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
  if [ "${gpu_count}" -ne "${FLARE_EXPECTED_GPU_COUNT}" ]; then
    die "Expected ${FLARE_EXPECTED_GPU_COUNT} GPUs, found ${gpu_count}"
  fi

  # Check NVIDIA kernel driver ForceP2P=0x11 parameter
  if [ "${RIG_REQUIRE_FORCE_P2P}" = "1" ]; then
    [ -r "${RIG_NVIDIA_PARAMS_FILE}" ] || die "Cannot read NVIDIA driver params file: ${RIG_NVIDIA_PARAMS_FILE}"
    if ! grep -Eq 'ForceP2P=0x11' "${RIG_NVIDIA_PARAMS_FILE}"; then
      die "NVIDIA driver params (${RIG_NVIDIA_PARAMS_FILE}) missing ForceP2P=0x11"
    fi
  fi

  # Check PCIe P2P topology matrix (every off-diagonal GPU pair must report OK)
  local topo_out
  topo_out="$("${RIG_NVIDIA_SMI_BIN}" topo -p2p r)" || die "Failed to run '${RIG_NVIDIA_SMI_BIN} topo -p2p r'"
  local bad_p2p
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

  # Check Relaxed Ordering (RO=1 -> RlxdOrd+) and Resizable BAR per GPU PCI bus ID
  local bdf short_bdf lspci_out
  while IFS=',' read -r _name _mem bdf; do
    bdf="$(printf '%s' "${bdf}" | awk '{$1=$1; print}')"
    [ -n "${bdf}" ] || continue
    # Normalize 8-hex domain (00000000:01:00.0) to 4-hex (0000:01:00.0) without corrupting 4-hex BDFs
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
  # Verify our stop list never touches protected services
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
  for ep in ${FLARE_CORESIDENT_ENDPOINTS}; do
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
  log "Step 1: Stopping previous Engram LLM container(s) on :${FLARE_PORT} before host RAM check..."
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
    # Brief settle window for Engram host RAM reclamation
    sleep 2
  fi
}

check_host_ram_budget() {
  log "Step 2: Checking host RAM headroom (>=${FLARE_MIN_HOST_RAM_GIB} GiB available, <${FLARE_MAX_TOTAL_HOST_RAM_GIB} GiB projected total)..."
  [ -r "${RIG_MEMINFO_FILE}" ] || die "Cannot read meminfo file: ${RIG_MEMINFO_FILE}"

  local mem_total_kib mem_avail_kib
  mem_total_kib="$(awk '/^MemTotal:/ { print $2; exit }' "${RIG_MEMINFO_FILE}")"
  mem_avail_kib="$(awk '/^MemAvailable:/ { print $2; exit }' "${RIG_MEMINFO_FILE}")"

  [ -n "${mem_total_kib}" ] || die "MemTotal missing in ${RIG_MEMINFO_FILE}"
  [ -n "${mem_avail_kib}" ] || die "MemAvailable missing in ${RIG_MEMINFO_FILE}"

  local total_gib avail_gib other_used_gib prefix_cache_gib projected_total_gib
  total_gib="$(( mem_total_kib / 1048576 ))"
  avail_gib="$(( mem_avail_kib / 1048576 ))"
  other_used_gib="$(( total_gib - avail_gib ))"
  prefix_cache_gib="$(printf '%s' "${FLARE_PREFIX_CACHE_MEMORY}" | sed 's/[^0-9].*$//')"
  [ -n "${prefix_cache_gib}" ] || die "Could not parse numeric GiB from FLARE_PREFIX_CACHE_MEMORY=${FLARE_PREFIX_CACHE_MEMORY}"

  projected_total_gib="$(( other_used_gib + FLARE_ESTIMATED_ENGRAM_RAM_GIB + prefix_cache_gib ))"

  log "Host RAM: total=${total_gib} GiB, available=${avail_gib} GiB, co-resident/OS=${other_used_gib} GiB, projected_total=${projected_total_gib} GiB (Engram=${FLARE_ESTIMATED_ENGRAM_RAM_GIB} GiB + prefix_cache=${prefix_cache_gib} GiB)"

  if [ "${avail_gib}" -lt "${FLARE_MIN_HOST_RAM_GIB}" ]; then
    die "Insufficient available host RAM: ${avail_gib} GiB < required ${FLARE_MIN_HOST_RAM_GIB} GiB (ensure previous Engram container is stopped)"
  fi

  if [ "${projected_total_gib}" -ge "${FLARE_MAX_TOTAL_HOST_RAM_GIB}" ]; then
    die "Projected total host RAM (${projected_total_gib} GiB) meets/exceeds co-resident safety ceiling (${FLARE_MAX_TOTAL_HOST_RAM_GIB} GiB); refusing launch to protect :8002/:8012/:8003/:8040"
  fi

  log "Host RAM budget OK (available ${avail_gib} GiB >= ${FLARE_MIN_HOST_RAM_GIB} GiB; projected total ${projected_total_gib} GiB < ${FLARE_MAX_TOTAL_HOST_RAM_GIB} GiB)."
}

build_docker_cmd() {
  DOCKER_CMD=(
    "${RIG_DOCKER_BIN}" run -d
    --name "${FLARE_CONTAINER_NAME}"
    --restart unless-stopped
    --gpus all
    --ipc=host
    --ulimit memlock=-1
    --ulimit stack=67108864
    -p "${FLARE_BIND_HOST}:${FLARE_PORT}:8000"
    -v "${FLARE_HOME}:/mnt/models/flare-loop:ro"
    -v "${FLARE_PUBLISHER_KEYS_HOST}:${FLARE_PUBLISHER_KEYS_CONTAINER}:ro"
  )

  if [ -n "${FLARE_TRUST_STORE_HOST:-}" ] && [ -f "${FLARE_TRUST_STORE_HOST}" ]; then
    DOCKER_CMD+=(-v "${FLARE_TRUST_STORE_HOST}:${FLARE_TRUST_STORE_CONTAINER}:ro")
  fi

  DOCKER_CMD+=(
    -e "FLARE_HOME=/mnt/models/flare-loop"
    -e "FLARE_MODEL=${FLARE_MODEL}"
    -e "FLARE_LOOP_DEFAULT_DEPTH=${FLARE_LOOP_DEFAULT_DEPTH}"
    -e "FLARE_LOOP_MAX_DEPTH=${FLARE_LOOP_MAX_DEPTH}"
    -e "FLARE_LOOP_CD_OMEGA=${FLARE_LOOP_CD_OMEGA}"
    -e "FLARE_LOOP_ADAPTER_ID=${FLARE_LOOP_ADAPTER_ID}"
    -e "FLARE_LOOP_MODEL_ALIAS=${FLARE_LOOP_MODEL_ALIAS}"
    -e "NVIDIA_VISIBLE_DEVICES=all"
    -e "NCCL_P2P_DISABLE=0"
    "${FLARE_IMAGE}"
    run
    --model "${FLARE_REPO}"
    --revision "${FLARE_REVISION}"
    --served-model-name "${FLARE_MODEL}"
    --host 0.0.0.0
    --port 8000
    --context "${FLARE_CONTEXT}"
    --max-concurrency "${FLARE_MAX_CONCURRENCY}"
    --mtp-draft-tokens "${FLARE_MTP_DRAFT_TOKENS}"
    --mtp-budget "${FLARE_MTP_BUDGET}"
    --mtp-alpha "${FLARE_MTP_ALPHA}"
    --scheduler-policy "${FLARE_SCHEDULER_POLICY}"
    --memory-limit "${FLARE_MEMORY_LIMIT}"
    --prefix-cache-memory "${FLARE_PREFIX_CACHE_MEMORY}"
    --publisher-keys "${FLARE_PUBLISHER_KEYS_CONTAINER}"
    --loop-default-depth "${FLARE_LOOP_DEFAULT_DEPTH}"
    --loop-max-depth "${FLARE_LOOP_MAX_DEPTH}"
    --loop-cd-omega "${FLARE_LOOP_CD_OMEGA}"
    --loop-model-alias "${FLARE_LOOP_MODEL_ALIAS}"
  )

  if [ -n "${FLARE_TRUST_STORE_HOST:-}" ] && [ -f "${FLARE_TRUST_STORE_HOST}" ]; then
    DOCKER_CMD+=(--trust-store "${FLARE_TRUST_STORE_CONTAINER}")
  fi

  if [ "${FLARE_OFFLINE}" = "1" ]; then
    DOCKER_CMD+=(--offline)
  fi

  if [ "${FLARE_LOSSLESS_KV_COMPRESSION}" = "1" ] && [ "${ALLOW_LOSSLESS_KV}" = "1" ]; then
    DOCKER_CMD+=(--lossless-kv-compression)
  fi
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

  # Order invariant: stop previous Engram container FIRST, THEN verify >=291 GiB RAM
  stop_previous_engram_containers
  check_host_ram_budget

  build_docker_cmd

  if [ "${DRY_RUN}" = "1" ]; then
    log "[dry-run] Planned docker run command:"
    printf '  '
    printf '%q ' "${DOCKER_CMD[@]}"
    printf '\n'
    log "[dry-run] Complete (no containers modified; stock /mnt/models/flare untouched)."
    exit 0
  fi

  log "Launching ${FLARE_CONTAINER_NAME} (${FLARE_IMAGE}) serving ${FLARE_MODEL} on ${FLARE_BIND_HOST}:${FLARE_PORT}..."
  "${DOCKER_CMD[@]}"
  check_coresident_services
  log "Container ${FLARE_CONTAINER_NAME} launched. Run mandatory gates: ops/rig/ds41/verify.py, rig-polisher.sh verify, rig-public.sh verify."
}

main
