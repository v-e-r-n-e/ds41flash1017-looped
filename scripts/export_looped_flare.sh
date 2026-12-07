#!/usr/bin/env bash
# Reproduce native SM120 NVIDIA Flare looped DeepSeek-V4.1-Flash (552B MoE)
# without forking Flare's Rust runtime.
#
# Supported profiles:
#   t3-cd03  (default) — v41-000060, T=3 (64 layers), LoopCD-Hidden w=0.3 (best heavy coder: 87.9% LCB)
#   t3-cd00            — v41-000060, T=3 (64 layers), LoopCD off w=0.0    (ablation)
#   t2                 — R5-A@300,   T=2 (52 layers), LoopCD off w=0.0    (best generalist & tools: 96.8% macro, 98% BFCL)
#
# Requirements:
#   - 4x NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB/GPU) + >=320 GB host RAM
#   - NVMe storage with >=600 GB free for WORK_DIR (100s cold boots; ~5 min cached re-exports)
#   - Local HF snapshot of deepseek-ai/DeepSeek-V4.1-Flash-1017
#   - Docker with NVIDIA Container Toolkit + Flare runtime image (ghcr.io/local-inference-lab/flare)
#
# Usage:
#   WORK_DIR=/mnt/models/ds41-loop-ignition \
#   HF_CACHE=/mnt/models/hf-cache \
#   bash scripts/export_looped_flare.sh --mode t3-cd03

set -euo pipefail

MODE="t3-cd03"
WORK_DIR="${WORK_DIR:-$PWD/.flare-loop-work}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
EXPORTER_IMAGE="${EXPORTER_IMAGE:-ghcr.io/local-inference-lab/flare-exporter:latest}"
FLARE_IMAGE="${FLARE_IMAGE:-ghcr.io/local-inference-lab/flare:latest}"
HYPERFLARE_COMMIT="${HYPERFLARE_COMMIT:-d248db6}"
GPUS="${GPUS:-0,1,2,3}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --hf-cache) HF_CACHE="$2"; shift 2 ;;
    --exporter-image) EXPORTER_IMAGE="$2"; shift 2 ;;
    --flare-image) FLARE_IMAGE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,25p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  t3-cd03)
    ADAPTER_SUBDIR="v41-000060"
    LOOP_DEPTH=3
    LOOP_CD_OMEGA="0.3"
    REPO_ID="local/deepseek-v4.1-flash-loop-v41-t3-cd03"
    ;;
  t3-cd00)
    ADAPTER_SUBDIR="v41-000060"
    LOOP_DEPTH=3
    LOOP_CD_OMEGA="0.0"
    REPO_ID="local/deepseek-v4.1-flash-loop-v41-t3-cd00"
    ;;
  t2)
    ADAPTER_SUBDIR="R5-A@300"
    LOOP_DEPTH=2
    LOOP_CD_OMEGA="0.0"
    REPO_ID="local/deepseek-v4.1-flash-loop-r5a300-t2"
    ;;
  *)
    echo "ERROR: --mode must be one of: t3-cd03, t3-cd00, t2 (got '$MODE')" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_SCRIPT="$REPO_ROOT/flare/ignition/deepseek41_loop/patch_hyperflare_recipes.py"

if [[ ! -f "$PATCH_SCRIPT" ]]; then
  echo "ERROR: Missing patcher script: $PATCH_SCRIPT" >&2
  exit 1
fi

BASE_SNAPSHOT="$(find "$HF_CACHE/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1 || true)"
if [[ -z "$BASE_SNAPSHOT" ]]; then
  echo "ERROR: Could not find deepseek-ai/DeepSeek-V4.1-Flash-1017 snapshot under $HF_CACHE/hub/" >&2
  echo "Download it first with:" >&2
  echo "  huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017" >&2
  exit 1
fi
BASE_REV="$(basename "$BASE_SNAPSHOT")"

echo "=== Native NVIDIA Flare Looped Export ==="
echo "  Mode:          $MODE (adapter=$ADAPTER_SUBDIR, T=$LOOP_DEPTH, LoopCD omega=$LOOP_CD_OMEGA)"
echo "  Base snapshot: $BASE_SNAPSHOT"
echo "  Work dir:      $WORK_DIR"
echo "  Exporter img:  $EXPORTER_IMAGE"

mkdir -p "$WORK_DIR"/{home,tmp,triton-cache,inductor-cache,flashinfer-cache,adapters,flare-runtime-home}
chmod 1777 "$WORK_DIR/tmp"
cp "$PATCH_SCRIPT" "$WORK_DIR/patch_hyperflare_recipes.py"

# 1. Clone and pin hyperflare-recipes
if [[ ! -d "$WORK_DIR/hyperflare-recipes/.git" ]]; then
  echo "=== Cloning local-inference-lab/hyperflare-recipes ($HYPERFLARE_COMMIT) ==="
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$WORK_DIR/hyperflare-recipes"
  git -C "$WORK_DIR/hyperflare-recipes" checkout "$HYPERFLARE_COMMIT"
fi

# 2. Download loop adapter weights from sliderforthewin/Looped-DeepSeek-V4.1-Flash
if [[ ! -f "$WORK_DIR/adapters/$ADAPTER_SUBDIR/loop.json" ]]; then
  echo "=== Downloading adapter $ADAPTER_SUBDIR from sliderforthewin/Looped-DeepSeek-V4.1-Flash ==="
  python3 - "$MODE" "$WORK_DIR/adapters/$ADAPTER_SUBDIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

mode, out_dir = sys.argv[1], Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
if mode == "t2":
    snapshot_download(
        repo_id="sliderforthewin/Looped-DeepSeek-V4.1-Flash",
        allow_patterns=["R5-A@300/*"],
        local_dir=str(out_dir.parent),
    )
else:
    snapshot_download(
        repo_id="sliderforthewin/Looped-DeepSeek-V4.1-Flash",
        allow_patterns=["loop.json", "entry.safetensors", "core/*", "coda/*"],
        local_dir=str(out_dir),
    )
PY
fi

# 3. Apply our external recurrent-depth patch to hyperflare-recipes
echo "=== Patching hyperflare-recipes with deepseek41_loop (T=2 / T=3 + LoopCD + pointer sharing) ==="
python3 "$WORK_DIR/patch_hyperflare_recipes.py" --recipes-dir "$WORK_DIR/hyperflare-recipes"

# 4. Run Ignition export inside container with all SM120 fixes
echo "=== Running Ignition export (first run builds b12x cache; subsequent exports take ~5 min on NVMe) ==="
docker rm -f ds41-loop-ignition-export 2>/dev/null || true
docker run --rm --name ds41-loop-ignition-export \
  --gpus all --ipc=host --shm-size=64g \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=1048576:1048576 \
  --security-opt seccomp=unconfined \
  -v "$WORK_DIR:/work" \
  -v "$HF_CACHE:/hf-cache:ro" \
  -e HOME=/work/home \
  -e HF_HOME=/hf-cache \
  -e TMPDIR=/work/tmp \
  -e TRITON_CACHE_DIR=/work/triton-cache \
  -e TORCHINDUCTOR_CACHE_DIR=/work/inductor-cache \
  -e FLASHINFER_WORKSPACE_BASE=/work/flashinfer-cache \
  -e "DSV41_FLARE_LOOP_ADAPTER_DIR=/work/adapters/$ADAPTER_SUBDIR" \
  -e "DSV41_FLARE_LOOP_DEPTH=$LOOP_DEPTH" \
  -e "DSV41_FLARE_LOOP_CD_OMEGA=$LOOP_CD_OMEGA" \
  -e "DSV41_FLARE_LOOP_CD_REF=prev" \
  --workdir /work/hyperflare-recipes \
  --entrypoint bash "$EXPORTER_IMAGE" -c "set -eo pipefail
rm -f /etc/apt/sources.list.d/cuda* /etc/apt/sources.list.d/nvidia*
apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential pkg-config liburing-dev >/dev/null
if [[ ! -x .venv/bin/ignition ]]; then
  uv sync --frozen
fi
.venv/bin/ignition export /hf-cache/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/$BASE_REV \
  --repo-id $REPO_ID \
  --gpus $GPUS \
  --max-concurrency $MAX_CONCURRENCY \
  --mtp-draft-tokens $MTP_DRAFT_TOKENS \
  --verbose 2>&1 | tee /work/export_${MODE}.log
cp /work/home/.config/flare/development-publisher.json /work/publisher-public.json
chmod 644 /work/publisher-public.json"

CORE_DIR="$(ls -dt "$WORK_DIR/home/.cache/flare/cores/models/$BASE_REV"/gb202-tp4-* | head -n 1)"
FINGERPRINT="$(python3 - "$WORK_DIR/publisher-public.json" <<'PY'
import hashlib, json, sys
pub = json.loads(open(sys.argv[1]).read())[0]["public_key"]
print(hashlib.sha256(bytes(pub)).hexdigest())
PY
)"

cat <<EOF

=== EXPORT COMPLETE ===
  Core directory: $CORE_DIR
  Publisher JSON: $WORK_DIR/publisher-public.json
  Key SHA-256:    $FINGERPRINT

Launch on unmodified NVIDIA Flare:

docker run -d --name ds41-flare-loop-${MODE} \\
  --gpus all --ipc=host --shm-size=64g --ulimit memlock=-1:-1 \\
  --restart unless-stopped -p 8000:8000 \\
  -v "$WORK_DIR/flare-runtime-home:/home/flare" \\
  -v "$CORE_DIR:/core:ro" \\
  -v "$WORK_DIR/publisher-public.json:/etc/flare/publisher.json:ro" \\
  "$FLARE_IMAGE" \\
  run /core/model.safetensors --offline --publisher-keys /etc/flare/publisher.json \\
  --gpus $GPUS --host 0.0.0.0 --port 8000 --served-model-name DeepSeek-V4.1-Flash \\
  --max-concurrency $MAX_CONCURRENCY --mtp-draft-tokens $MTP_DRAFT_TOKENS \\
  --mtp-adaptive-verification --mtp-max-verification-token-budget 128 \\
  --mtp-adaptive-verification-alpha 0.6 --scheduler-policy throughput \\
  --embedding-table-storage ram --prefix-cache-memory 112G \\
  --kv-cache-limit memory --memory-limit -2G \\
  --dangerously-approve-key $FINGERPRINT \\
  --dangerously-accept-publisher local-development
EOF
