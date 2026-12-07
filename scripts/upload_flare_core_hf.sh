#!/usr/bin/env bash
# Safely upload a pre-compiled SM120 NVIDIA Flare looped core to HuggingFace.
#
# SAFETY INVARIANT:
#   - Uploads ONLY the exported core (model.safetensors, deployments/, weights/),
#     publisher-public.json (PUBLIC Ed25519 key), and HF_MODEL_CARD.md (as README.md).
#   - NEVER touches or uploads development-signing-key.pem or any private file.
#
# Usage (run directly on the host holding the NVMe Flare core):
#   export HF_TOKEN="hf_..."
#   bash scripts/upload_flare_core_hf.sh --repo v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE --mode t3-cd03
#   bash scripts/upload_flare_core_hf.sh --repo v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE --mode t2 --revision r5a300-t2

set -euo pipefail

REPO_ID="v-e-r-n-e/DeepSeek-V4.1-Flash-1017-Looped-FLARE"
MODE="t3-cd03"
REVISION="main"
IGNITION_ROOT="${IGNITION_ROOT:-/mnt/models/ds41-loop-ignition}"
BASE_REV="${BASE_REV:-1bae0e1088993b9b82de08f59de5be5a34e42170}"
MODEL_CARD="${MODEL_CARD:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/docs/HF_MODEL_CARD.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO_ID="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --ignition-root) IGNITION_ROOT="$2"; shift 2 ;;
    --model-card) MODEL_CARD="$2"; shift 2 ;;
    -h|--help) sed -n '1,18p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  t3-cd03) CORE_TAG="gb202-tp4-202612051901" ;;
  t3-cd00) CORE_TAG="gb202-tp4-202612061958" ;;
  t2)      CORE_TAG="gb202-tp4-202612050059" ;;
  *) echo "ERROR: --mode must be t3-cd03, t3-cd00, or t2" >&2; exit 2 ;;
esac

CORE_DIR="$IGNITION_ROOT/home/.cache/flare/cores/models/$BASE_REV/$CORE_TAG"
PUB_JSON="$IGNITION_ROOT/publisher-public.json"

if [[ ! -f "$CORE_DIR/model.safetensors" ]]; then
  echo "ERROR: Core not found at $CORE_DIR" >&2
  exit 1
fi
if [[ ! -f "$PUB_JSON" ]]; then
  echo "ERROR: Missing public publisher JSON: $PUB_JSON" >&2
  exit 1
fi
if [[ ! -f "$MODEL_CARD" ]]; then
  echo "ERROR: Missing model card: $MODEL_CARD" >&2
  exit 1
fi

# Verify no private key anywhere inside CORE_DIR
if find "$CORE_DIR" -name "*.pem" -o -name "*signing-key*" | grep -q .; then
  echo "ABORT: Private key file detected inside $CORE_DIR!" >&2
  exit 1
fi

# Stage lightweight hardlinked upload tree (0 extra disk space on same NVMe!)
STAGE_DIR="$IGNITION_ROOT/.hf-upload-stage-$MODE"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -al "$CORE_DIR/model.safetensors" "$STAGE_DIR/model.safetensors"
cp -al "$CORE_DIR/deployments" "$STAGE_DIR/deployments"
cp -al "$CORE_DIR/weights" "$STAGE_DIR/weights"
cp "$PUB_JSON" "$STAGE_DIR/publisher.json"
cp "$MODEL_CARD" "$STAGE_DIR/README.md"

if [[ -x "$HOME/.hf-venv/bin/python3" ]]; then
  PYTHON_BIN="$HOME/.hf-venv/bin/python3"
  HF_BIN="$HOME/.hf-venv/bin/hf"
elif [[ -x "$IGNITION_ROOT/hyperflare-recipes/.venv/bin/python3" ]]; then
  PYTHON_BIN="$IGNITION_ROOT/hyperflare-recipes/.venv/bin/python3"
  HF_BIN="$IGNITION_ROOT/hyperflare-recipes/.venv/bin/hf"
else
  PYTHON_BIN="$(command -v python3)"
  HF_BIN="$(command -v hf || true)"
fi

echo "=== Uploading $MODE ($CORE_TAG) -> https://huggingface.co/$REPO_ID (revision=$REVISION) ==="
"$PYTHON_BIN" - "$REPO_ID" "$REVISION" <<'PY'
import sys
from huggingface_hub import HfApi

repo_id, revision = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
if revision != "main":
    api.create_branch(repo_id=repo_id, branch=revision, repo_type="model", exist_ok=True)
PY

if [[ -n "${HF_BIN:-}" && -x "$HF_BIN" ]]; then
  "$HF_BIN" upload "$REPO_ID" "$STAGE_DIR" . \
    --repo-type model \
    --revision "$REVISION" \
    --exclude "*.pem" \
    --exclude "*signing-key*" \
    --exclude ".DS_Store" \
    --commit-message "Upload pre-compiled SM120 Flare core ($MODE / $CORE_TAG)"
else
  "$PYTHON_BIN" - "$REPO_ID" "$REVISION" "$STAGE_DIR" "$MODE" "$CORE_TAG" <<'PY'
import sys
from huggingface_hub import HfApi

repo_id, revision, stage_dir, mode, core_tag = sys.argv[1:6]
HfApi().upload_folder(
    repo_id=repo_id,
    repo_type="model",
    revision=revision,
    folder_path=stage_dir,
    ignore_patterns=["*.pem", "*signing-key*", ".DS_Store"],
    commit_message=f"Upload pre-compiled SM120 Flare core ({mode} / {core_tag})",
)
PY
fi
echo "Upload complete: https://huggingface.co/$REPO_ID/tree/$REVISION"

rm -rf "$STAGE_DIR"
