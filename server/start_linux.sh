#!/usr/bin/env bash
# Lumine2 server launcher for Linux / WSL2 (uv-based, no installer state).
#
#   bash start_linux.sh [--model-path /path/to/checkpoint] [server args]
#
# Environment:
#   MODEL_PATH   Local checkpoint directory.  If unset, the checkpoint is
#                downloaded from MODEL_REPO (default sho0501/Lumine2-EN-4bit-W4A16)
#                into ./models/<repo-name> via uv-run huggingface_hub.
#   DRY_RUN=1    Print the resolved environment and the launch command,
#                then exit without creating the venv, downloading the
#                model, or starting the server.
#
# Fastest settings are ON by default and can each be overridden from the
# environment (the ${VAR:-default} expansions below):
#   VISION_PRUNE_KEEP_RATIO=0.50   GeoPrune+STC-Pruner vision-token pruning
#   VISION_PRUNE_SINK_ALPHA=0.15   DriveSink-style sink compensation
#   STC_CACHER_ENABLE=1            STC-Cacher ViT temporal patch caching
#   STC_CACHER_ACTIVE_RATIO=0.60
#   MAX_LEN=16384, KV_CACHE_DTYPE=fp8
# Restore 100% accuracy with:  VISION_PRUNE_KEEP_RATIO=1.0 STC_CACHER_ENABLE=0
# Save VRAM with:              EMBED_TOKENS_CPU=1
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

MODEL_REPO="${MODEL_REPO:-sho0501/Lumine2-EN-4bit-W4A16}"
export VISION_PRUNE_KEEP_RATIO="${VISION_PRUNE_KEEP_RATIO:-0.50}"
export VISION_PRUNE_SINK_ALPHA="${VISION_PRUNE_SINK_ALPHA:-0.15}"
export STC_CACHER_ENABLE="${STC_CACHER_ENABLE:-1}"
export STC_CACHER_ACTIVE_RATIO="${STC_CACHER_ACTIVE_RATIO:-0.60}"
export MAX_LEN="${MAX_LEN:-16384}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

ARGS=()
while (($#)); do
    case "$1" in
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${MODEL_PATH:-}" ]]; then
    MODEL_PATH="$SCRIPT_DIR/models/${MODEL_REPO##*/}"
fi
export MODEL_PATH

SERVER_CMD=("$SCRIPT_DIR/.venv/bin/python" -m sash.server
            --model "$MODEL_PATH" --host "${SERVER_HOST:-127.0.0.1}"
            --port "${PORT:-8000}" "${ARGS[@]}")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[Lumine2] DRY_RUN=1 -- resolved launch configuration:"
    echo "  MODEL_REPO=$MODEL_REPO"
    echo "  MODEL_PATH=$MODEL_PATH"
    echo "  VISION_PRUNE_KEEP_RATIO=$VISION_PRUNE_KEEP_RATIO"
    echo "  VISION_PRUNE_SINK_ALPHA=$VISION_PRUNE_SINK_ALPHA"
    echo "  STC_CACHER_ENABLE=$STC_CACHER_ENABLE"
    echo "  STC_CACHER_ACTIVE_RATIO=$STC_CACHER_ACTIVE_RATIO"
    echo "  MAX_LEN=$MAX_LEN"
    echo "  KV_CACHE_DTYPE=$KV_CACHE_DTYPE"
    printf '  CMD:'
    printf ' %q' "${SERVER_CMD[@]}"
    printf '\n'
    exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] uv is not installed." >&2
    echo "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
    echo "[Lumine2] Creating Python 3.12 virtual environment via uv..."
    uv venv --python 3.12 .venv
fi

echo "[Lumine2] Syncing Linux dependencies (SM80/SM89 prebuilt stack)..."
uv pip install --python .venv/bin/python -r requirements-sm80.txt
uv pip install --python .venv/bin/python \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
    "https://github.com/sgl-project/whl/releases/download/v0.3.14.post1/sgl_kernel-0.3.14.post1+cu128-cp310-abi3-manylinux2014_x86_64.whl"
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.8.0" "torchvision==0.23.0"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "[Lumine2] Downloading model $MODEL_REPO -> $MODEL_PATH ..."
    uv pip install --python .venv/bin/python huggingface_hub
    .venv/bin/python - "$MODEL_REPO" "$MODEL_PATH" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
PYEOF
fi

echo "[Lumine2] Starting server (MODEL=$MODEL_PATH, KV_CACHE_DTYPE=$KV_CACHE_DTYPE, MAX_LEN=$MAX_LEN, VISION_PRUNE_KEEP_RATIO=$VISION_PRUNE_KEEP_RATIO, STC_CACHER_ENABLE=$STC_CACHER_ENABLE)..."
exec "${SERVER_CMD[@]}"
