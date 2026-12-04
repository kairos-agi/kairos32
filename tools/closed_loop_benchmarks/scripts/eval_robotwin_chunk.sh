#!/usr/bin/env bash
set -euo pipefail
export KAIROS_CHUNK_WRAPPER_START_S=$(date +%s)
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/env/activate.sh"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$ROOT/env/cache/extensions/robotwin"
# Chunk workers repeatedly start the same simulator/toolchain. Reuse each
# machine's local cache across chunks without sending cache traffic to vePFS.
CACHE_ROOT=${KAIROS_ROBOTWIN_CACHE_ROOT:-"${TMPDIR:-/tmp}/kairos-robotwin-cache"}
CACHE_HOST=$(hostname -s 2>/dev/null || hostname)
CACHE_ID=$(printf '%s' "${KAIROS_CHECKPOINT:-checkpoint}:${KAIROS_ROBOTWIN_CACHE_PROTOCOL:-v3}" | sha256sum | cut -c1-16)
SIM_CACHE="$CACHE_ROOT/$CACHE_HOST/$CACHE_ID"
mkdir -p "$SIM_CACHE/cuda" "$SIM_CACHE/torch" "$SIM_CACHE/warp" "$SIM_CACHE/mpl"
export CUDA_CACHE_PATH="$SIM_CACHE/cuda"
export PYTORCH_KERNEL_CACHE_PATH="$SIM_CACHE/torch"
export WARP_CACHE_PATH="$SIM_CACHE/warp"
export MPLCONFIGDIR="$SIM_CACHE/mpl"
export PYTHONUNBUFFERED=1
cd "$ROOT"
"$ROOT/env/prefixes/robotwin/bin/python" -m evaluation.run_robotwin_chunk "$@"
