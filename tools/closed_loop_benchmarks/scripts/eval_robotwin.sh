#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/env/activate.sh"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$ROOT/env/cache/extensions/robotwin"
# Isolate CUDA/PyTorch runtime kernel caches for concurrent simulation processes.
SIM_CACHE=$(mktemp -d /tmp/kairos-robotwin-kernels.XXXXXXXX)
export CUDA_CACHE_PATH="$SIM_CACHE/cuda" PYTORCH_KERNEL_CACHE_PATH="$SIM_CACHE/torch"
export WARP_CACHE_PATH="$SIM_CACHE/warp" MPLCONFIGDIR="$SIM_CACHE/mpl"
mkdir -p "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH" "$WARP_CACHE_PATH" "$MPLCONFIGDIR"
trap 'rm -rf -- "$SIM_CACHE"' EXIT
export PYTHONUNBUFFERED=1
cd "$ROOT"
"$ROOT/env/prefixes/robotwin/bin/python" -m evaluation.run_robotwin "$@"
