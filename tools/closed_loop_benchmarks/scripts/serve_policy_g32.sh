#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd -- "$ROOT/../.." && pwd)
export KAIROS_TRAINING_ROOT="$REPO"
: "${KAIROS_CHECKPOINT:?Set completed G32 EMA checkpoint}"
[[ ${KAIROS_EVAL_PROFILE:-} == all_data ]] || { echo 'Require all_data profile' >&2; exit 2; }
source "$ROOT/env/activate.sh"
export KAIROS_ENV="$ROOT/env/prefixes/kairos"
export CUDA_HOME="$ROOT/env/tools/cuda_126"
export PATH="$KAIROS_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$KAIROS_ENV/lib/python3.10/site-packages/torch/lib:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$REPO:$ROOT"
export KAIROS_TRAINING_ROOT="$REPO"
export KAIROS_NUM_INFERENCE_STEPS=5
export KAIROS_RM_SYS_PROMPT_IN_VLM=0
export KAIROS_DROP_IMG_IN_VLM=0
export KAIROS_FLEX_COMPILE_MODE=${KAIROS_FLEX_COMPILE_MODE:-default}
export KAIROS_FLEX_SAFE_DEFAULT=${KAIROS_FLEX_SAFE_DEFAULT:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Separate each serving process's writable compiler caches across both workers.
CACHE_TAG="${HOSTNAME:-worker}-gpu${CUDA_VISIBLE_DEVICES:-0}-pid$$"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/env/cache/inductor/$CACHE_TAG"
export TRITON_CACHE_DIR="$ROOT/env/cache/triton/$CACHE_TAG"
export TORCH_EXTENSIONS_DIR="$ROOT/env/cache/extensions/$CACHE_TAG"
export CUDA_CACHE_PATH="$ROOT/env/cache/cuda/$CACHE_TAG"
mkdir -p "$CUDA_CACHE_PATH"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec "$KAIROS_ENV/bin/python" -u -m evaluation.server --training-root "$KAIROS_TRAINING_ROOT" \
  --checkpoint "$KAIROS_CHECKPOINT" --scratch "$ROOT/env/cache/runtime/$CACHE_TAG" \
  --host "${KAIROS_SERVER_HOST:-127.0.0.1}" --port "${KAIROS_SERVER_PORT:-13850}"
