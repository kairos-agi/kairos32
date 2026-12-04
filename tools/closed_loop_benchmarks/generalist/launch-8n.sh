#!/usr/bin/env bash
set -Eeuo pipefail
unset PYTHONOPTIMIZE
EXP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(cd "$EXP/.." && pwd)
TRAIN=$(cd "$BENCH/../.." && pwd)
export KAIROS_NATIVE_PROFILE=Generalist KAIROS_NUM_INFERENCE_STEPS=5
ONLY=${KAIROS_FINAL_ONLY:-}; PLAN=0; QUICK=0; GPUS=0,1,2,3,4,5,6,7; WORKERS=4
while (($#)); do
  case "$1" in
    --plan) PLAN=1; shift ;;
    --quick|--workers-per-gpu|--gpus)
      if [[ $ONLY == robocasa50 && $1 == --gpus ]]; then
        [[ ${2:-} =~ ^[0-9]+$ ]] || { echo 'Select one physical GPU for RC50' >&2; exit 2; }
        export RC50_SINGLE_GPU=$2
      fi
      [[ $ONLY == robocasa50 || $ONLY == libero || $ONLY == libero_plus || $ONLY == robotwin ]] || { echo "$1 requires a single LIBERO, Plus or RoboTwin benchmark" >&2; exit 2; }
      case "$1" in
        --gpus) [[ ${2:-} =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2; GPUS=$2 ;;
        *) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || exit 2; if [[ $1 == --quick ]]; then QUICK=$2; else WORKERS=$2; fi ;;
      esac; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
# Explicit environment takes precedence over the saved installer paths.
ck=${KAIROS_CHECKPOINT:-}; enc=${KAIROS_TEXT_ENCODER:-}; vae=${KAIROS_VAE:-}
if [[ -f $BENCH/env/models.env ]]; then source "$BENCH/env/models.env"; fi
export KAIROS_TEXT_ENCODER=${enc:-${KAIROS_TEXT_ENCODER:-}} KAIROS_VAE=${vae:-${KAIROS_VAE:-}}
if [[ -n $KAIROS_TEXT_ENCODER ]]; then KAIROS_TEXT_ENCODER=$(realpath "$KAIROS_TEXT_ENCODER"); fi
if [[ -n $KAIROS_VAE ]]; then KAIROS_VAE=$(realpath "$KAIROS_VAE"); fi
MODEL=Generalist
CHECKPOINT=$(realpath "${ck:-${KAIROS_CHECKPOINT:-$BENCH/checkpoints/Generalist/model.safetensors}}")
[[ -s $CHECKPOINT && ${CHECKPOINT##*/} == model.safetensors ]] || { echo 'Require completed model.safetensors' >&2; exit 2; }
WORK=$(dirname "$CHECKPOINT"); TAG="Generalist-pruned-input-output${ONLY:+-$ONLY}${KAIROS_RUN_TAG:+-$KAIROS_RUN_TAG}"
RANK=${MLP_ROLE_INDEX:-0}
export KAIROS_TRAINING_ROOT="$TRAIN" KAIROS_CHECKPOINT="$CHECKPOINT" KAIROS_BENCHMARK_ROOT="$BENCH"
export KAIROS_TRAIN_WORKDIR="$WORK" KAIROS_EVAL_PROFILE=all_data KAIROS_HEADS_BINDING="$BENCH/checkpoints/Generalist/binding.json"
export QWORLD_CO_DENOISE=mutual QWORLD_ACTION_FFN_MODE=dual KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE=0
export KAIROS_INACTIVE_SLOT_MODE=uas_input_mask_v1 QWORLD_FILE_CLIENT_NAME=local QW_NUM_INFERENCE_STEPS=5
export PYTHONPATH="$TRAIN:$BENCH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export KAIROS_ROBOTWIN_COST_PROFILE="$EXP/robotwin_tail_costs.json"
export KAIROS_ROBOTWIN_COST_PROVENANCE="$EXP/robotwin_tail_costs_provenance.json"
cd "$BENCH"
if [[ -n ${KAIROS_EVAL_RUNTIME:-} ]]; then
  python3 "$TRAIN/scripts/use_eval_runtime.py" "${ONLY:-final}" "$KAIROS_EVAL_RUNTIME"
fi
python3 "$TRAIN/scripts/check_eval_assets.py"
python3 "$TRAIN/scripts/install_eval_weight.py" "$CHECKPOINT"
source "$BENCH/env/activate.sh"
# Keep runtime compilation, Python bytecode and service logs on node-local tmpfs.
LOCAL_TMP_BASE=${KAIROS_LOCAL_TMP_BASE:-/dev/shm}
mkdir -p "$LOCAL_TMP_BASE"
LOCAL_TMP=$(mktemp -d "$LOCAL_TMP_BASE/kairos-eval-Generalist-r${RANK}.XXXXXXXX")
export KAIROS_NODE_TMP="$LOCAL_TMP"
export TMPDIR="$LOCAL_TMP/tmp" TMP="$LOCAL_TMP/tmp" TEMP="$LOCAL_TMP/tmp"
export XDG_CACHE_HOME="$LOCAL_TMP/xdg" PYTHONPYCACHEPREFIX="$LOCAL_TMP/pycache"
export TRITON_CACHE_DIR="$LOCAL_TMP/triton" TORCHINDUCTOR_CACHE_DIR="$LOCAL_TMP/inductor"
export TORCH_EXTENSIONS_DIR="$LOCAL_TMP/extensions" PYTORCH_KERNEL_CACHE_PATH="$LOCAL_TMP/cuda-kernel"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
PY="$BENCH/env/runtimes/python310/bin/python3"
KP="$BENCH/env/prefixes/kairos/bin/python"
case "$ONLY" in ''|libero|libero_plus|robotwin|robocasa50) ;; *) exit 2;; esac
unset RC50_REFERENCE_CASE
if [[ $ONLY == robocasa50 && $QUICK == 1 ]]; then export RC50_REFERENCE_CASE=1 RC50_SINGLE_GPU=${RC50_SINGLE_GPU:-0}; fi
if [[ $ONLY == robocasa50 && $QUICK -le 1 ]]; then
    if ((PLAN)); then exec bash "$EXP/rc50/launch.sh" --plan; fi
    [[ $RANK == 0 ]] || exit 0
    exec bash "$EXP/rc50/launch.sh"
fi
if [[ -z $ONLY && $PLAN == 1 ]]; then
    KAIROS_NODE_TMP="$LOCAL_TMP" bash "$EXP/rc50/launch.sh" --plan
    export KAIROS_EVAL_SHARD_COUNT=7 KAIROS_EVAL_SHARD_INDEX=0 KAIROS_EVAL_WORKERS_PER_NODE=32
    "$PY" -u "$EXP/suite-8n.py" --audit-plan
    exit
fi
if [[ -z $ONLY ]]; then
[[ ${MLP_WORKER_NUM:-} == 8 && "$RANK" =~ ^[0-7]$ ]] || { echo 'Require 8 nodes and rank 0..7' >&2; exit 2; }
fi
exec > >(tee -a "$LOCAL_TMP/worker-$RANK.log") 2>&1
printf 'model %s rank %s local_tmp=%s\n' "$MODEL" "$RANK" "$LOCAL_TMP"
if [[ -z $ONLY && "$RANK" == 0 ]]; then
    exec env KAIROS_NODE_TMP="$LOCAL_TMP" bash "$EXP/rc50/launch.sh"
fi
export KAIROS_EVAL_SHARD_COUNT=7 KAIROS_EVAL_SHARD_INDEX=$((RANK-1))
benchmarks=(libero libero_plus robotwin)
if [[ -n $ONLY ]]; then
    [[ ${MLP_WORKER_NUM:-1} == 1 && $RANK == 0 ]] || exit 2
    export KAIROS_EVAL_SHARD_COUNT=1 KAIROS_EVAL_SHARD_INDEX=0
    benchmarks=("$ONLY")
fi
IFS=, read -ra devices <<< "$GPUS"
export KAIROS_EVAL_WORKERS_PER_NODE=$((${#devices[@]} * WORKERS)) KAIROS_EVAL_DISABLE_POOL_BARRIER=1
extra=(--debug-jobs-per-benchmark "$QUICK")
if ((PLAN)); then extra+=(--plan); else
"$KP" -m evaluation.g32_runtime preflight --training-root "$TRAIN" --checkpoint "$CHECKPOINT" --evaluation-root "$BENCH"
GRAPHICS_ENV=$("$PY" -m evaluation.graphics_bootstrap "$LOCAL_TMP/graphics-cache")
eval "$GRAPHICS_ENV"
fi
exec "$PY" -u "$EXP/suite-8n.py" --workdir "$WORK" --training-root "$TRAIN" --checkpoint-pattern "model.safetensors" \
    --benchmarks "${benchmarks[@]}" --gpus "$GPUS" --workers-per-gpu "$WORKERS" "${extra[@]}" \
    --port 26650 --ready-timeout 1800 --once --result-tag "$TAG" --robocasa-aligned --short-window-protocol --retry-incomplete
