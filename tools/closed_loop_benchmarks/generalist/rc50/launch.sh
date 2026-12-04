#!/usr/bin/env bash
set -Eeuo pipefail
unset PYTHONOPTIMIZE
export RC_EXP=$(cd -- "$(dirname -- "$0")" && pwd)
BENCH=$(cd "$RC_EXP/../.." && pwd)
export KAIROS_TRAINING_ROOT=$(cd "$BENCH/../.." && pwd)
export KAIROS_NATIVE_PROFILE=Generalist
export KAIROS_HEADS_BINDING="$BENCH/checkpoints/Generalist/binding.json"
export KAIROS_CHECKPOINT="${KAIROS_CHECKPOINT:-$BENCH/checkpoints/Generalist/model.safetensors}"
export KAIROS_TRAIN_WORKDIR=$(dirname "$KAIROS_CHECKPOINT")
[[ -s "$KAIROS_CHECKPOINT" ]]
export KAIROS_EVAL_PROFILE=all_data QWORLD_CO_DENOISE=mutual QWORLD_ACTION_FFN_MODE=dual KAIROS_EVAL_DISABLE_LATENT_ACTION_CODENOISE=0
export KAIROS_INACTIVE_SLOT_MODE=uas_input_mask_v1 QWORLD_FILE_CLIENT_NAME=local QW_NUM_INFERENCE_STEPS=5 PYTHONHASHSEED=0
: "${RLDX_ROOT:?Set RLDX_ROOT to the pinned RLDX kitchen checkout (docs/EVALUATION.md)}"
RLDX_ROOT=$(cd "$RLDX_ROOT" && pwd); export RLDX_ROOT
export GR00T_ROOT="$RLDX_ROOT" SIM="${RLDX_SIM_PYTHON:-$(dirname "$RLDX_ROOT")/envs/kitchen/bin/python}"
[[ -x $SIM ]] || { echo "Missing RLDX kitchen Python: $SIM" >&2; exit 2; }
KP="$BENCH/env/prefixes/kairos/bin/python"
RC_LOCAL_ROOT="${KAIROS_NODE_TMP:?}/rc50"
if [[ ${1:-} == --plan ]]; then RC_RUN=$(mktemp -d "$KAIROS_NODE_TMP/rc50-plan.XXXXXXXX"); else
  result_root=${RC50_RESULTS_ROOT:-$BENCH/env/results/rc50}; mkdir -p "$result_root"
  RC_RUN=$(mktemp -d "$(cd "$result_root" && pwd)/run.XXXXXXXX")
fi
export RC_RUN RC_RESULTS="$RC_LOCAL_ROOT/results" RC_AUDIT="$RC_RUN/audit" RC_LOGS="$RC_RUN/logs"
# Never reuse videos or receipts from an earlier process.
RC_RESULTS=$(mktemp -d "$KAIROS_NODE_TMP/rc50-videos.XXXXXXXX")
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NO_ALBUMENTATIONS_UPDATE=1
unset TRAJECTORY_DIR || :
export PYTHONPATH="$RC_EXP:$RLDX_ROOT/external_dependencies/robocasa:$RLDX_ROOT:$RLDX_ROOT/run_scripts/eval/robocasa_kitchen:$KAIROS_TRAINING_ROOT:$BENCH"
source "$BENCH/env/activate.sh"
export TMPDIR="$RC_LOCAL_ROOT/tmp" TMP="$RC_LOCAL_ROOT/tmp" TEMP="$RC_LOCAL_ROOT/tmp"
export PYTHONPYCACHEPREFIX="$RC_LOCAL_ROOT/pycache" XDG_CACHE_HOME="$RC_LOCAL_ROOT/xdg"
export TRITON_CACHE_DIR="$RC_LOCAL_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$RC_LOCAL_ROOT/inductor"
mkdir -p "$RC_LOCAL_ROOT" "$RC_LOGS" "$RC_RESULTS" "$RC_AUDIT" "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
cd "$RC_EXP"
python3 "$KAIROS_TRAINING_ROOT/scripts/check_rc50_sources.py" "$RLDX_ROOT" --assets
"$KP" -m evaluation.g32_runtime preflight --training-root "$KAIROS_TRAINING_ROOT" --checkpoint "$KAIROS_CHECKPOINT" --evaluation-root "$BENCH" > "$RC_RUN/cpu-preflight.json"
# On CPU-only hosts, importing robosuite initializes EGL before any rollout.
# Check installed distribution versions here; the live import follows driver setup below.
"$SIM" -c 'from importlib.metadata import version; assert tuple(map(version,("robosuite","mujoco","gymnasium")))==("1.5.1","3.2.6","0.29.1"), "Unexpected kitchen package versions"'
if [[ ${1:-} == --plan ]]; then exec "$SIM" protocol.py plan; fi
[[ ( ${MLP_WORKER_NUM:-1} == 8 || ${MLP_WORKER_NUM:-1} == 1 ) && ${MLP_ROLE_INDEX:-0} == 0 ]] || { echo 'Require rank 0 of the 8-node job'; exit 2; }
[[ -f experiment.json ]]; "$SIM" protocol.py plan
echo "RC50 run: $RC_RUN"
RC_CHECKPOINT_SHA256=$(sha256sum < "$KAIROS_CHECKPOINT" | cut -d' ' -f1); export RC_CHECKPOINT_SHA256
[[ $RC_CHECKPOINT_SHA256 =~ ^[0-9a-f]{64}$ ]]
GRAPHICS_ENV=$("$BENCH/env/runtimes/python310/bin/python3" -m evaluation.graphics_bootstrap "$RC_LOCAL_ROOT/graphics-cache"); eval "$GRAPHICS_ENV"
"$SIM" -c 'import importlib.metadata as m, robosuite, mujoco, gymnasium, bridge;from robosuite.models.objects import MujocoXMLObject; assert callable(MujocoXMLObject._get_geoms); assert (m.version("robosuite"),mujoco.__version__,gymnasium.__version__)==("1.5.1","3.2.6","0.29.1");import kitchen_protocol.repair;print("RLDX simulation import OK")'
export PATH="$BENCH/env/tools/bin:$PATH"
command -v ffmpeg >/dev/null
export PYTHONPYCACHEPREFIX="$RC_LOCAL_ROOT/pycache" HF_HUB_OFFLINE=1
exec 9>"${KAIROS_LOCAL_TMP_BASE:-/dev/shm}/kairos-rc50-$(id -u).lock"; flock -n 9 || { echo 'Evaluation already owns this directory'; exit 2; }
server_pids=(); shard_pids=()
stop_owned(){ for pid in ${shard_pids[@]+"${shard_pids[@]}"} ${server_pids[@]+"${server_pids[@]}"}; do kill "$pid" 2>/dev/null || :; done; }; trap stop_owned EXIT
devices=(0 1 2 3 4 5 6 7)
if [[ -n ${RC50_SINGLE_GPU:-} ]]; then [[ $RC50_SINGLE_GPU =~ ^[0-9]+$ ]]; devices=("$RC50_SINGLE_GPU"); fi
for gpu in "${devices[@]}"; do
    CUDA_VISIBLE_DEVICES=$gpu KAIROS_SERVER_PORT=$((28240+gpu)) bash "$RC_EXP/serve_local.sh" >"$RC_LOGS/server-$gpu.log" 2>&1 & server_pids+=("$!")
done
"$KP" - <<'PY'
import time,os,json,urllib.request,urllib.error
from evaluation.g32_runtime import assert_health_contract
until=time.monotonic()+1600; waiting={int(os.environ['RC50_SINGLE_GPU'])} if os.environ.get('RC50_SINGLE_GPU') else set(range(8))
while waiting:
 for i in sorted(waiting):
  try:
   with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:%d/health'%(28240+i),timeout=2) as f: data=json.load(f)
  except (TimeoutError,urllib.error.URLError,ConnectionError): continue
  assert_health_contract(data,os.environ['KAIROS_CHECKPOINT'])
  if data.get('active_normalization_sha256',{}).get('robocasa50')!=json.load(open('perturbation.json'))['variant_sha256']: raise ValueError('RC50 service did not load jitter stats')
  waiting.remove(i);print('verified Generalist GPU server',i,flush=True)
 if waiting and time.monotonic()>until: raise TimeoutError(str(waiting))
 if waiting: time.sleep(4)
PY
# ROBOSUITE / MuJoCo use global physical EGL device indices, independent of CUDA visibility.
export RC_PASS=pass0
run_shards(){
   local mode=$1; shift; local gpu status=0; shard_pids=()
   for gpu in "$@"; do
       local physical=${RC50_SINGLE_GPU:-$gpu}
       CUDA_VISIBLE_DEVICES=$physical MUJOCO_EGL_DEVICE_ID=$physical EGL_DEVICE_ID=$physical "$SIM" -u "$RC_EXP/driver.py" "$gpu" "$mode" >"$RC_LOGS/$RC_PASS-gpu$gpu.log" 2>&1 & shard_pids+=("$!")
       if [[ -n ${RC50_SINGLE_GPU:-} ]]; then wait "${shard_pids[0]}" || return 1; shard_pids=(); fi
   done
   [[ -z ${RC50_SINGLE_GPU:-} ]] || return 0
   for pid in "${shard_pids[@]}"; do wait "$pid" || status=1; done
   shard_pids=();return "$status"
}
if [[ ${RC50_REFERENCE_CASE:-} == 1 ]]; then run_shards primary 0; cat "$RC_RUN/reference-case.json"; exit 0; fi
run_shards primary 0 1 2 3 4 5 6 7 || { tail -n 12 "$RC_LOGS"/pass0-gpu*.log >&2; exit 1; }
for gen in 0 1 2 3; do
    "$SIM" -m kitchen_protocol.repair scan "$RC_RESULTS" --n-gpus 8
    q=0; "$SIM" protocol.py quality "$gen" || q=$?
    if [[ $q == 0 ]]; then "$SIM" -m kitchen_protocol.repair report "$RC_RESULTS" --n-gpus 8; mv "$RC_RUN/final.pending" "$RC_RUN/final.json"; cat "$RC_RUN/final.json"; exit 0; fi
    [[ $q == 10 && $gen != 3 ]] || { echo 'Not a validated full score'; exit 1; }
    export RC_PASS="pass$((gen+1))"
    export SUBMIT_CMD='bash "$RC_EXP/repair_lanes.sh" {array}'
    "$SIM" -m kitchen_protocol.repair apply "$RC_RESULTS" --n-gpus 8 --submit
    # Upstream apply logs rather than raises on a non-zero callback. Require its explicit receipt.
    [[ -f "$RC_AUDIT/$RC_PASS.ok" ]] || { echo 'Repair failed'; exit 1; }
done
