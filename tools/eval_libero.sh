#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Closed-loop LIBERO evaluation of one checkpoint on one node (docs/EXAMPLES.md, "LIBERO"):
#
#   LIBERO_PYTHON=/path/to/libero-env/bin/python \
#     bash tools/eval_libero.sh work/libero/step-15000.safetensors eval/step-15000 [suites]
#
# One model server per GPU (this repository's environment) and CLIENTS_PER_GPU LIBERO clients per GPU (the LIBERO
# simulator environment, EGL rendering on the same GPU). All jobs of the requested suites (default: the four suites,
# 10 tasks x 50 episodes each) are spread over the clients; at the end the success rates are printed and written to
# OUT_DIR/summary.json. Re-running the same command skips finished episodes and retries the ones that errored.
#
# Environment, as for training (the server reads the training config):
#   KAIROS_DATA            the four converted roots, comma separated (the action clock is read from them)
#   KAIROS_STATS, KAIROS_LATENT_STATS, KAIROS_PRETRAINED, KAIROS_TEXT_ENCODER, KAIROS_VAE
#   LIBERO_PYTHON          python of an environment with LIBERO, robosuite and MuJoCo (required)
# Optional: CONFIG (configs/posttrain/examples/libero.py), PYTHON (python), GPUS ("0 1 2 3 4 5 6 7"),
#   CLIENTS_PER_GPU (2), EPISODES_PER_TASK (50), EXECUTE_STEPS (16), PORT_BASE (18000)
# Eight 80 GB GPUs take about 25-30 minutes per suite (500 episodes).
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT=${1:?usage: tools/eval_libero.sh CHECKPOINT OUT_DIR [suites]}; OUT=${2:?OUT_DIR}
SUITES=${3:-libero_spatial,libero_object,libero_goal,libero_10}
CONFIG=${CONFIG:-configs/posttrain/examples/libero.py}; PYTHON=${PYTHON:-python}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7}); CPG=${CLIENTS_PER_GPU:-2}; EPS=${EPISODES_PER_TASK:-50}
EXEC=${EXECUTE_STEPS:-16}; PORT_BASE=${PORT_BASE:-18000}
: "${LIBERO_PYTHON:?set LIBERO_PYTHON to the python of the LIBERO environment}"
: "${KAIROS_DATA:?set KAIROS_DATA to the converted LIBERO roots (comma separated), as for training}"
[[ -f $CKPT ]] || { echo "no checkpoint $CKPT" >&2; exit 1; }
IFS=, read -ra ROOTS <<< "$KAIROS_DATA"
for r in "${ROOTS[@]}"; do [[ -f $r/meta/info.json ]] || { echo "KAIROS_DATA root $r has no meta/info.json" >&2; exit 1; }; done
mkdir -p "$OUT/logs"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/logs/eval.log"; }
"$LIBERO_PYTHON" -c 'from libero.libero import get_libero_path; get_libero_path("bddl_files")' < /dev/null > /dev/null 2>&1 || {
  echo "cannot import LIBERO with $LIBERO_PYTHON (on first use LIBERO asks for its config: run" >&2
  echo "  $LIBERO_PYTHON -c 'import libero.libero'  once interactively, or set LIBERO_CONFIG_PATH)" >&2; exit 1; }

start_server() {   # start_server GPU: (re)start the model server of one GPU in the background
  CUDA_VISIBLE_DEVICES=$1 setsid bash -c 'echo $$ > "$0"; exec "$@"' "$OUT/logs/server_$1.pid" \
    "$PYTHON" -m kairos.agent.server --config "$CONFIG" --checkpoint "$CKPT" --host 127.0.0.1 \
    --port $((PORT_BASE + $1)) >> "$OUT/logs/server_$1.log" 2>&1 < /dev/null &
}
healthy() { "$PYTHON" -c "import sys,urllib.request;urllib.request.urlopen(sys.argv[1],timeout=20)" \
              "http://127.0.0.1:$((PORT_BASE + $1))/health" > /dev/null 2>&1; }
stop_servers() { for g in "${GPUS[@]}"; do kill "$(cat "$OUT/logs/server_$g.pid" 2>/dev/null)" 2>/dev/null; done; }
trap 'stop_servers; kill ${WATCH:-} 2>/dev/null' EXIT

log "checkpoint $CKPT suites $SUITES GPUs ${GPUS[*]} clients/GPU $CPG episodes/task $EPS execute $EXEC"
for g in "${GPUS[@]}"; do start_server "$g"; done
for g in "${GPUS[@]}"; do
  for _ in $(seq 1 180); do healthy "$g" && break; sleep 10; done
  healthy "$g" || { log "server on GPU $g did not come up, see $OUT/logs/server_$g.log"; exit 1; }
done
log "servers up"

N=$(( ${#GPUS[@]} * CPG )); PIDS=()
for w in $(seq 0 $((N - 1))); do
  g=${GPUS[$((w % ${#GPUS[@]}))]}
  jobs=$("$PYTHON" -c "
import sys
suites, eps, n, w = sys.argv[1].split(','), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
allj = [f'{s}:{t}:{e}' for s in suites for e in range(eps) for t in range(10)]
print(','.join(allj[w::n]))" "$SUITES" "$EPS" "$N" "$w")
  CUDA_VISIBLE_DEVICES=$g "$LIBERO_PYTHON" tools/eval_libero.py run --url "http://127.0.0.1:$((PORT_BASE + g))" \
    --jobs "$jobs" --execute-steps "$EXEC" --output "$OUT/worker_$w.jsonl" > "$OUT/logs/client_$w.log" 2>&1 &
  PIDS+=($!)
done
( while sleep 30; do   # restart a server whose process is gone and whose port does not answer
    for g in "${GPUS[@]}"; do
      if ! kill -0 "$(cat "$OUT/logs/server_$g.pid" 2>/dev/null || echo 0)" 2>/dev/null && ! healthy "$g"; then
        log "server on GPU $g died; restarting"; start_server "$g"
      fi
    done
  done ) &
WATCH=$!
for p in "${PIDS[@]}"; do wait "$p"; done
kill $WATCH 2>/dev/null
"$PYTHON" tools/eval_libero.py summarize "$OUT" | tee -a "$OUT/logs/eval.log"
