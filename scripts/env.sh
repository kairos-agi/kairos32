# Shared paths of the kairos-model scripts (sourced, not executed).
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BENCH=$REPO/tools/closed_loop_benchmarks          # pinned evaluator (do not edit: checksummed)
ENV=$BENCH/env                                      # simulators, model environment, caches and results
CKPT_DIR=${KAIROS_EVAL_WEIGHTS_DIR:-$BENCH/checkpoints/Generalist}                    # where the evaluator expects the generalist checkpoint
CKPT=$CKPT_DIR/model.safetensors
MODELS=${KAIROS_MODELS_DIR:-$REPO/checkpoints}      # downloaded weights
CACHE=${KAIROS_DOWNLOAD_CACHE:-$ENV/cache/downloads}
BENCHMARKS=(libero libero_plus robotwin robocasa50)
log() { echo "[kairos $(date +%H:%M:%S)] $*"; }
die() { echo "[kairos] ERROR: $*" >&2; exit 1; }
hf_get() {  # hf_get REPO FILE_OR_EMPTY DEST_DIR [--repo-type dataset]
  local repo=$1 file=$2 dest=$3; shift 3
  local python=$ENV/prefixes/kairos/bin/python
  # setup_env.sh runs in a child shell: do not depend on its bin/ being on PATH.
  if [[ -x $python ]]; then
    "$python" "$REPO/scripts/download_hf.py" "$repo" "$file" "$dest" "$@"
  elif command -v hf >/dev/null 2>&1; then
    hf download "$repo" ${file:+"$file"} --local-dir "$dest" "$@"
  else
    die "Hugging Face downloader unavailable; run scripts/setup_env.sh or install huggingface_hub"
  fi
}
