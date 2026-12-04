#!/usr/bin/env bash
# Install dependencies, evaluate, and report only this invocation's receipts.
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
benchmark=$1; shift; args=("$@"); quick=0; plan=0
while (($#)); do
  case "$1" in
    --plan) plan=1; shift ;;
    --quick|--workers-per-gpu|--gpus)
      [[ $# -ge 2 ]] || die "missing value for $1"; if [[ $1 == --quick ]]; then quick=$2; fi; shift 2 ;;
    *) die "unknown option: $1" ;;
  esac
done
if [[ $benchmark == robocasa50 && $quick -le 1 ]]; then : "${RLDX_ROOT:?set RLDX_ROOT to the pinned kitchen checkout}"; fi
# RoboTwin outcomes depend on FLA's timing-based Triton selection (docs/EVALUATION.md,
# "Fixed numerical configuration"): without the pinned profile the reference episode
# (seed 100026) can fail on A800. Pin it on the GPU class it was recorded on unless the
# caller set the variable; an empty value keeps timing-based selection.
if [[ $benchmark == robotwin && -z ${KAIROS_EVAL_KERNEL_PROFILE+x} ]]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 || true)
  if [[ $cap == 8.0 ]]; then
    export KAIROS_EVAL_KERNEL_PROFILE="$REPO/assets/evaluation/a800-kernel-profile.json"
    log "RoboTwin: pinned kernel profile $KAIROS_EVAL_KERNEL_PROFILE"
  else
    log "RoboTwin: no kernel profile for compute capability '${cap:-unknown}'; outcomes may differ from the reference"
  fi
fi
if [[ -n ${KAIROS_EVAL_RUNTIME:-} ]]; then
  : "${KAIROS_CHECKPOINT:?set the completed native or prepared portable Generalist checkpoint}"
  : "${KAIROS_TEXT_ENCODER:?set the Qwen3.5-9B directory}" "${KAIROS_VAE:?set the Wan2.2 VAE file}"
  [[ -s $KAIROS_TEXT_ENCODER/config.json && -s $KAIROS_VAE ]] || die 'Missing text encoder config or VAE'
else
  bash "$REPO/scripts/setup_env.sh"
  if [[ $benchmark != robocasa50 || $quick -gt 1 ]]; then bash "$REPO/scripts/setup_assets.sh" "$benchmark"; fi
  bash "$REPO/scripts/get_models.sh"
  export KAIROS_CHECKPOINT="$CKPT"
fi
export KAIROS_RUN_TAG=${KAIROS_RUN_TAG:-$(python3 -c 'import uuid;print(uuid.uuid4().hex[:12])')}
[[ $KAIROS_RUN_TAG =~ ^[A-Za-z0-9_-]{1,32}$ ]] || die "invalid KAIROS_RUN_TAG"
results=$ENV/results/auto
if [[ $benchmark == robocasa50 && $quick -le 1 ]]; then
  export RC50_RESULTS_ROOT=${RC50_RESULTS_ROOT:-$ENV/results/rc50}/$KAIROS_RUN_TAG; results=$RC50_RESULTS_ROOT
fi
bash "$REPO/scripts/run_benchmark.sh" "$benchmark" "${args[@]}"
if ((plan)); then exit 0; fi
python3 "$REPO/scripts/report.py" --results "$results" --benchmark "$benchmark" --run-tag "$KAIROS_RUN_TAG" --quick "$quick" --output "$REPO/examples/$benchmark/output/result.json"
