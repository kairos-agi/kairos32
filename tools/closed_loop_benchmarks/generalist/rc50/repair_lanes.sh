#!/usr/bin/env bash
set -Eeuo pipefail
IFS=, read -ra shards <<< "$1"; pids=()
for gpu in "${shards[@]}"; do
    [[ $gpu =~ ^[0-7]$ ]]
    physical=${RC50_SINGLE_GPU:-$gpu}
    CUDA_VISIBLE_DEVICES=$physical MUJOCO_EGL_DEVICE_ID=$physical EGL_DEVICE_ID=$physical "$SIM" -u "$RC_EXP/driver.py" "$gpu" single >"$RC_LOGS/$RC_PASS-gpu$gpu.log" 2>&1 & pids+=("$!")
    if [[ -n ${RC50_SINGLE_GPU:-} ]]; then wait "${pids[0]}"; pids=(); fi
done
rc=0;for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
[[ $rc == 0 ]]; touch "$RC_AUDIT/$RC_PASS.ok"
