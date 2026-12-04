#!/usr/bin/env bash
# Install the pinned Apex CUDA extensions and the explicitly versioned Torch 2.6 Python patch.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
PY=${1:-python}
SOURCE=${KAIROS_APEX_SOURCE:-git+https://github.com/NVIDIA/apex.git@4db540366dd9e3c1545825550685f630e3efbe01}
"$PY" -m pip install -v --no-build-isolation --config-settings "--build-option=--cpp_ext" \
  --config-settings "--build-option=--cuda_ext" "$SOURCE"
"$PY" "$REPO/scripts/patch_apex.py"
"$PY" -c 'import apex; from apex.normalization import FusedRMSNorm; print("Apex import passed")'
