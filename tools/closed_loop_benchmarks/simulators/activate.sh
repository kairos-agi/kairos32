#!/usr/bin/env bash
# Source from the local checkout or its shared-disk Linux copy.
export KAIROS_BENCHMARK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export KAIROS_BENCHMARK_ENV_ROOT="$KAIROS_BENCHMARK_ROOT/env"
export CONDA_PKGS_DIRS="$KAIROS_BENCHMARK_ENV_ROOT/cache/conda"
export MAMBA_ROOT_PREFIX="$KAIROS_BENCHMARK_ENV_ROOT/mamba"
export PIP_CACHE_DIR="$KAIROS_BENCHMARK_ENV_ROOT/cache/pip"
export UV_CACHE_DIR="$KAIROS_BENCHMARK_ENV_ROOT/cache/uv"
export HF_HOME="$KAIROS_BENCHMARK_ENV_ROOT/cache/huggingface"
export TORCH_HOME="$KAIROS_BENCHMARK_ENV_ROOT/cache/torch"
export XDG_CACHE_HOME="$KAIROS_BENCHMARK_ENV_ROOT/cache/xdg"
export TMPDIR="$KAIROS_BENCHMARK_ENV_ROOT/cache/tmp"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="$KAIROS_BENCHMARK_ENV_ROOT/cache/pycache"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
# EGL ordinals are resolved by each simulator environment, independently of CUDA.
mkdir -p "$KAIROS_BENCHMARK_ENV_ROOT/cache" "$KAIROS_BENCHMARK_ENV_ROOT/prefixes" "$KAIROS_BENCHMARK_ENV_ROOT/sources" "$TMPDIR"

export PATH="$KAIROS_BENCHMARK_ENV_ROOT/tools/bin:$PATH"
