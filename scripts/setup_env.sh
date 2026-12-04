#!/usr/bin/env bash
# One-time environment for the simulation benchmarks (Linux x86_64, NVIDIA GPU with EGL, CUDA 12.6 toolkit):
#   1. Python 3.10.19 runtime (python-build-standalone) under tools/closed_loop_benchmarks/env/runtimes/python310
#   2. CUDA toolkit link env/tools/cuda_126 (from $CUDA_HOME), needed to build cuRobo for RoboTwin
#   3. model environment env/prefixes/kairos (PyTorch 2.6 + requirements.txt + NVIDIA apex)
#   4. simulator sources (pinned archives, SHA-256 checked, local patches) and the four simulator venvs
# Every step is skipped when already done; re-running only verifies. Options (environment variables):
#   KAIROS_MODEL_PYTHON=/path/to/python   reuse an existing model environment instead of step 3
#   KAIROS_DOWNLOAD_CACHE=/dir            pre-downloaded archives / wheels (checked against the lock file)
#   PIP_INDEX_URL, KAIROS_TORCH_INDEX     package indexes; KAIROS_APEX_SOURCE: apex source (git URL or path)
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "Linux x86_64 is required"
mkdir -p "$ENV"/{cache,results,runtimes,prefixes,tools} "$CACHE"

# 1. Python runtime ------------------------------------------------------------------------------------------
PY310=$ENV/runtimes/python310/bin/python3.10
PBS_URL=${KAIROS_PYTHON_URL:-https://github.com/astral-sh/python-build-standalone/releases/download/20251014/cpython-3.10.19%2B20251014-x86_64-unknown-linux-gnu-install_only.tar.gz}
if [[ ! -x $PY310 ]]; then
  ARCHIVE=$CACHE/cpython-3.10.19-x86_64-linux.tar.gz
  [[ -s $ARCHIVE ]] || { log "downloading Python 3.10.19"; curl -fL --retry 3 -o "$ARCHIVE.part" "$PBS_URL" && mv "$ARCHIVE.part" "$ARCHIVE"; }
  [[ -n ${KAIROS_PYTHON_URL:-} ]] || echo "85c96114de83d783db18137f3858bcd3b5a9c4cbe9053f0072d7b5f52154a8c9  $ARCHIVE" | sha256sum -c --quiet || die "Python archive checksum mismatch"
  TMP=$(mktemp -d "$ENV/runtimes/.python310.XXXXXX")
  tar -xzf "$ARCHIVE" --strip-components=1 -C "$TMP" && mv "$TMP" "$ENV/runtimes/python310"
fi
"$PY310" -c 'import platform, ssl, sqlite3, venv; assert platform.python_version() == "3.10.19", platform.python_version()'
log "Python runtime $("$PY310" --version)"

# python-build-standalone records clang as its compiler; build C++ / CUDA extensions (flash-attn, causal-conv1d,
# apex, cuRobo) with the system GCC unless a compiler is given explicitly.
export CC=${CC:-gcc} CXX=${CXX:-g++}
export LDSHARED=${LDSHARED:-"$CC -pthread -shared"} LDCXXSHARED=${LDCXXSHARED:-"$CXX -pthread -shared"}
command -v "$CXX" >/dev/null || die "a C++ compiler is required ($CXX not found; install build-essential)"

# 2. CUDA toolkit -------------------------------------------------------------------------------------------
if [[ ! -e $ENV/tools/cuda_126 ]]; then
  CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  [[ -x $CUDA_HOME/bin/nvcc ]] || die "set CUDA_HOME to a CUDA 12.6 toolkit (nvcc not found in $CUDA_HOME)"
  ln -s "$CUDA_HOME" "$ENV/tools/cuda_126"
fi
"$ENV/tools/cuda_126/bin/nvcc" --version | grep -q "release 12.6" || die "env/tools/cuda_126 is not CUDA 12.6"
log "CUDA toolkit $(readlink -f "$ENV/tools/cuda_126")"

# 2b. EGL dispatch libraries (GLVND) for headless rendering, unless the system provides them (libegl1).
# The NVIDIA vendor library (libEGL_nvidia.so) always comes from the host driver.
if ! /sbin/ldconfig -p 2>/dev/null | grep -q "libEGL.so.1 "; then
  G=$ENV/tools/glvnd
  if [[ ! -f $G/usr/lib/x86_64-linux-gnu/libEGL.so.1 ]]; then
    mkdir -p "$G"
    for spec in "libglvnd0 df7ebdaef90e7e912147f5dd2f6568759b9111890b61936443a8b1fde1982655" \
                "libegl1 061b7144f4a538ba45a4e0500ca153acc308a52e478435dc35d8216d2cf0a133" \
                "libgles2 5f31f8ac35717ca83b7a1034118c34ac6764b108f62dd2107de842f4dae71f02"; do
      set -- $spec; DEB=$CACHE/${1}_1.3.2-1~ubuntu0.20.04.2_amd64.deb
      [[ -s $DEB ]] || { curl -fL --retry 3 -o "$DEB.part" \
        "http://archive.ubuntu.com/ubuntu/pool/main/libg/libglvnd/$(basename "$DEB")" && mv "$DEB.part" "$DEB"; }
      echo "$2  $DEB" | sha256sum -c --quiet || die "checksum mismatch: $DEB"
      dpkg-deb -x "$DEB" "$G"
    done
  fi
  log "EGL dispatch libraries: $G (system libEGL not found)"
fi

# 3. Model environment --------------------------------------------------------------------------------------
KP=$ENV/prefixes/kairos/bin/python
READY=$ENV/prefixes/kairos/.kairos-ready
[[ -e $ENV/prefixes/kairos && ! -e $READY ]] && die "incomplete model environment: remove $ENV/prefixes/kairos and re-run"
if [[ ! -e $READY ]]; then
  if [[ -n ${KAIROS_MODEL_PYTHON:-} ]]; then
    "$PY310" "$REPO/scripts/reuse_model_python.py" "$KAIROS_MODEL_PYTHON" "$KP"
  else
    log "creating the model environment (PyTorch 2.6, flash-attn, causal-conv1d and apex build from source)"
    "$PY310" -m venv "$ENV/prefixes/kairos"
    "$KP" -m pip install -U pip setuptools wheel ninja packaging
    "$KP" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "${KAIROS_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
    CUDA_HOME=$ENV/tools/cuda_126 PATH=$ENV/tools/cuda_126/bin:$PATH MAX_JOBS=${MAX_JOBS:-32} \
      "$KP" -m pip install --no-build-isolation -r "$REPO/requirements.txt"
    CUDA_HOME=$ENV/tools/cuda_126 PATH=$ENV/tools/cuda_126/bin:$PATH \
      bash "$REPO/scripts/install_apex.sh" "$KP"
  fi
  PYTHONPATH=$REPO "$KP" -c 'import torch, flash_attn, apex, causal_conv1d, kairos.inference.policy' && touch "$READY"
fi
PYTHONPATH=$REPO "$KP" -c 'import torch, flash_attn, apex, causal_conv1d, kairos.inference.policy; print("model environment: torch", torch.__version__)'

# 4. Simulators ---------------------------------------------------------------------------------------------
simulators=(libero robocasa50 robotwin)
missing=(); for n in "${simulators[@]}"; do [[ -x $ENV/prefixes/$n/bin/python ]] || missing+=("$n"); done
SETUP=("$PY310" "$BENCH/simulators/setup.py" --env-root "$ENV" --cache "$CACHE" --python "$PY310")
if (( ${#missing[@]} == ${#simulators[@]} )); then
  log "installing the simulator sources and venvs (LIBERO / LIBERO-Plus, RoboCasa50, RoboTwin)"
  CUDA_HOME=$ENV/tools/cuda_126 PATH=$ENV/tools/cuda_126/bin:$PATH "${SETUP[@]}" --install
elif (( ${#missing[@]} == 0 )); then
  "${SETUP[@]}" --verify-packages
else
  die "partial simulator install (missing: ${missing[*]}); remove env/prefixes/{libero,robocasa50,robotwin} and re-run"
fi
log "environment ready: $ENV"
