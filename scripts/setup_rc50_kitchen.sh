#!/usr/bin/env bash
# Build the pinned kitchen runtime outside the checkout, in a new directory only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
[[ $# == 1 ]] || { echo "Usage: $0 NEW_RLDX_DIRECTORY" >&2; exit 2; }
command -v uv >/dev/null || { echo 'Install uv before running kitchen setup' >&2; exit 1; }
# Retry network steps: GitHub and package downloads drop connections on some clusters.
retry() { local i; for i in 1 2 3; do "$@" && return 0; echo "attempt $i failed: $*" >&2; sleep 20; done; return 1; }
# uv ignores pip.conf; reuse the configured pip index (e.g. a cluster mirror) unless uv has its own.
if [[ -z ${UV_DEFAULT_INDEX:-}${UV_INDEX_URL:-} ]]; then
  index=$(python3 -m pip config get global.index-url 2>/dev/null || true)
  if [[ -n $index ]]; then export UV_DEFAULT_INDEX=$index; echo "Using pip index $index"; fi
fi
# The kitchen venv only runs the MuJoCo client; upstream disables flash-attn in it after
# installing, so skip the source build (tens of minutes) unless explicitly requested.
export INSTALL_FLASH_ATTN=${INSTALL_FLASH_ATTN:-0}
# The upstream sanity check builds a kitchen env and renders through EGL. Containers that
# expose only the NVIDIA vendor library need the evaluator's GLVND dispatch setup, as the
# RC50 launcher does; fall back to the system EGL when the evaluator runtime is absent.
bench=$root/tools/closed_loop_benchmarks; rt=$bench/env/runtimes/python310/bin/python3
if [[ -x $rt ]]; then
  graphics=$(cd "$bench" && "$rt" -m evaluation.graphics_bootstrap "$bench/env/cache/rc50-setup-graphics"); eval "$graphics"
else
  echo "Evaluator runtime not installed; using system EGL for the kitchen sanity check" >&2
fi
mkdir -- "$1"  # upstream setup resets its submodule and venv; never run it on an existing tree
cd -- "$1"; git init -q; git remote add origin https://github.com/RLWRLD/RLDX-1.git
retry git fetch --depth=1 origin 021f77618318b96eab3a7de2665a2e7813a1dfca
git checkout --detach FETCH_HEAD
kit=run_scripts/eval/robocasa_kitchen
# Keep the upstream contact-physics and asset checks, and constrain MuJoCo during installation.
export UV_CONSTRAINT="$root/scripts/rc50-kitchen-constraints.txt"
# The upstream installer is idempotent (forced submodule checkout, fresh venv, skips present assets).
retry bash "$kit/setup_robocasa.sh"
git apply "$root/scripts/rc50-rollout.patch"
py="$PWD/$kit/robocasa_uv/.venv/bin/python"
retry uv pip install --python "$py" 'mujoco==3.2.6' scipy
python3 "$root/scripts/check_rc50_sources.py" "$PWD" --assets
printf 'export RLDX_ROOT=%q\nexport RLDX_SIM_PYTHON=%q\n' "$PWD" "$py"
