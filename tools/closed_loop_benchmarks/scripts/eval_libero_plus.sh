#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/env/activate.sh"
export LIBERO_CONFIG_PATH="$ROOT/env/config/libero_plus"
export PYTHONPATH="$ROOT/env/sources/LIBERO-plus${PYTHONPATH:+:$PYTHONPATH}"
[[ -f "$LIBERO_CONFIG_PATH/config.yaml" ]] || { echo 'LIBERO Plus environment not configured'; exit 2; }
cd "$ROOT"
exec "$ROOT/env/prefixes/libero/bin/python" -m evaluation.egl_devices evaluation.run_libero --benchmark libero_plus "$@"
