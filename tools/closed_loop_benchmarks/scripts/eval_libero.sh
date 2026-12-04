#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/env/activate.sh"
export LIBERO_CONFIG_PATH="$ROOT/env/config/libero"
cd "$ROOT"
exec "$ROOT/env/prefixes/libero/bin/python" -m evaluation.egl_devices evaluation.run_libero "$@"
