#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/env/activate.sh"
cd "$ROOT"
exec "$ROOT/env/prefixes/robocasa50/bin/python" -m evaluation.egl_devices evaluation.run_robocasa50_aligned "$@"
