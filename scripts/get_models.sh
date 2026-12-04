#!/usr/bin/env bash
# Compatibility entry for existing simulation examples; the implementation is download_models.py.
# No arguments retains the historical Generalist intent. New calls should select base/generalist explicitly.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
PROFILE=generalist
if [[ ${1:-} == base || ${1:-} == generalist || ${1:-} == auxiliary ]]; then
  PROFILE=$1; shift
fi
if [[ -n ${KAIROS_DOWNLOAD_PYTHON:-} ]]; then
  PY=$(command -v -- "$KAIROS_DOWNLOAD_PYTHON") || { echo "Python interpreter not found: $KAIROS_DOWNLOAD_PYTHON" >&2; exit 1; }
else
  PY=$ENV/prefixes/kairos/bin/python
  [[ -x $PY ]] || PY=$(command -v python3)
fi
exec "$PY" "$REPO/scripts/download_models.py" --model "$PROFILE" "$@"
