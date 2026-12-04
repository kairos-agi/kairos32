#!/usr/bin/env bash
# One-click LIBERO-Plus: environment -> assets -> weights -> closed-loop evaluation -> success rate.
#   bash examples/libero_plus/run.sh              full protocol (10030 jobs)
#   bash examples/libero_plus/run.sh --quick 8    smoke test: the first 8 jobs (input/protocol.json)
# Extra options (--gpus, --workers-per-gpu) are passed to scripts/run_benchmark.sh.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec bash scripts/run_example_eval.sh libero_plus "$@"
