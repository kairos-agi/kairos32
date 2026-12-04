#!/usr/bin/env bash
# One-click LIBERO: environment -> assets -> weights -> closed-loop evaluation -> success rate.
#   bash examples/libero/run.sh              full protocol (2000 jobs)
#   bash examples/libero/run.sh --quick 8    smoke test: the first 8 jobs (input/protocol.json)
# Extra options (--gpus, --workers-per-gpu) are passed to scripts/run_benchmark.sh.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec bash scripts/run_example_eval.sh libero "$@"
