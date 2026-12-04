#!/usr/bin/env bash
# One-click RoboCasa50: environment -> assets -> weights -> closed-loop evaluation -> success rate.
#   bash examples/robocasa50/run.sh              full protocol (1200 jobs)
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec bash scripts/run_example_eval.sh robocasa50 "$@"
