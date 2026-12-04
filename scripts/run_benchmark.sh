#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
case "${1:-final}" in
  final) if (( $# )); then shift; fi ;;
  --plan) ;;
  libero|libero_plus|robotwin|robocasa50) export KAIROS_FINAL_ONLY="$1"; shift ;;
  *) echo 'Usage: run_benchmark.sh [final|libero|libero_plus|robotwin|robocasa50] [--plan] [--quick N --gpus IDS --workers-per-gpu N]' >&2; exit 2 ;;
esac
exec bash "$root/tools/closed_loop_benchmarks/launch.sh" "$@"
