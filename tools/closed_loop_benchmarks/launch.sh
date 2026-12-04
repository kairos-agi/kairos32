#!/usr/bin/env bash
set -eu
exec bash "$(dirname -- "$0")/generalist/launch-8n.sh" "$@"
