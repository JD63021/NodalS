#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec python nodals_live_monitor.py --case cases/sudo90_s3_full.case "$@"
