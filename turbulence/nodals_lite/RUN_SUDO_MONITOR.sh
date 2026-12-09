#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec python nodals_live_monitor.py --case cases/sudo90_amg10.case "$@"
