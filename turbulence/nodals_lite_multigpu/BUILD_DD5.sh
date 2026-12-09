#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
bash BUILD_DD4.sh "${1:-gpu}"
python -m py_compile DD5.py dd5_workers.py dd3_momentum.py DD4.py
