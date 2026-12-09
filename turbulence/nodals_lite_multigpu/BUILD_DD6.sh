#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
bash BUILD_DD4.sh "${1:-gpu}"
python -m py_compile DD6.py dd6_workers.py dd6_momentum.py dd6_rows.py dd6_potential.py dd6_coupled.py dd6_block_momentum.py DD4.py
python tests/test_dd6_rows.py "${1:-gpu}"
