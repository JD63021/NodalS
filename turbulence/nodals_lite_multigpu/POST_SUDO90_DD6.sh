#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
PYTHON=python
if ! "$PYTHON" -c 'import vtk, numpy, matplotlib' 2>/dev/null; then
  PYTHON="$HOME/venvs/foam-post/bin/python"
fi
"$PYTHON" -c 'import vtk, numpy, matplotlib' || { echo 'Install vtk numpy matplotlib in a postprocessing Python environment.' >&2; exit 1; }
exec "$PYTHON" POST_SUDO90_DD6.py "$@"
