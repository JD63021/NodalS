#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
rev=4a91d8dde75264546b8595ad3b3ab981e87779f1
mkdir -p vendor
if [[ -f vendor/PINNED_SHA256SUMS ]]; then
  sha256sum -c vendor/PINNED_SHA256SUMS
  python tools/import_amg.py
  exit 0
fi
if [[ -n ${NODALS_REPO:-} ]]; then repo=$NODALS_REPO; else
 repo=$PWD/vendor/NodalS
 if [[ ! -d $repo/.git ]]; then git init -q "$repo"; git -C "$repo" remote add origin https://github.com/JD63021/NodalS.git; fi
fi
if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then git -C "$repo" fetch --depth=1 origin "$rev"; fi
# Export only the inspected source tree, without modifying the user's checkout.
mkdir -p vendor/upstream
git -C "$repo" archive "$rev" gpu/serial_cuda | tar -xf - -C vendor/upstream
python tools/import_amg.py
