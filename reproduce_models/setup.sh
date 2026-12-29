#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  mac) req=requirements-mac-lock.txt ;;
  cluster) req=cluster_training/requirements-cluster-lock.txt ;;
  *) echo 'Usage: bash setup.sh mac|cluster [--install]'; exit 2 ;;
esac
# Snapshot is informative; resolve platform/CUDA-specific packages before installing.
if [[ "${2:-}" != --install ]]; then
  echo "Dependency snapshot: $req"
  echo 'Review versions and CUDA/MLX compatibility. Run with --install to create an environment and install the snapshot; no jobs are submitted.'
  exit 0
fi
PYTHON=${PYTHON:-python3.11}
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install -r "$req"
.venv/bin/python -m pip check
