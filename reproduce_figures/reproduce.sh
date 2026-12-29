#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv-plot/bin/python}"
export MPLBACKEND=Agg
"$PY" scripts/make_figures.py
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$PY" scripts/plot_ttft_matched.py --cpu data/ttft_cpu.csv --mlx data/ttft_mlx.csv --out "$tmp/ttft"
cp "$tmp/ttft/"* figures/
"$PY" scripts/reproduce_tables.py
