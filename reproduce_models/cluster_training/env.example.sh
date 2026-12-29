#!/usr/bin/env bash

# Set these paths for your own computing environment.
export AMH_ENV="${AMH_ENV:?Set Python environment directory}"
export AMH_DATA="${AMH_DATA:?Set prepared WAXAL directory}"
export W2V_WORK="${W2V_WORK:?Set experiment output directory}"

export GPU_PARTITION="${GPU_PARTITION:-}" # required only for training
export UNIFIED_CPU_PARTITION="${UNIFIED_CPU_PARTITION:-ou_cheme}"
export GPU_TYPE="${GPU_TYPE:-h200}"

export PYTHONNOUSERSITE=1

export UNIFIED_MODEL="${UNIFIED_MODEL:-$W2V_WORK/runs/prune50/dense}"
export UNIFIED_ROOT="${UNIFIED_ROOT:-$W2V_WORK/unified_stream_v1}"
