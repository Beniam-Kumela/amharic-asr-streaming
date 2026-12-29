# Local settings. Copy to config.local.sh; never commit private paths.
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AMH_ENV="${AMH_ENV:-$ROOT/.venv}"
export AMH_DATA="${AMH_DATA:-$ROOT/data/waxal}"
export W2V_WORK="${W2V_WORK:-$ROOT/runs}"
export UNIFIED_MODEL="${UNIFIED_MODEL:-$ROOT/models/pruned303m}"
export UNIFIED_ROOT="${UNIFIED_ROOT:-$W2V_WORK/unified_stream_v1}"
# Set GPU_PARTITION for training. The CPU partition also must exist at your site.
export GPU_PARTITION="${GPU_PARTITION:-}"
export UNIFIED_CPU_PARTITION="${UNIFIED_CPU_PARTITION:-ou_cheme}"
export GPU_TYPE="${GPU_TYPE:-h200}"
# Recovered historical WAXAL revision; override only for a separately documented reproduction.
export DATA_REVISION="${DATA_REVISION:-c5a79482dd2a204fce90f51a349d0c2c81170a4d}"
