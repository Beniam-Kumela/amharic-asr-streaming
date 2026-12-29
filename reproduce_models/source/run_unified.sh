#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
MODE=${1:?Usage: bash run_unified.sh calibrate|parity|smoke|train|eval}
: "${AMH_ENV:?}" "${AMH_DATA:?}" "${W2V_WORK:?}"
export UNIFIED_ROOT=${UNIFIED_ROOT:-$W2V_WORK/unified_stream_v1}
export UNIFIED_MODEL=${UNIFIED_MODEL:-$W2V_WORK/runs/prune50/dense}
export UNIFIED_STATS=${UNIFIED_STATS:-$UNIFIED_ROOT/cmvn512.json}
export UNIFIED_MARKER=${UNIFIED_MARKER:-$UNIFIED_ROOT/parity.json}
export RUN=${RUN:-$MODE} UNIFIED_ACTION=$MODE
export CHUNKS=${CHUNKS:-16,32,64,128} LEFTS=${LEFTS:-200,400,-1}
export VAL_LEFT=${VAL_LEFT:-200} LIMIT=${LIMIT:-400} SPLIT=${SPLIT:-validation} CACHED=${CACHED:-1}
export TRAIN_MODE=${TRAIN_MODE:-unified} OFFLINE_WEIGHT=${OFFLINE_WEIGHT:-0.5} CONSISTENCY=${CONSISTENCY:-0.1} TEACHER_WEIGHT=${TEACHER_WEIGHT:-0}
export LR=${LR:-2e-5} EPOCHS=${EPOCHS:-10} STEPS=${STEPS:-0} ACCUM=${ACCUM:-4} VAL_LIMIT=${VAL_LIMIT:-400} TRAIN_LIMIT=${TRAIN_LIMIT:-0} SAVE_EVERY=${SAVE_EVERY:-500} RESUME=${RESUME:-0} PREFIX=${PREFIX:-auto} AMP=${AMP:-bf16}
export GPUS=${GPUS:-4} THREADS=${THREADS:-4} DEVICE=${DEVICE:-cpu}
mkdir -p logs "$UNIFIED_ROOT"
for f in "$UNIFIED_MODEL/architecture.json" "$UNIFIED_MODEL/weights.pt" "$AMH_DATA/train.jsonl" "$AMH_DATA/validation.jsonl" model.py data.py train.py; do test -f "$f" || { echo "Missing: $f" >&2; exit 1; }; done
unset SBATCH_GPUS_PER_NODE SBATCH_GPUS SBATCH_GRES SBATCH_DEPENDENCY SBATCH_ARRAY
args=(--parsable --export=ALL --nodes=1 --ntasks=1 --job-name="w2vb-u-$RUN" --output='logs/%x-%j.out')
if [[ -n ${DEPENDS:-} ]]; then args+=(--dependency="afterok:$DEPENDS" --kill-on-invalid-dep=yes); fi
case "$MODE" in
 calibrate|parity|eval)
    if [[ "$MODE" == calibrate ]]; then [[ ! -e "$UNIFIED_STATS" ]]; export LIMIT=${CAL_LIMIT:-512}; fi
    if [[ "$MODE" == parity ]]; then [[ ! -e "$UNIFIED_MARKER" ]]; export LIMIT=${PARITY_LIMIT:-3}; fi
    if [[ "$MODE" == eval ]]; then [[ ! -e "$UNIFIED_ROOT/evals/$RUN" ]]; fi
    args+=(--partition="${UNIFIED_CPU_PARTITION:-ou_cheme}" --cpus-per-task="$THREADS" --mem="${MEM:-32G}" --time="${WALLTIME:-12:00:00}")
    if [[ "$DEVICE" == cuda ]]; then
      echo 'This wrapper reserves CPUs for calibration/parity/eval; set DEVICE=cpu.' >&2; exit 2
    fi
    ;;
 smoke|train)
    : "${GPU_PARTITION:?Set GPU_PARTITION to your H200 partition}"
    if [[ "$MODE" == smoke ]]; then export GPUS=${SMOKE_GPUS:-1} STEPS=12 ACCUM=1 TRAIN_LIMIT=64 VAL_LIMIT=8 SAVE_EVERY=12; fi
    [[ "$RESUME" == 1 || ! -e "$UNIFIED_ROOT/runs/$RUN/args.json" ]]
    gres=gpu:$GPUS; [[ -z ${GPU_TYPE:-h200} ]] || gres=gpu:${GPU_TYPE:-h200}:$GPUS
    args+=(--partition="$GPU_PARTITION" --gres="$gres" --cpus-per-task="$((GPUS*4))" --mem="${MEM:-128G}" --time="${WALLTIME:-12:00:00}")
    ;;
 *) echo "Unknown mode: $MODE" >&2; exit 2;;
esac
sbatch "${args[@]}" unified.sbatch
