#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source env.sh
PY="$AMH_ENV/bin/python"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=(--model "$UNIFIED_MODEL" --data "$AMH_DATA" --stats "$UNIFIED_STATS" --threads "$THREADS")
case "$UNIFIED_ACTION" in
 calibrate) "$PY" unified_job.py calibrate "${base[@]}" --limit "$LIMIT" ;;
 parity)
    "$PY" test_unified_mock.py
    "$PY" test_unified_hf.py
    "$PY" unified_job.py parity "${base[@]}" --limit "$LIMIT" --marker "$UNIFIED_MARKER" ;;
 smoke|train)
    nvidia-smi
    args=(--out "$UNIFIED_ROOT/runs/$RUN" --marker "$UNIFIED_MARKER" --mode "$TRAIN_MODE" --chunks "$CHUNKS" --lefts "$LEFTS" --val-left "$VAL_LEFT" --epochs "$EPOCHS" --steps "$STEPS" --accum "$ACCUM" --lr "$LR" --offline-weight "$OFFLINE_WEIGHT" --consistency "$CONSISTENCY" --teacher-weight "$TEACHER_WEIGHT" --prefix "$PREFIX" --amp "$AMP" --val-limit "$VAL_LIMIT" --train-limit "$TRAIN_LIMIT" --save-every "$SAVE_EVERY" --device cuda)
    if [[ "$TEACHER_WEIGHT" != 0 ]]; then args+=(--teacher "$W2VBERT_PATH"); fi
    if [[ "$RESUME" == 1 ]]; then args+=(--resume); fi
    "$PY" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" unified_job.py train "${base[@]}" "${args[@]}" ;;
 eval)
    args=(--out "$UNIFIED_ROOT/evals/$RUN" --chunks "$CHUNKS" --lefts "$LEFTS" --limit "$LIMIT" --split "$SPLIT")
    if [[ "$CACHED" == 1 ]]; then args+=(--cached); fi
    "$PY" unified_job.py eval "${base[@]}" "${args[@]}" ;;
 *) exit 2;;
esac
