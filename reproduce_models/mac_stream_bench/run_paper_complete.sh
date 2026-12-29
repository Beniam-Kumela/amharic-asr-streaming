#!/usr/bin/env bash
# Freeze configuration; use separate directories for test and validation replays.
set -euo pipefail
: "${ROOT:?Set ROOT to the ethio-asr-streaming project}"
: "${RUN:?Set RUN to the existing validated ASR run}"
: "${PAPER:?Set PAPER to a fresh output directory}"
PY="$ROOT/.venv/bin/python"
B="$ROOT/mac_stream_bench/paper_asr.py"
CONFIRM="$RUN/quant_search400"
mkdir -p "$PAPER"
run_variant() {
    local action="$1" variant="$2" out="$3" gate="$RUN/gate_trained"
    shift 3
    local extra=()
    case "$variant" in
      base) gate="$RUN/gate_base" ;;
      fp32|fp16|int8) extra=(--mlx-gate "$RUN/mlx_fp32_gate" --accuracy-gate "$RUN/mlx_quant_${variant}_accuracy400") ;;
      int4) extra=(--mlx-gate "$RUN/mlx_fp32_gate" --accuracy-gate "$CONFIRM/denseconv_g32") ;;
    esac
    # The optional array is safe even on macOS Bash 3.2 with nounset.
    "$PY" "$B" "$action" --root "$ROOT" --gate "$gate" --out "$out" --variant "$variant" --chunks 1280 --left 2000 ${extra[@]+"${extra[@]}"} "$@"
}
case "${1:-}" in
  accuracy)
    for v in base trained fp32 fp16 int8 int4; do
      run_variant accuracy "$v" "$PAPER/accuracy/$v"
    done ;;
  fast|real)
    stage="$1"
    if [ "$stage" = fast ]; then
      variants="cpu-buffered cpu-cached-original cpu-cached-memo fp32 fp16 int8 int4"
      durations="10,60,600"
    else
      variants="cpu-buffered cpu-cached-original cpu-cached-memo fp32 fp16 int8 int4"
      durations="60"
    fi
    for rep in 0 1 2; do
      order=$("$PY" -c 'import random,sys; v=sys.argv[2:]; random.Random(100+int(sys.argv[1])).shuffle(v); print(" ".join(v))' "$rep" $variants)
      printf 'Round %s (%s): %s\n' "$rep" "$stage" "$order"
      for v in $order; do
        run_variant timing "$v" "$PAPER/timing/$stage/r${rep}_${v}" --pace "$stage" --durations "$durations" --total-repeats 3 --repeat-index "$rep"
      done
    done ;;
  report)
    "$PY" "$ROOT/mac_stream_bench/report_paper_asr.py" --source "$ROOT/source" --accuracy "$PAPER/accuracy" --timing "$PAPER/timing" --out "$PAPER/report_$(date +%Y%m%d_%H%M%S)" --bootstrap 2000 ;;
  *) echo 'Usage: bash run_paper_asr.sh accuracy|fast|real|report' >&2; exit 2 ;;
esac
