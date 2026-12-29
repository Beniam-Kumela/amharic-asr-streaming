# Ethio-ASR Mac streaming benchmark suite — reference phase

This is an additive runner for the exact `streaming_source.tar.gz` supplied by the user. It does not alter training, weights, or the original source, and never starts cluster jobs. The runner verifies the SHA-256 identities of the 303M pruned checkpoint, unified best checkpoint, CMVN stats and original validation manifest from the December 25 experiment. It intentionally does not call `unified_job.stats()`, because that function expects the full training manifest, which was not transferred. No normalization parameters are refit. The original 400-recording selection is reproduced using `Speech(..., limit=400, seed=42)`, with smaller pilots using its nested prefix. `--limit 0` means 400 validation recordings or the entire test split. Only relative audio-path changes are allowed in a portable manifest.

## Installation and first run

Run from `reproduce_models/` after following the model guide:

```bash
export ROOT="$PWD"
cd "$ROOT"
export PY="$ROOT/.venv/bin/python"
export B="$ROOT/mac_stream_bench/bench.py"
export RUN="$ROOT/results/mac_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
```

The expected `source/`, `models/pruned303m/`, `models/unified303m/`, `models/cmvn512.json`, `data/waxal/`, and `data/provenance/` were created by the transfer instructions. If still archived, verify and extract them first. Reuse the already-created ARM64 `.venv`. If not created, create with native Python 3.10 or 3.11; use the supplied requirements file rather than the complete Linux freeze. If a pin cannot be installed, report the error; do not silently change the reference dependencies.

```bash
"$PY" -c 'import platform,torch,transformers; assert platform.machine()=="arm64"; assert transformers.__version__=="4.51.3"; print(torch.__version__,torch.backends.mps.is_available())'
"$PY" -m pip check
# Install if needed, not into system Python:
# "$PY" -m pip install -r "$ROOT/mac_stream_bench/requirements-mac.txt"
```

Run upstream and runner tests:

```bash
cd "$ROOT/source"
"$PY" test_unified_hf.py
"$PY" "$ROOT/mac_stream_bench/test_bench.py" "$ROOT/source"
cd "$ROOT"

"$PY" "$B" verify --root "$ROOT" --model pruned303m --out "$RUN/gate_base"
"$PY" "$B" verify --root "$ROOT" --model unified303m --out "$RUN/gate_trained"
```

Both verify runs must report `MAC PARITY PASS`. Gates verify the actual model against native HF offline logits, incremental frontend equivalence, cached vs masked logits, bounded cache, prefix invariance, incremental CTC and end-to-end PCM. The real-checkpoint tests preserve the upstream tolerances. All benchmark commands require a matching successful gate (same weights, stats, source, benchmark code, backend, Torch and Transformers). An output directory must be new; failed or interrupted runs retain partial results and are not marked complete. Use a fresh directory for retries. Keep the `RUN` variable or record the path if you reopen Terminal.

## 1. Reference validation accuracy and matched RTF

Start with a 10-recording pilot on each model, then reproduce the complete 400-recording baseline. `offline` uses the original utterance CMVN; `offline_global`, masked and cached modes use the fixed train-only global CMVN. Masked and cached timing is precomputed features + model + greedy decoding; separate prep+compute+decode RTF includes frontend and device transfer but not file loading. Warmups are excluded. Timing measurements are synchronized on MPS; sampled RSS after each utterance is a lower-bound sample, not a true process peak.

```bash
for MODEL in pruned303m unified303m; do
  GATE=base
  [ "$MODEL" = unified303m ] && GATE=trained
  "$PY" "$B" accuracy --root "$ROOT" --model "$MODEL" --gate "$RUN/gate_$GATE" \
    --out "$RUN/pilot_$MODEL" --limit 10 --modes offline,masked,cached --chunks 640,1280
 done
```

Full reference evaluations (run sequentially, not in parallel):

```bash
for MODEL in pruned303m unified303m; do
  GATE=base
  [ "$MODEL" = unified303m ] && GATE=trained
  "$PY" "$B" accuracy --root "$ROOT" --model "$MODEL" --gate "$RUN/gate_$GATE" \
    --out "$RUN/reference_$MODEL" --limit 0 --modes offline,offline_global,masked,cached \
    --chunks 320,640,1280,2560 --lefts 4000 || break
 done
```

Expected approximate normalized WER for the selected best checkpoint: offline 19.77%, 320 ms 30.64%, 640 ms 26.21%, 1280 ms 24.02%, 2560 ms 22.53%. Compare actual values to historical runs; slight hardware numerical differences may occur. Do not substitute these reference numbers for measured ones. To check full-cohort cached/masked transcript agreement and paired bootstrap uncertainty:

```bash
"$PY" "$ROOT/mac_stream_bench/paired_accuracy.py" --source "$ROOT/source" \
  --a "$RUN/reference_unified303m/masked_c32_l200.jsonl" \
  --b "$RUN/reference_unified303m/cached_c32_l200.jsonl" --out "$RUN/parity_640.json"
```

To compare retraining, use corresponding masked files from the base and trained runs. Bootstrap resamples paired utterances, not speakers; do not interpret as a speaker-cluster confidence interval.

## 2. Extended context sweep

Screen 42 configurations on the nested 50-recording validation cohort using masked full-utterance inference. The 20 ms encoder / 40 ms adapter requires all chunks and finite left contexts to be multiples of 40 ms. Do not select on test data.

```bash
"$PY" "$B" accuracy --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/context_screen" --limit 50 --modes offline,masked \
  --chunks 80,160,320,640,1280,2560 --lefts 320,640,1000,2000,4000,8000,-1
```

Re-evaluate selected configurations on 400 recordings using `--modes masked,cached`, `--limit 0`, and the selected chunks/contexts. The CLI evaluates a Cartesian product; use separate runs for non-rectangular selections. Smaller-than-trained contexts are extrapolation, not a claim of optimality.

## 3. Time to first token and responsiveness

All methods below use identical global CMVN and identical 40 ms PCM packets; offline waits for full audio. Cached uses the original `LiveSession` (not a simulation based only on RTF). Repeated prefix recomputes full attention over available features every chunk and revises the whole partial; buffered recomputes full attention over a rolling window and commits only the most recent aligned chunk logits with CTC boundary handling. The latter is a deliberately defined baseline, **not** the current Terada production implementation. No model parameters change. The same seeded validation starts are paired across configurations and durations; input streams concatenate real validation utterances with 250 ms silence. TTFT uses exact duration truncation, and does not report WER on truncated text. These are constructed audio sessions, not natural 60-minute conversations.

Initial real-time pilot:

```bash
"$PY" "$B" latency --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/latency_pilot" --modes offline,prefix,buffered,cached \
  --chunks 640 --lefts 4000 --durations 1,5,10 --repeats 3 --pace real --trace
```

Full latency benchmark, after pilot inspection:

```bash
"$PY" "$B" latency --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/latency_real" --modes offline,prefix,buffered,cached \
  --chunks 640,1280 --lefts 4000 --durations 1,2,5,10,20,30,60 \
  --repeats 10 --pace real --trace --no-memory-samples
```

Run a separate fast replay with `--pace fast`, `--out "$RUN/latency_fast"`, and no `--trace` for compute-only comparisons. The `ttft_s`/`first_text_s` fields are actual elapsed wall time from replay start; fast replay has no real audio arrival and is not user latency. `first_token_compute_s`/`first_text_compute_s` sum timed processing until emission; `audio_at_first_token_s` is required delivered audio at that point. `first_word_boundary_s` is a tokenizer-delimiter proxy (or final transcript at flush), not an aligned acoustic word timestamp. Real replay uses `time.perf_counter()` and sleeps to actual scheduled audio arrival times; it records backlog and next-packet deadline misses, not real microphone, VAD, or UI delays. Final response is measured from **known audio end**, not detected VAD endpoint. Word-level acoustic emission delay requires independent timestamp alignments, which are not supplied. The event trace records timestamped partials for future alignment and stability analysis. No token emitted is stored as missing (`null`), not zero. Report number of successful emissions alongside median/P95, especially for short clips. Energy and real microphone/VAD integration are not implemented in this reference phase.

## 4. Computational and memory scaling

Fast (unpaced) replay uses complete utterances and reports exact actual audio duration, final reference/hypothesis, WER/CER, compute time, persistent state bytes, sampled RSS, and process-lifetime RSS high-water. Unlike validation WER, scaling WER is over concatenated sessions. A long continuous session with no state reset can behave differently from per-utterance evaluation. No dense full-attention run beyond 60 seconds by default, to avoid unreasonable memory growth. Skipped cases are explicitly logged. Peak RSS of a process that has run multiple cases is not isolated per case; sampled RSS and persistent state are reported separately. MPS driver memory and tensor allocations are not additive with RSS on unified-memory hardware.

```bash
"$PY" "$B" scaling --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/scaling_short" --modes offline,prefix,buffered,cached \
  --chunks 640 --lefts 4000 --durations 10,30,60,120,300 --repeats 3
```

Extend bounded methods separately only after short runs pass:

```bash
"$PY" "$B" scaling --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/scaling_long" --modes buffered,cached --chunks 640 --lefts 4000 \
  --durations 600,1800,3600 --repeats 3
```

Avoid simultaneous benchmarks, maintain stable power/thermal conditions, and keep other workloads minimal. To isolate process lifetime peak memory, execute each selected configuration in a new process (one chunk, context, duration, mode, repeat). The dense cap can be changed deliberately only after monitoring memory; no unmeasured extrapolation.

## 5. CPU vs MPS and profiling

Do not use CPU fallback for a native GPU comparison. MPS is not guaranteed to support all operations in the custom architecture; first run the real parity gate on that backend. Use the same commands above with `--device mps` and separate output directories/gate. A failure is a backend compatibility result, not a reason to relax tolerances.

```bash
unset PYTORCH_ENABLE_MPS_FALLBACK
"$PY" "$B" verify --root "$ROOT" --device mps --out "$RUN/gate_trained_mps"
"$PY" "$B" accuracy --root "$ROOT" --device mps --gate "$RUN/gate_trained_mps" \
  --out "$RUN/mps_pilot" --limit 10 --modes offline,masked,cached --chunks 640,1280
```

Diagnostic profile (do not mix with uninstrumented performance runs):

```bash
"$PY" "$B" scaling --root "$ROOT" --gate "$RUN/gate_trained" \
  --out "$RUN/cache_profile" --modes cached --chunks 640 --lefts 4000 \
  --durations 30 --repeats 1 --profile --no-memory-samples
"$PY" -c 'import pstats,sys; pstats.Stats(sys.argv[1]).sort_stats("cumulative").print_stats(30)' "$RUN/cache_profile/profile.prof"
```

Python profiling exposes interpreter overhead and CPU operator calls, not a complete GPU kernel timeline. Cache changes should be made separately and reverified against the original model; this package intentionally retains the existing implementation. For thread sensitivity, repeat identical CPU runs with `--threads 1`, `2`, `4`, `8`, and the documented hardware count. The timings are not interchangeable with earlier cluster measurements.

## 6. Held-out evaluation (after selection)

Freeze backend, checkpoint and chunk/context configuration using validation only. Example (replace selected values with actual choice):

```bash
"$PY" "$B" accuracy --root "$ROOT" --gate "$RUN/gate_trained" --split test \
  --limit 0 --out "$RUN/test_trained" --modes offline,masked,cached --chunks 640 --lefts 4000
"$PY" "$B" accuracy --root "$ROOT" --model pruned303m --gate "$RUN/gate_base" --split test \
  --limit 0 --out "$RUN/test_base" --modes offline,masked,cached --chunks 640 --lefts 4000
```

Use the same independent test cohort for all variants. Do not tune based on its scores. The original 606M weights were not part of the transfer, so this reference phase compares the two matched 303M checkpoints. Existing offline pruning figures remain separate evidence.

## 7. Plots

Every completed run writes summary CSV plus per-recording or per-session JSONL, provenance, and status. Plots are generated from actual results; absent configurations remain absent. Compare only matched datasets, thread counts and backend:

```bash
"$PY" "$ROOT/mac_stream_bench/plot_results.py" \
  "$RUN/reference_pruned303m" "$RUN/reference_unified303m" \
  --compare --out "$RUN/figures_reference"
"$PY" "$ROOT/mac_stream_bench/plot_results.py" \
  "$RUN/context_screen" "$RUN/latency_pilot" "$RUN/scaling_short" \
  --out "$RUN/figures_streaming"
```

The script outputs PNG, SVG and PDF. Latency plots use medians and empirical P95 across repetitions; with 3 repetitions the P95 is only exploratory. Scaling curves label target durations, with actual median duration in `aggregated.json`. Only successful, non-profile runs are accepted. For the next iteration share `provenance.json`, `summary.csv`, `parity.json` (if present), and errors; raw traces are optional. No model or dataset uploads required.

## Remaining MLX phase

The supplied archive contains the PyTorch streaming implementation but no existing MLX converter/runtime. Native MLX streaming, FP16/INT8/INT4 conversion, energy and production Terada integration are not implemented here. They need the existing offline MLX port and quantization policy as well as results of the reference benchmarks. The next port will preserve cache state and CTC behavior and must pass the same real-data equivalence gates before quantization. Existing offline INT4 weights are not the unified checkpoint and cannot substitute for it.

## Verification performed in the authoring environment

Python syntax and upstream mock tests (112 cache cases), additional runner mock tests (all PCM paths, deterministic session creation, prefix/rolling baselines, actual pacing). No access to the actual Mac, checkpoints or audio in the authoring environment; no claim of real model or backend parity or measured performance until you run the gates and benchmarks locally.
