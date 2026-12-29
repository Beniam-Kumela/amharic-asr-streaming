# Native MLX FP32 streaming: stage 1

Additive port of the supplied unified_stream.py and unified_live.py. Original weights, source, benchmark and CPU gate remain unchanged. Converts the streaming-trained checkpoint in memory (not the retired unadapted offline MLX weights). Uses actual pruned head counts, FFN widths, layer norm epsilons and activation types. Unrecognized parameters/activations fail closed. Model operations are MLX; feature extraction and tokenizer remain the original CPU implementation. Evaluates logits and cache at each chunk, greedy CTC across boundaries, memoized full-text decoding. No offline full-sequence MLX route or quantization in this stage.

## Install and test on Mac

Use the existing streaming experiment virtual environment; do not use the Terada runtime. Install mlx without upgrading other pinned packages. Run pip check. All CLI commands require the existing CPU gate. Choose fresh output directories, since runs refuse to overwrite results.

```bash
export ROOT="$PWD"
export PY="$ROOT/.venv/bin/python"
cd "$ROOT"
"$PY" -m pip install mlx==0.33.0
"$PY" -m pip check
"$PY" "$ROOT/mac_stream_bench/test_mlx_stream.py" "$ROOT/source"
```

Native synthetic test uses a compact real Transformers model and 112 cache cases (including zero/unbounded context, unequal heads/FFNs, omitted conv and odd final chunk), plus 3 arbitrary-PCM replays. Linux algebra-only test is separate, uses a NumPy/Torch test adapter and is not evidence of native MLX behavior. It passed all 112 cases and 3 PCM replays in the development environment.

```bash
export M="$ROOT/mac_stream_bench/mlx_stage.py"
"$PY" "$M" verify --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/mlx_fp32_gate" --limit 3
```

Real checkpoint gate compares 6 chunk/context settings per recording, every raw argmax token, relative L2 <= 3e-4, logical cache sizes, and exact partial PCM captions at 640/1280 ms. Any discrepancy fails; no automatic tolerance relaxation. Gate applies to this code and version. Outputs parity.csv, status.json, provenance.json. If test fails send the actual traceback or parity.csv.

```bash
"$PY" "$M" bench --root "$ROOT" --gate "$RUN/gate_trained" --mlx-gate "$RUN/mlx_fp32_gate" --out "$RUN/mlx_fp32_fast" --durations 10,60,600 --chunks 1280 --left 2000 --repeats 1
"$PY" "$ROOT/mac_stream_bench/compare_mlx_cpu.py" --cpu "$RUN/cache_ab_10min" --mlx "$RUN/mlx_fp32_fast"
```

Benchmark reuses the same deterministic utterance concatenation, 40 ms packets, measurement loop and memoized caption policy as the CPU A/B. No formal speed claim until real Mac data. Fast replay TTFT is compute-side only; optional --pace real on short runs measures audio-paced TTFT. Peak process RSS may reflect weight conversion, not steady-state deployment; cache byte count is logical tensors, not total GPU or host memory. GPU peak active bytes reported when supported by installed MLX. CPU model is released before timing. No energy results. One run is a pilot; repeat randomized paired benchmarks before publication. For longer output equivalence the comparison script checks input IDs, duration and configuration and compares final transcripts exactly. Next stage: serialize weights, FP16 and quantize eligible matrices (INT8/INT4 with documented fallback for incompatible dimensions), compare WER/CER and performance to this FP32 gate; evaluate held-out recordings.
