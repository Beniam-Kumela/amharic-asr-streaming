# Cache profiling and exact decoder memoization

This additive update leaves `source/`, the existing `bench.py`, weights, and parity gate untouched. CPU FP32 only. The existing `LiveSession.push()` calls the tokenizer on the full collapsed CTC ID sequence for each 40 ms PCM packet, even when that sequence is unchanged. The new `memo` variant reuses the exact previous decoded string when the append-only sequence length has not changed. No approximation, text stitching, new weights, or change to chunk/left-context settings. This does not remove growing cost on packets that append tokens; more aggressive incremental detokenization would require tokenizer-specific parity testing.

## Run

Use the existing environment and parity gate, with all other inference jobs stopped. Unzip into the project root.

```
export ROOT="$HOME/Documents/projects/ethio-asr-streaming"
export PY="$ROOT/.venv/bin/python"
export P="$ROOT/mac_stream_bench/cache_profile.py"
# RUN must point to the previous successful run (with gate_trained).
"$PY" "$ROOT/mac_stream_bench/test_cache_profile.py" "$ROOT/source"
"$PY" "$P" --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/cache_diagnostic" --durations 120 --chunks 1280 --diagnostic
"$PY" "$P" --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/cache_ab_10min" --durations 600 --chunks 1280
```

Output directories must be new. Both commands replay original and memo on the identical deterministic WAXAL validation audio sequence, using the existing complete-utterance concatenation and seed. Actual audio duration can exceed the requested target by the last utterance. Progress is printed every 30 seconds of audio. Both variants use 40 ms packets, 2 s left context, four threads, and the existing cached replay and instrumentation. Warmup runs are excluded. For repetitions, use `--repeats 3`; the variant order alternates with duration/repetition. The one-pair 600 s run is a pilot. The CPU parity gate is required and its source/checkpoint/benchmark hashes are checked.

## Outputs

- `comparison.csv`: exact output parity, RTF, speedup, total decode calls, decode-call reduction, encoder-cache bytes.
- `runs.csv`: original benchmark metrics, full replay wall time, WER/CER, memory and token/caption hashes.
- `windows.csv` (diagnostic only): per 30 s audio bin, frontend, encoder, CTC update, tokenizer and total session durations and calls; sum of decoded ID lengths; session RTF. Stage durations are nested within session duration, not additional to it. Session time excludes replay monitoring; full replay wall includes it. The diagnostic has additional timing instrumentation and is not a formal performance result.
- One JSON record per case, provenance, and final `status.json` after paired checks.

Run `report_cache_profile.py <diagnostic output directory>` to see aggregate stage time and first/last window time. A non-diagnostic A/B retains lightweight matching instrumentation (hashing changed captions and final IDs, counters and progress); it is a matched benchmark, not bare model forward latency. It uses existing `bench.run_audio()` compute RTF (timed push including caption monitoring) and records full replay wall time as a secondary metric. The digest check covers each changed text with its PCM position, plus exact final collapsed IDs; the model inference path itself is unchanged. No proof of Apple GPU performance or memory scaling is provided by this CPU experiment. Model/cache tensors and weights are not altered. The mock test was run with Linux CPU torch 2.5.1; real model checks run on the user's Mac pinned environment.

Inspect whether growing tokenizer time explains the RTF rise; if encoder time also grows, investigate CPU thermal effects or attention cache implementation separately. Do not claim a speedup without the A/B results. If early/late bins have very different audio content, interpret their costs with token counts and emitted chunks in mind.
