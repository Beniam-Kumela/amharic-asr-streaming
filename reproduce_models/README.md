# Reproduce the models

All commands in this guide assume the working directory is `reproduce_models/`. Use new output locations. Original training and inference copies are deliberately separate; `source/` must stay unchanged for archived inference source hashes. Starting checkpoint preparation is covered by the [companion study](https://github.com/Beniam-Kumela/amharic-asr-compression), not repeated here.

## Environment and data

Copy `config.example.sh` to `config.local.sh`, edit for your site and `source config.local.sh`. `setup.sh mac` or `setup.sh cluster` identifies the captured package snapshot. `--install` attempts installation in a new local `.venv`; snapshots are not guaranteed portable or identical to the historical training environment (install appropriate CUDA PyTorch wheels and use an Apple Silicon Python for MLX). Check package versions and run native tests before training or benchmarking.

Restore the starting PyTorch model with `architecture.json`, `weights.pt`, processor and tokenizer files in `models/pruned303m/`; the adapted checkpoint goes in `models/unified303m/`. The [model repository](https://huggingface.co/beniam1/amharic-asr-303m-streaming) provides the adapted weights; the [original checkpoint](https://huggingface.co/beniam1/amharic-asr-303m) provides the starting weights. Exact inference identities are checked by `mac_stream_bench/bench.py`. CMVN512 is supplied in `models/cmvn512.json`.

Historical WAXAL manifest hashes are in `evidence/dataset_manifest_sha256.json`. The historical Hub revision was reconstructed as [`c5a79482dd2a204fce90f51a349d0c2c81170a4d`](https://huggingface.co/datasets/badrex/waxalNLP-ethiopic-final/tree/c5a79482dd2a204fce90f51a349d0c2c81170a4d) from the original cache and commit history; all three original manifest hashes match. See [revision evidence](evidence/waxal_revision_recovery.json). The example configuration pins this revision. Use historical manifests/audio if available; otherwise prepare in a new directory using the original preparation implementation or companion's resumable loader. Fresh preparation is not automatically byte-identical: verify the manifests before claiming exact reproduction:

```sh
: "${DATA_REVISION:?Set a pinned dataset revision}"
"$AMH_ENV/bin/python" cluster_training/data.py prepare --root "$AMH_DATA" --source badrex/waxalNLP-ethiopic-final --revision "$DATA_REVISION"
"$AMH_ENV/bin/python" cluster_training/data.py audit --root "$AMH_DATA"
python3 verify_manifests.py "$AMH_DATA"
```

A hash mismatch must not be ignored when claiming exact reproduction. Compare split counts, ordering, IDs and speaker disjointness. The historical test set has 3,420 utterances; the original report did not audit training-manifest overlap. Keep raw manifests/audio outside Git. For Mac benchmark replay, data paths are `data/waxal/` and optionally `data/provenance/` for original manifests if audio paths were rewritten.

## Unified training (Linux/Slurm)

Original recipe: `../reproduce_figures/data/args.json`. Four GPUs, BF16, accumulation 4, 10 epochs, 23,760 steps, seed 42, max 40 s audio, LR 2e-5, 5% warmup, offline weight 0.5, KL weight 0.1, no external teacher. Selected step 21,500. Job 33755473 completed in 11:35:34. Original package snapshot is not a verified historical lockfile.

```sh
source config.local.sh
cd cluster_training
cp -n env.example.sh env.sh
source env.sh
C=$(RUN=cmvn WALLTIME=02:00:00 bash run_unified.sh calibrate)
P=$(RUN=parity DEPENDS="${C%%;*}" WALLTIME=02:00:00 bash run_unified.sh parity)
# Wait for calibration and parity PASS, inspect logs, then submit:
RUN=unified_dynamic GPUS=4 ACCUM=4 EPOCHS=10 CHUNKS=16,32,64,128 LEFTS=200,400,-1 VAL_LEFT=200 VAL_LIMIT=400 LR=2e-5 OFFLINE_WEIGHT=0.5 CONSISTENCY=0.1 TEACHER_WEIGHT=0 AMP=bf16 WALLTIME=12:00:00 bash run_unified.sh train
```

12 h is the wrapper default, not verified historical requested wall time. Use site limits. `cluster_training/test_unified_mock.py` and `test_unified_hf.py` are included in the parity stage. Verify recalibration against the archived CMVN SHA-256. The optional smoke mode uses reduced data and steps; it is not part of the reported run. No test-set selection.

## Native CPU/MLX benchmarks (Apple Silicon)

Use a matching Mac environment and restore model and data paths as described above. The following commands reproduce the archived evaluation in a new run directory.

```sh
export ROOT="$PWD"
export PY="$ROOT/.venv/bin/python"
export RUN="$ROOT/results/validated_run"
export PAPER="$ROOT/results/paper_reproduction"
mkdir -p "$RUN"
"$PY" mac_stream_bench/bench.py verify --root "$ROOT" --model pruned303m --out "$RUN/gate_base" --limit 3
"$PY" mac_stream_bench/bench.py verify --root "$ROOT" --model unified303m --out "$RUN/gate_trained" --limit 3
"$PY" mac_stream_bench/mlx_stage.py verify --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/mlx_fp32_gate" --limit 3
"$PY" mac_stream_bench/context_two_stage.py --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/context_two_stage"
for v in fp32 fp16 int8; do
  "$PY" mac_stream_bench/mlx_quant_stage.py accuracy --root "$ROOT" --gate "$RUN/gate_trained" --mlx-gate "$RUN/mlx_fp32_gate" --precision "$v" --limit 400 --chunks 1280 --left 2000 --out "$RUN/mlx_quant_${v}_accuracy400"
done
"$PY" mac_stream_bench/mlx_quant_search.py accuracy --root "$ROOT" --gate "$RUN/gate_trained" --mlx-gate "$RUN/mlx_fp32_gate" --precision int4 --policy denseconv --group 32 --limit 400 --chunks 1280 --left 2000 --out "$RUN/quant_search400/denseconv_g32"
bash mac_stream_bench/run_paper_complete.sh accuracy
bash mac_stream_bench/run_paper_complete.sh fast
bash mac_stream_bench/run_paper_complete.sh real
bash mac_stream_bench/run_paper_complete.sh report
```

The complete launcher adds two real-paced variants absent in the historical wrapper; the original wrapper remains unchanged. Expect 28 timing groups and 10 held-out rows before the separate buffered evaluation. See `mac_stream_bench/MLX_STAGE.md` and `QUANT_SEARCH.md` for conversion and policy details. See [benchmark protocol](PAPER_BENCHMARKS.md) for replay details. Exact model identity, parity and validation gates must pass before proceeding; no gate is bypassed. The buffered evaluator is additive and uses the original test cohort:

```sh
"$PY" mac_stream_bench/eval_buffered_accuracy.py --root "$ROOT" --gate "$RUN/gate_trained" --reference "$PAPER/accuracy/trained/cached_c1280_l2000.jsonl" --out "$PAPER/buffered_heldout_accuracy"
```

## TTFT scaling

See [TTFT protocol](README_TTFT.md). Use identical duration grid 1,2,3,4,5,6,8,10,20,30 s, 10 seeded repeats, 5 warmups, 40 ms packets, fast replay, no memory samples; omit 1 s from final plot because it may not emit. Record exact cohort provenance. CPU and MLX runners must use the same validated model and paired starting recordings.

```sh
DUR=1,2,3,4,5,6,8,10,20,30
"$PY" mac_stream_bench/bench.py latency --root "$ROOT" --gate "$RUN/gate_trained" --out "$RUN/ttft_cpu" --modes offline,cached --chunks 1280 --lefts 2000 --durations "$DUR" --repeats 10 --warmup 5 --packet-ms 40 --pace fast --no-memory-samples
"$PY" mac_stream_bench/ttft_mlx.py --root "$ROOT" --gate "$RUN/gate_trained" --mlx-gate "$RUN/mlx_fp32_gate" --out "$RUN/ttft_mlx" --durations "$DUR" --repeats 10 --warmup 5
```

Use `latency`, not `scaling`: the original runner truncates to exact durations in latency mode; scaling retains complete final utterances. `../reproduce_figures/scripts/plot_ttft_matched.py` plots the archived raw summary inputs without inference.

## QA and evidence

From this directory `python3 audit_repo.py` checks static syntax, retained source hashes, CMVN identity and training loss reconstruction. Native tests remain beside their corresponding implementation to preserve imports. See `mac_stream_bench/test_*.py`; run with the matching Mac environment and original validated model where required. Static checks do not establish numerical parity or end-to-end hardware correctness. `evidence/` contains original aggregate per-run records and final reports (obsolete earlier final report removed). The [verification record](evidence/RELEASE_CHECKLIST.md) describes the archived results and reproducibility limitations.
