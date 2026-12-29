# Unified offline/streaming W2v-BERT CTC

Additive files for `amh_w2vbert_pruning`. Uses the existing `env.sh`, `model.py`, `data.py`, `train.py`, WAXAL manifests and original 303,053,467-parameter `prune50/dense` checkpoint. No new package installations. Does not modify original source, models or previous screening results. Target Transformers 4.51.3 and the original relative-key architecture with one k=3, s=2, p=1 adapter. Fails early for other architectures. Unquantized training; deployment quantization and MLX/ONNX conversion are separate future work.

## Method

- Offline mode: full attention and original utterance-level per-mel normalization, with valid feature frames only (the previous evaluator retained a possible padded final stack; establish a new matched baseline).
- Streaming mode: same learned parameters, chunk mask allowing the current chunk and L previous encoder frames; no later chunks. Encoder frames are 20 ms; adapter frames are 40 ms. All chunk/history sizes must be even encoder-frame counts (or -1 for unbounded past).
- Streaming frontend: original pinned HF 25 ms/10 ms Kaldi log-mel kernel, incremental overlapping waveform buffer, train-only fixed per-mel normalization, pairs of frames stacked, incomplete final pair discarded as in valid-mask convention. Fixed normalization is an engineering choice, not claimed optimal. Calibration uses 512 seeded training utterances <=40 s by default. No validation or test audio for fitting normalization.
- Causal Conformer depthwise convolution caches k-1 post-GLU activations. Removed conv branches remain removed. Adapter convolution window for output j is [2j-1,2j,2j+1]. Even-aligned chunks require no next-chunk inputs; cache one previous normalized input separately for residual and attention branches. Final odd chunk is zero-padded on the right as in the original convolution. No adapter weight change or artificial delay beyond chunk availability. This does not generalize to arbitrary kernel/stride/padding or misaligned chunks.
- Cached attention stores projected K/V, preserving each pruned head count and relative-key score. Bounded history cache truncates exactly to L frames (L/2 in adapter); unlimited history is for experiments, not long-session deployment. Full-utterance masked training uses the same receptive field. Cache state is inference-only and reset per recording/session. Greedy CTC retains the last raw token across boundaries; repeated nonblank tokens separated by a blank are preserved.
- Two forwards per training item (batch size 1). Offline and streaming CTC plus temperature-2 framewise KL from detached same-model offline predictions. Default L = CTC_stream + 0.5 CTC_offline + 0.1 KL. KL averaged over valid post-adapter frames. Optional frozen original teacher KL (coefficient TEACHER_WEIGHT). Framewise alignment may be imperfect; test CONSISTENCY=0 as an ablation. Both branches use identical transcript labels and valid output lengths. No new parameters or pruning masks, no repeated pruning. LayerDrop and SpecAugment disabled, normal dropout retained. CTC infeasible samples skip supervised CTC with graph-connected zero loss and are counted locally; optional KL remains. BF16 autocast, AdamW, clipped gradients, 5% warmup and decay to 10% LR floor. DDP 4 GPUs, accumulation 4 (effective batch 16). All hyperparameters proposed, not tuned.

## Cluster commands

Upload ZIP to home and extract in existing project. Each submission is an independent Slurm job, not a job array. CPU partition defaults to `ou_cheme`; GPU partition read from your existing env.sh (set GPU_PARTITION if absent). GPU GRES type h200 by default. Full runs request 12h; smoke 1h recommended. Reserve disk for model/optimizer checkpoint plus atomic temporary copies (at least 15 GB per active run).

```bash
cd "$HOME/orcd/scratch/etc/amh_w2vbert_pruning"
source env.sh
unzip -n ~/w2vbert_unified_streaming.zip
export UNIFIED_ROOT="$W2V_WORK/unified_stream_v1"
# If GPU_PARTITION is not defined, set it to the H200 partition used by earlier training.
echo "${GPU_PARTITION:-UNSET}"
# CPU jobs, automatically chained:
C=$(RUN=cmvn WALLTIME=02:00:00 bash run_unified.sh calibrate)
P=$(RUN=parity DEPENDS="${C%%;*}" WALLTIME=02:00:00 bash run_unified.sh parity)
echo "calibration=$C parity=$P"
```

Check logs for CALIBRATION PASS, UNIFIED MOCK PASS, UNIFIED HF SELFTEST PASS and UNIFIED PARITY PASS. The real checkpoint parity gate hashes original compact weights and normalization stats. If any test fails, stop; do not loosen tolerances. The same calibration can be reused for subsequent weights. Parity uses three validation samples, not test.

```bash
# GPU training smoke (queued after parity)
S=$(RUN=smoke_unified DEPENDS="${P%%;*}" WALLTIME=01:00:00 bash run_unified.sh smoke)
echo "$S"
# optional 4 GPU DDP smoke after the first succeeds
RUN=smoke_unified_ddp SMOKE_GPUS=4 WALLTIME=01:00:00 bash run_unified.sh smoke
```

Smoke: 12 optimizer steps, 64 training rows, 8 validation rows. Inspect loss, CTC infeasible counts, validation and UNIFIED TRAIN PASS; smoke quality is not meaningful. No full run until smoke passes. A useful initial full-size validation baseline (original weights, new frontend):

```bash
RUN=baseline_new_frontend CACHED=0 LIMIT=400 WALLTIME=12:00:00 bash run_unified.sh eval
```

This also evaluates full-context attention with global CMVN (`(0,-2)` in metrics) to separate normalization from restricted attention. `left_frames=-2` is an evaluation label only. Baseline defaults to all 12 streaming configurations; narrow CHUNKS and LEFTS to reduce runtime. CACHED=0 evaluates masked full-utterance inference, not streaming latency.

## Pilot and full training

After smoke and context screen results, adjust LEFTS/VAL_LEFT before training. Start a 1,000-step pilot, then choose full runs. The training schedule is fixed for a run; the pilot is a separate experiment, not a continuation into the 10-epoch schedule.

```bash
RUN=unified_pilot STEPS=1000 SAVE_EVERY=250 VAL_LIMIT=100 WALLTIME=12:00:00 bash run_unified.sh train
# Main experiment, only after pilot review:
RUN=unified_dynamic EPOCHS=10 WALLTIME=12:00:00 bash run_unified.sh train
```

If unlimited left context substantially improves WER, set `LEFTS=-1 VAL_LEFT=-1` initially. Otherwise default random chunk 16/32/64/128 frames (320/640/1280/2560 ms) and left 200/400/-1 (4s/8s/unlimited). The baseline training selection evaluates full-context and all chunk durations at VAL_LEFT. Best score = mean of offline WER and average streaming WER, not test WER. Training mode offline selects only offline WER.

Controls (run separately after successful pilot):

```bash
# Same amount of optimization, full-context CTC only
RUN=offline_control TRAIN_MODE=offline EPOCHS=10 bash run_unified.sh train
# Fixed chunk, shared offline+streaming loss, no consistency KL
RUN=fixed640 TRAIN_MODE=fixed CHUNKS=32 LEFTS=-1 VAL_LEFT=-1 CONSISTENCY=0 EPOCHS=10 bash run_unified.sh train
# Dynamic chunks without KL
RUN=dynamic_no_kl CONSISTENCY=0 EPOCHS=10 bash run_unified.sh train
# Optional frozen 606M teacher, extra memory/time; pilot first
RUN=dynamic_teacher TEACHER_WEIGHT=0.1 EPOCHS=10 bash run_unified.sh train
```

Use same random seed, data, total optimizer steps and GPU count for controlled comparisons. For a pure fixed streaming loss set OFFLINE_WEIGHT=0 CONSISTENCY=0. Actual H200 memory and runtime not measured. To resume after timeout, use identical settings, same GPUS, `RESUME=1` and the same RUN. Check `last.pt` exists, no concurrent job writes that run. Optimizer and sample position restored; dropout RNG is not restored exactly. If final validation was interrupted, run eval separately on a completed saved checkpoint; best selection is only updated on completed validations. Changing total steps or epochs on resume is rejected to preserve the schedule.

## Inference evaluation

After training, explicitly use best checkpoint. Run parity again using a distinct marker (existing marker is immutable). Then compare masked and cached WER/CER on identical validation recordings:

```bash
export UNIFIED_MODEL="$UNIFIED_ROOT/runs/unified_dynamic/best"
export UNIFIED_MARKER="$UNIFIED_ROOT/parity_trained.json"
P2=$(RUN=parity_trained WALLTIME=02:00:00 bash run_unified.sh parity)
RUN=trained_masked CACHED=0 CHUNKS=16,32,64 LEFTS=200 LIMIT=400 DEPENDS="${P2%%;*}" bash run_unified.sh eval
RUN=trained_cached CACHED=1 CHUNKS=16,32,64 LEFTS=200 LIMIT=400 DEPENDS="${P2%%;*}" bash run_unified.sh eval
```

Use validation for selection; only after finalizing model/chunk/history use `SPLIT=test LIMIT=0` with a fresh RUN. Eval metrics report corpus WER/CER using existing scorer, parameter count in stdout, acoustic forward+greedy decode RTF with precomputed features and no simulated real-time arrival, max tensor cache bytes. No peak process RAM, first-token latency or timestamp alignment benchmark yet. CPU RTF comparisons across different nodes/concurrent load are indicative only. LiveSession in unified_live.py accepts arbitrary 16 kHz mono float PCM, emits new logits and cumulative transcript; parity tests PCM-to-logit equality. It does not capture microphone, perform VAD, or implement UI. For on-device usage copy `unified_stream.py`, `unified_frontend.py`, `unified_live.py`, existing loader and best checkpoint (including streaming.json, which embeds normalization stats). Runtime remains PyTorch; MLX and INT4 are not yet implemented for the streaming path.

## Verification and limitations

Locally ran Python compilation, Bash syntax and dependency-light PyTorch mock tests: compact relative-key algebra vs explicit reference, 112 chunk/context/length combinations, prefix invariance, bounded caches, adapter odd/even lengths, incremental synthetic fbank, CTC boundary collapse, paired gradient finiteness. Transformers 4.51.3 could not be installed locally, and actual model, dataset, GPU and Slurm are not available in the authoring environment. Mandatory cluster parity checks include tiny real HF compact model with gradients, native HF masked/full logits, actual checkpoint FP32 parity, real incremental frontend and PCM session, cached/noncached equality and incremental decoding. No real WER, latency, runtime, or training claim. The training implementation and fixed-stat frontend are new, not exact reproductions of a paper. Verify with smoke before expensive runs.

References: NVIDIA cache-aware Conformer https://arxiv.org/abs/2312.17279 ; XLSR-Transducer https://arxiv.org/abs/2407.04439 ; HF pinned model https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/wav2vec2_bert/modeling_wav2vec2_bert.py ; HF frontend https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/seamless_m4t/feature_extraction_seamless_m4t.py .
