# From Offline to Streaming Amharic ASR

Beniam Kumela · 2026

## Research Resources

- [Research paper (preprint)](https://doi.org/10.20944/preprints202612.3384.v1).
- [Pretrained streaming models (PyTorch and MLX)](https://huggingface.co/beniam1/amharic-asr-303m-streaming).
- [Companion compression study](https://github.com/Beniam-Kumela/amharic-asr-compression) (starting 303M checkpoint).

![Graphical abstract](assets/toc_graphic.png)

This repository contains reproducibility code and numerical evidence for unified offline–streaming adaptation of a structurally pruned 303M-parameter W2v-BERT CTC model, cache-aware inference, and weight-only quantization on Apple Silicon.

## Main results

Held-out WAXAL test set (3,420 recordings):

| Model | Offline nWER (%) | Streaming nWER (%) |
|---|---:|---:|
| Original 303M | 25.787 | 60.064 |
| Adapted 303M | 25.167 | 30.025 |

Streaming adaptation reduces normalized word error rate by approximately 50% relative to the unadapted streaming model.

| Implementation | nWER (%) | nCER (%) | Weights (MB) | State (MB) | RTF | First text (s) | Finalization (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU buffered | 32.365 | 11.953 | 1212.2 | 0.06 | 0.13222 | 1.460 | 182.7 |
| CPU cached, original | 30.025 | 11.310 | 1212.2 | 12.54 | 0.15949 | 1.456 | 134.4 |
| CPU cached, memoized | 30.025 | 11.310 | 1212.2 | 12.54 | 0.08011 | 1.457 | 132.4 |
| MLX FP32 | 30.025 | 11.310 | 1212.2 | 12.54 | 0.02440 | 1.374 | 42.1 |
| MLX FP16 | 30.016 | 11.308 | 606.1 | 6.27 | 0.01976 | 1.365 | 39.7 |
| MLX INT8 | 30.041 | 11.313 | 385.5 | 6.27 | 0.02020 | 1.364 | 42.8 |
| MLX INT4 | 31.175 | 11.680 | 191.8 | 6.27 | 0.02035 | 1.362 | 41.6 |

Recognition accuracy is evaluated on held-out WAXAL; timing on Apple M4 using validation replay, three repeats (600 s target fast replay for compute RTF; 60 s target real-paced replay for latency). Weight and persistent acoustic state sizes are decimal MB. Cached CPU rows share the same recognition model and decoder output; memoization reuses unchanged text. Buffered recognition accuracy uses the same 3,420-recording held-out cohort. The selected operating point uses 1.28 s chunks and 2 s history. INT4/INT8 are weight-only deployment configurations.

## Repository structure

- [reproduce_figures/](reproduce_figures/): archived aggregate inputs, plotting and table scripts, exact manuscript reference renders.
- [reproduce_models/](reproduce_models/): original training, streaming inference, CPU/MLX evaluation, quantization, tests and provenance.
- [assets/](assets/): graphical abstract.

No model binaries, dataset audio, raw transcripts, per-utterance predictions, manuscript source or unrelated experiments are included. Original cluster training and Mac inference source snapshots are kept separately to preserve their respective interfaces and benchmark hashes.

## Reproduce the figures

```sh
cd reproduce_figures
python3.11 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r scripts/requirements-plot.txt
bash reproduce.sh
```

See the [figure guide](reproduce_figures/README.md). No model downloads or GPU are needed. The original Figure 3 is preserved; all plotted values are reconciled with the archived cluster validation and Mac confirmation measurements. Generated plots are not allowed to overwrite the reference renders.

## Reproduce the models

```sh
cd reproduce_models
cp config.example.sh config.local.sh
# Edit local paths and platform settings, then follow the model guide.
bash setup.sh mac  # or: bash setup.sh cluster
```

See the [model guide](reproduce_models/README.md) for dataset preparation, calibration, distributed training and native benchmarks. The selected training checkpoint was step 21,500. The historical WAXAL revision was reconstructed as [`c5a79482dd2a204fce90f51a349d0c2c81170a4d`](https://huggingface.co/datasets/badrex/waxalNLP-ethiopic-final/tree/c5a79482dd2a204fce90f51a349d0c2c81170a4d); the [provenance record](reproduce_models/evidence/waxal_revision_recovery.json) and archived manifest hashes support split verification.

## Pretrained models

The streaming-adapted PyTorch checkpoint and four MLX deployment variants are available in the [model repository](https://huggingface.co/beniam1/amharic-asr-303m-streaming). The original 303M starting checkpoint is described in the companion compression study.

## Citation

```bibtex
@article{kumela2026streamingamharicasr,
  author = {Kumela, Beniam},
  title = {From Offline to Streaming Amharic ASR},
  journal = {Preprints.org},
  year = {2026},
  month = {dec},
  doi = {10.20944/preprints202612.3384.v1},
  url = {https://doi.org/10.20944/preprints202612.3384.v1},
  note = {Preprint, not peer-reviewed}
}
```

## Licensing

Original contributions follow the companion repository's CC BY-SA 4.0 policy. Third-party materials retain their upstream terms; see [NOTICE.md](NOTICE.md). See the [upstream license inventory](LICENSES/README.md) for source-specific terms and attribution.

**Reproducibility:** see the [verification record](reproduce_models/evidence/RELEASE_CHECKLIST.md) for completed numerical checks, dataset provenance limitations and native reproduction checks.
