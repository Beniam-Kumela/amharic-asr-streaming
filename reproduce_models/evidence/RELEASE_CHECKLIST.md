# Reproducibility and verification record

## Archived results

- Training: selected checkpoint at step 21,500; training configuration and loss history supplied.
- Held-out buffered accuracy: verified on 3,420 recordings (nWER 32.365%, nCER 11.953%); aggregate and verification record retained.
- Figure 3: all eight plotted values reconciled; original plotting coordinates retained. See [context evidence](context_cluster/README.md) for cohort limitations.
- CPU and MLX benchmarks: aggregate results and run evidence retained; the distributed PyTorch and four MLX variants passed local transcription smoke tests.
- Resource links: [source repository](https://github.com/Beniam-Kumela/amharic-asr-streaming) and [model repository](https://huggingface.co/beniam1/amharic-asr-303m-streaming).

## Verification scope and limitations

- Static audit and checksums verify syntax, archived source identities, normalization statistics and training-loss reconstruction; they do not establish independent end-to-end reproduction on another machine.
- Historical WAXAL revision reconstructed as `c5a79482dd2a204fce90f51a349d0c2c81170a4d`; all three original manifest hashes match. See [revision evidence](waxal_revision_recovery.json) and [manifest hashes](dataset_manifest_sha256.json). Captured environment snapshots are not verified historical locks.
- Native parity and reproduction tests must be run on compatible hardware for new reproductions.
- The [upstream license inventory](../../LICENSES/README.md) identifies declared terms; complete redistribution-rights and original-notice review has not been certified.
