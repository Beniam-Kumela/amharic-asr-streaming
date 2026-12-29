# Reproduce figures and tables

From this directory, create `.venv-plot`, install `scripts/requirements-plot.txt`, and run `bash reproduce.sh` (or `PY=/path/to/python bash reproduce.sh`). This uses aggregate data only and writes regenerated figures and CSV tables to `figures/`, ignored by Git. Reference renders from manuscript v4 are in `reference/`; the graphical abstract is in `../assets/`. In the packaging environment, attention, unified training, context and training-loss PNGs regenerated pixel-identically to v4, while TTFT regenerated from matched numerical CSVs but differed from its archived render. Library versions may affect rendering; compare numerical content and appearance rather than PDF metadata or byte hashes.

| Output | Inputs |
|---|---|
| Attention mask and unified training diagram | Architecture schematic recipe |
| Figure 3, context sweep | `data/context_figure3.csv` (original recipe, verified against source measurements) |
| Figure 4, matched TTFT | `data/ttft_cpu.csv`, `data/ttft_mlx.csv` (paired factorial design; original recording identity not independently checked) |
| Figure A1, training losses | `data/unified_training_losses.csv` (1,189 observations; 201-observation centered arithmetic moving average, shortened edges, linear axes) |
| Graphical abstract | Original schematic recipe |
| Adaptation and deployment tables | Held-out and timing CSVs, buffered accuracy summary |

## Figure 3 provenance

Figure 3: the selected checkpoint validation (step 21,500) supplies the four 4 s history points and the offline reference; the original Mac confirmation CSV supplies the three 2 s points. Each reports 400 validation recordings and 1.92856 h. The cached and masked cluster evaluations corroborate the offline and first three 4 s points; their local model path is sanitized. The 2 s records have matching count and duration but the aggregate CSV does not independently establish ordered recording IDs. Offline uses utterance CMVN; streaming uses global CMVN. The original plot rounding is retained to preserve the rendering.

## Buffered baseline

`data/buffered_accuracy.csv` contains the verified 3,420-recording held-out aggregate (nWER 32.365%, nCER 11.953%). The deployment table script validates the test manifest hash and selected streaming configuration. The verification record is in `../reproduce_models/evidence/buffered_heldout_accuracy/verification.json`. Run `bash reproduce.sh` to regenerate the tables; no raw predictions are required.
