# 07_analysis: Model and Pipeline Analysis and Discussion

Code for the Results section of the report (Section 5). Everything here reads the **frozen** outputs of the model
ladder (`05_training/ladder.py`, run on `data/modeling_4C`) and never changes a registered result. Analyses added
here are descriptive unless the ladder already registered them (H1, Gate 2 / H2, H3).

| File | What it does | Report |
|---|---|---|
| `results_analysis.py` | Re-computes the paired MAE comparisons with street-bootstrap 95% intervals and **checks the registered Gate 2 rows against the ladder's `gate2.csv` before writing anything**; ablations against the registered configuration (paired on common segments); a screening view (flag PCI < 55) and band confusion matrices; the rung-4 **validation curve** (training and inner-validation MAE across the ridge penalty grid) and **learning curve** (held-out MAE as each outer training fold is cut to 20-100% of its streets, penalty re-tuned inside each draw). About 30 s on a laptop CPU. | §5.1 (Figure 4), §5.2-5.4; Appendix Tables F3, F4; Figure F2 |
| `results_figures.py` | Draws the Results figures at print size (column width 3.3 in) from the ladder outputs and `tables/`. Colors are fixed per entity (images blue, metadata orange, combined aqua) and every series also has its own marker shape. | Figures 4-6, F1, F2 (map below) |
| `contact_sheets.py` | Error analysis: one sheet per segment for the 20 largest image-model errors, 8 repaired (H3) segments, and 4 well-predicted references, showing up to 6 frames cropped to the road band the model sees. Writes a tagging template. Sheets go to `data/error_analysis/` (git-ignored). | §5.4, Figure 7, Tables G1-G2 |
| `tables/` | CSV outputs of `results_analysis.py` (no coordinates, no imagery). | |
| `figures/` | PNG outputs of `results_figures.py`. `fig4_mil_curve_crop.png` is the MAE panel of `05_training/figures/mil_training_curves.png`. | |

## Report figure map (final report numbering)

The figure files were named before the report's figures were renumbered; this is the mapping.

| Report | File |
|---|---|
| Figure 3 (MIL training curves, five folds) | `05_training/figures/mil_training_curves_5fold.png` (from `05_training/mil_training_demo.ipynb`) |
| Figure 4 (ridge validation curve, learning curve) | `figures/fig5_optimization.png` |
| Figure 5 (MAE by condition band) | `figures/fig7_bands.png` |
| Figure 6 (H3: repaired segments) | `figures/fig8_h3.png` |
| Figure 7 (four road-band examples) | built by `contact_sheets.py --figure` into `data/error_analysis/` (street imagery: not committed) |
| Figure F1 (predicted vs City scatter) | `figures/fig6_scatter.png` |
| Figure F2 (band confusion matrices) | `figures/figF1_confusion.png` |
| (superseded) single-fold MIL curve used in the 6.1 draft | `figures/fig4_mil_curve_crop.png` |

## Run (project root, `pavement` environment)

```bash
python 07_analysis/results_analysis.py     # -> 07_analysis/tables/   (prints CHECK Gate 2 ... PASS first)
python 07_analysis/results_figures.py      # -> 07_analysis/figures/
python 07_analysis/contact_sheets.py       # -> data/error_analysis/sheets/ + tags.csv (not committed)
```

Inputs (all git-ignored, produced by the pipeline and the ladder): `data/modeling_4C/ladder/frozen_mil/`
(`oof_predictions.csv`, `gate2.csv`, `h3_stale_predictions.csv`), `data/modeling_4C/ladder/<ablation>/oof_predictions.csv`,
`data/modeling_4C/trim30/` (`segments.csv`, `frames.csv`, `frame_vectors.npz`, `stale_frames.csv`) and the frames in
`data/frames/`.

## Notes

- Uncertainty: 2,000 bootstrap resamples of whole streets (seed 0), percentile intervals, as in the ladder.
- The learning curve uses 10 random street subsamples per size (seed 0); the validation curve repeats the exact inner
  cross-validation used for tuning (`ladder.tune`), so its minimum is where the ladder chose the penalty.
- Privacy: street imagery and GPS tracks are never committed. Contact sheets show only the road band in front of the car
  (no burned-in GPS overlay) and stay under `data/`.
