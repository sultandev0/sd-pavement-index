# 06_optimization: model optimization

Course section: **Model Optimization**. The hyperparameter search runs inside the nested cross-validation in
`05_training/ladder.py`, so it lives with the training code instead of in a separate script. For every outer fold,
each setting is scored by an inner cross-validation on that fold's training data only, grouped the same way as the
outer split (by street, or by planning area). The setting with the lowest pooled inner mean absolute error is refit
on the whole training fold and then predicts the held-out fold.

| Model | Searched in the inner cross-validation | Fixed | In the code |
|---|---|---|---|
| Ridge: metadata (2a), hand-crafted (3), DINOv2 (4) | alpha: 15 log-spaced values from 10^-2 to 10^5 | standardization; median imputation (metadata) | `v6_v7.ALPHAS`, `ladder.tune` |
| Gradient boosting: metadata (2b) | max depth {2, 3} × learning rate {0.03, 0.1} × iterations {100, 300} | min samples per leaf 10, squared-error loss | `ladder.HGB_GRID` |
| Attention-MIL (5) | dropout {0.25, 0.5} × weight decay {1e-4, 1e-3, 1e-2} × epochs {50, 100, 200} | hidden 128, attention 64, Adam lr 1e-3, batch 16, MSE loss, seed 0, CPU | `ladder.MIL_GRID`, `ladder.MIL_EPOCHS`, `ladder.cv_mil` |

The MIL epochs are read at checkpoints of one 200-epoch run per setting and inner fold, so the 50- and 100-epoch
models cost nothing extra (`mil.train`'s `on_epoch` hook).

**Ablations** (robustness checks of the representation, not used to choose the model): end trim 15 / 30 / 37 m;
CLS, patch-mean, or concatenated frame vector; mean-only vs mean + standard deviation pooling
(`ladder.py --trim`, `--vector`, `--pooling`). Attention pooling is the MIL rung itself.

**Where the choices are recorded:** `05_training/logs/mil_choices.csv` (MIL, every outer fold) and the
"chosen (outer folds)" column in `05_training/logs/ladder_run_frozen_mil.txt` (ridge alphas and boosting settings).

## MIL round 2 (exploratory): `mil_round2.py`

**Why.** In the registered run, the inner cross-validation chose the largest dropout (0.5) and the longest training
(200 epochs) in 7 of 10 outer folds each (`05_training/logs/mil_choices.csv`), so a better setting might have sat
past the edge of the grid.

**What.** The same nested cross-validation as rung 5 (same folds, seed, network and training code, called from
`ladder.py`), with the grid moved outward: dropout {0.5, 0.6, 0.7} × weight decay {1e-3, 1e-2} × epochs
{100, 200, 300, 400}. The file header is the registration (pushed in commit `d43e4d7` before the run): design,
time rule, verdict rule, and the statement that no registered result depends on it. Before writing any summary the
script proves it reproduces round 1: wherever round 1's choice lies inside the new grid, round 2's inner MAE for that
setting must match exactly (2 of 2 street folds and 3 of 3 area folds matched).

**Result** (out-of-fold MAE in PCI points; 95% street-bootstrap intervals; 280 training runs, 49 minutes on CPU):

| | Unseen streets | Unseen planning areas |
|---|---|---|
| Round 1 (registered rung 5) | 14.13 | 16.91 |
| Round 2 (exploratory) | 13.58 | 17.33 |
| Round 2 − round 1 | −0.55 [−1.56, +0.56] | +0.42 [−0.97, +1.84] |
| Verdict (registered rule: improves only if the interval lies below 0) | no clear change | no clear change |
| Round 2 − images (rung 4) | +0.36 [−1.44, +2.39] | +1.66 [−0.07, +3.46] |
| Round 2 − metadata boosting (rung 2b) | +2.10 [−0.75, +4.70] | +2.90 [−0.21, +5.85] |

The choices moved outward again (dropout 0.7 in 4 of 10 folds, 400 epochs in 7 of 10), but the out-of-fold error did
not move: slightly lower on unseen streets, slightly higher on unseen areas, neither distinguishable from zero. With
the five-fold training curves in `05_training/mil_training_demo.ipynb` (held-out error flat past 200 epochs) and the
image model's learning curve (`07_analysis/`), this points to the number of labeled streets, not the regularization
of the network, as the limit. The registered results (rung 5 = round 1, Gate 2, H1, H3) are unchanged.

| File | What it is |
|---|---|
| `mil_round2.py` | The registered round-2 run: `--selftest` (synthetic bags, real torch; proves the loop equals `ladder.cv_mil`), `--bench` (time rule), `--run` |
| `logs/mil_round2_run.txt` | Console output of the run, including the reproduction check |
| `logs/mil_round2_summary.csv` | Out-of-fold metrics of round 2 next to rounds 1, 4 and 2b, and the paired differences with intervals |
| `logs/mil_round2_choices.csv` | The setting chosen in every outer fold |
| `logs/mil_round2_inner_mae.csv` | The inner-validation MAE of every setting in every outer fold (240 rows): the network's full validation grid |

