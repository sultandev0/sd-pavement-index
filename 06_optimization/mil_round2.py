# 06_optimization/mil_round2.py
# MIL round 2 (EXPLORATORY): extends the attention-MIL hyperparameter grid past the edge that the inner
# cross-validation kept choosing in the registered ladder run (dropout 0.5 in 7 of 10 outer folds, 200 epochs in
# 7 of 10; 05_training/logs/mil_choices.csv). Course section: Model Optimization.
#
# REGISTERED 2026-12-04 (Day 8), before any round-2 result. This file is committed before the run.
#  R1 Same everything as the registered rung 5, except the grid: data/modeling_4C/trim30 (173 primary segments,
#     64 streets), the same outer and inner folds (ladder.folds; checked against the fold columns saved by the
#     registered run), the same network and training code (05_training/mil.py through ladder.fit_mil), seed 0, CPU,
#     Adam lr 1e-3, batch 16, hidden 128, attention 64, MSE on PCI/100; inner folds 5 (street) and one training
#     area held out at a time (area).
#  R2 Grid: dropout {0.5, 0.6, 0.7} x weight decay {1e-3, 1e-2} x epochs {100, 200, 300, 400}; the epochs are read
#     at checkpoints of one 400-epoch run per setting and inner fold, as in round 1. Selection rule unchanged: the
#     lowest MAE pooled over the inner folds, first minimum in grid order on ties.
#  R3 Bench rule: time one 400-epoch run; if the estimated total (each run scaled by its number of training bags)
#     exceeds 60 min, run leave-street-out only.
#  R4 Status: EXPLORATORY. The registered rung 5 (MIL 14.1 / 16.9), Gate 2 (H2), H1 and H3 stay exactly as they are
#     whatever round 2 shows; round 2 never replaces rung 5 in the main results table.
#  R5 Reporting rule: round-2 out-of-fold MAE per scheme and paired MAE differences (street bootstrap, 2,000
#     resamples, seed 0) against round 1 (rung 5), the image ridge (rung 4) and metadata boosting (rung 2b).
#     "Round 2 improves on round 1" only if the 95% CI of (round 2 - round 1) lies entirely below 0; otherwise
#     "no clear change". Also reported: the settings chosen per fold and whether the inner CV again chose an edge of
#     the new grid (dropout 0.7 or 400 epochs).
#  CHECK before any output is trusted: in every fold where the round-1 choice lies inside the round-2 grid
#     (dropout 0.5, weight decay 1e-3 or 1e-2, 100 or 200 epochs), round 2 must reproduce that fold's round-1 inner
#     MAE (to 0.002; both are rounded to 3 decimals). A checkpoint of a longer run equals a shorter run (ladder
#     selftest 6), so this proves the same data, folds and training code.
#
# Usage (project root, pavement env active):
#   python 06_optimization/mil_round2.py --selftest   # synthetic data, real torch: same loop as ladder.cv_mil
#   python 06_optimization/mil_round2.py --bench      # one 400-epoch run -> time estimate -> schemes (rule R3)
#   python 06_optimization/mil_round2.py --run        # the round-2 run (about 45-60 min on CPU, estimate)
# Writes 06_optimization/logs/ (committed; no coordinates): mil_round2_choices.csv, mil_round2_inner_mae.csv,
#   mil_round2_summary.csv; and data/modeling_4C/ladder/mil_round2/ (git-ignored): bench.json, oof_predictions.csv

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(ROOT / "05_training"))
import ladder                          # noqa: E402  data, folds, fit_mil, metrics, bootstrap: the registered code, unchanged

DATA = ROOT / "data/modeling_4C/trim30"
R1_DIR = ROOT / "data/modeling_4C/ladder/frozen_mil"           # the registered run (round 1)
OUT = ROOT / "data/modeling_4C/ladder/mil_round2"              # git-ignored: per-segment predictions, bench
LOGS = HERE / "logs"                                           # committed: choices, inner-MAE grid, summary
GRID = [(dr, wd) for dr in (0.5, 0.6, 0.7) for wd in (1e-3, 1e-2)]     # R2
EPOCHS = (100, 200, 300, 400)                                          # R2
INNER_STREET = 5                                                       # R1 (as bench.json in round 1)
LIMIT_MIN = 60                                                         # R3
N_SEG, N_STREETS = 173, 64                                             # the frozen analysis set
COMPARE = {"round 1 (rung 5)": ladder.R5, "images (rung 4)": ladder.R4, "metadata boosting (rung 2b)": ladder.R2B}


def stop(msg):
    sys.exit(f"STOP: {msg}")


# ------------------------------------------------------------------------------------------- data
def load_checked():
    """the frozen analysis set, refused if it is not the 173 / 64 set the registered run used"""
    if not (DATA / "segments.csv").exists():
        stop(f"missing {DATA.relative_to(ROOT)}/segments.csv")
    d = ladder.load(DATA)
    n, s = len(d["y"]), len(np.unique(d["streets"]))
    if (n, s) != (N_SEG, N_STREETS):
        stop(f"expected {N_SEG} segments on {N_STREETS} streets, found {n} on {s}")
    return d


def round1(d):
    """round-1 out-of-fold predictions (aligned to d's segment order) and its per-fold MIL choices"""
    for f in ("oof_predictions.csv", "mil_choices.csv"):
        if not (R1_DIR / f).exists():
            stop(f"missing {(R1_DIR / f).relative_to(ROOT)} (the registered run's output)")
    oof = pd.read_csv(R1_DIR / "oof_predictions.csv").set_index("seg_key")
    missing = set(d["keys"]) - set(oof.index)
    if missing:
        stop(f"{len(missing)} segments are missing from the round-1 predictions")
    return oof.loc[d["keys"]], pd.read_csv(R1_DIR / "mil_choices.csv")


# ------------------------------------------------------------------------------------- nested CV
def cv_all(d, scheme, grid=GRID, ckpts=EPOCHS, k_street=INNER_STREET, log=True):
    """ladder.cv_mil's loop, line for line, but it also keeps the inner MAE of EVERY setting (the MIL validation
    grid). Returns out-of-fold predictions (PCI 0-100), the outer fold of each segment, the choices, the inner grid."""
    groups, outer, k_in = ladder.folds(d, scheme)
    if scheme == "street":
        k_in = k_street
    y, bags = d["y"], d["bags"]
    oof, fold = np.full(len(y), np.nan), np.full(len(y), -1)
    chosen, inner, t0 = [], [], time.time()
    for f, (tr, te) in enumerate(outer):
        fold[te] = f
        k = min(k_in, len(np.unique(groups[tr])))
        err = {(dr, wd, e): [] for dr, wd in grid for e in ckpts}
        for itr, iva in GroupKFold(n_splits=k).split(np.zeros(len(tr)), groups=groups[tr]):
            tb, vb = [bags[tr[i]] for i in itr], [bags[tr[i]] for i in iva]
            for dr, wd in grid:
                pr = ladder.fit_mil(tb, vb, dr, wd, ckpts)       # one run, predictions at every checkpoint
                for e in ckpts:
                    err[(dr, wd, e)].append(np.abs(pr[e] - y[tr[iva]]))
        mae = {key: float(np.concatenate(v).mean()) for key, v in err.items()}
        dr, wd, e = best = min(mae, key=mae.get)                  # first minimum in grid order (as ladder.cv_mil)
        oof[te] = ladder.fit_mil([bags[i] for i in tr], [bags[i] for i in te], dr, wd, (e,))[e]
        chosen.append(dict(scheme=scheme, fold=f, dropout=dr, weight_decay=wd, epochs=e,
                           inner_MAE=round(mae[best], 3), inner_folds=k, test_segments=len(te)))
        inner += [dict(scheme=scheme, fold=f, dropout=a, weight_decay=b, epochs=c, inner_MAE=round(m, 3))
                  for (a, b, c), m in mae.items()]
        if log:
            print(f"   round 2 | {scheme} fold {f + 1}/{len(outer)}: dropout {dr}, weight decay {wd:g}, {e} epochs "
                  f"(inner MAE {mae[best]:.2f}, {k} inner folds) | {(time.time() - t0) / 60:.1f} min", flush=True)
    return oof, fold, chosen, inner


def check_round1(scheme, inner, r1_choices):
    """CHECK: where round 1's choice lies inside the round-2 grid, round 2 must reproduce its inner MAE.
    Returns (number checked, number passed, printable lines)."""
    look = {(r["fold"], r["dropout"], r["weight_decay"], r["epochs"]): r["inner_MAE"]
            for r in inner if r["scheme"] == scheme}
    n = ok = 0
    lines = []
    for r in r1_choices[r1_choices["scheme"] == scheme].itertuples(index=False):
        key = (int(r.fold), float(r.dropout), float(r.weight_decay), int(r.epochs))
        if key not in look:
            continue
        n += 1
        good = abs(look[key] - float(r.inner_MAE)) < 0.002
        ok += good
        lines.append(f"     fold {key[0] + 1}: dropout {key[1]}, weight decay {key[2]:g}, {key[3]} epochs -> round 1 "
                     f"{r.inner_MAE:.3f} vs round 2 {look[key]:.3f} {'ok' if good else 'DIFFERENT'}")
    return n, ok, lines


# -------------------------------------------------------------------------------------- summary
def summarize(d, scheme, oof2, ref):
    """R5: metrics of round 2 next to round 1, rung 4 and rung 2b, and paired differences with street-bootstrap CIs.
    ref maps the COMPARE labels to out-of-fold prediction arrays aligned with d."""
    y, bands, streets = d["y"], d["bands"], d["streets"]
    rows = [dict(scheme=scheme, model="MIL round 2 (exploratory)", **ladder.metrics(y, oof2, bands))]
    rows += [dict(scheme=scheme, model=lab, **ladder.metrics(y, p, bands)) for lab, p in ref.items()]
    err2 = np.abs(oof2 - y)
    for lab, p in ref.items():
        dif, lo, hi = ladder.boot_diff(err2, np.abs(p - y), streets)
        if lab == "round 1 (rung 5)":
            word = "round 2 improves on round 1" if hi < 0 else "no clear change"
        else:
            word = "round 2 better" if hi < 0 else ("round 2 worse" if lo > 0 else "comparable")
        rows.append(dict(scheme=scheme, model=f"difference: round 2 - {lab}", MAE=dif, ci_low=lo, ci_high=hi,
                         verdict=word))
    return pd.DataFrame(rows)


def show(tab, chosen):
    s = tab["scheme"].iloc[0]
    print(f"\n=== MIL round 2 (EXPLORATORY) | {'leave-street-out' if s == 'street' else 'leave-area-out'}")
    m = tab[tab["ci_low"].isna()] if "ci_low" in tab else tab
    for r in m.itertuples(index=False):
        print(f"  {r.model:30s} MAE {r.MAE:6.2f} | RMSE {r.RMSE:6.2f} | Spearman {r.Spearman:5.2f} | "
              f"within one band {r.within_one_band:4.2f}")
    for r in tab[tab["model"].str.startswith("difference")].itertuples(index=False):
        print(f"  {r.model:48s} {r.MAE:+6.2f} (95% CI {r.ci_low:+.2f} to {r.ci_high:+.2f}) -> {r.verdict}")
    edge_d = sum(c["dropout"] == max(dr for dr, _ in GRID) for c in chosen)
    edge_e = sum(c["epochs"] == max(EPOCHS) for c in chosen)
    print(f"  chosen per fold: " + ", ".join(f"do{c['dropout']}/wd{c['weight_decay']:g}/{c['epochs']}ep" for c in chosen))
    print(f"  grid edge: dropout {max(dr for dr, _ in GRID)} in {edge_d}/{len(chosen)} folds, "
          f"{max(EPOCHS)} epochs in {edge_e}/{len(chosen)} folds")


# ------------------------------------------------------------------------------------- run modes
def run_sizes(d, schemes):
    """number of training bags in every run of the round-2 run (inner runs per setting + one refit per outer fold)"""
    sizes = []
    for scheme in schemes:
        groups, outer, k_in = ladder.folds(d, scheme)
        k_in = INNER_STREET if scheme == "street" else k_in
        for tr, _ in outer:
            k = min(k_in, len(np.unique(groups[tr])))
            for itr, _ in GroupKFold(n_splits=k).split(np.zeros(len(tr)), groups=groups[tr]):
                sizes += [len(itr)] * len(GRID)
            sizes.append(len(tr))                                 # refit: at most 400 epochs (upper bound)
    return sizes


def bench():
    """R3: time one 400-epoch run, estimate the total, decide the schemes"""
    d = load_checked()
    groups, outer, _ = ladder.folds(d, "street")
    tr = outer[0][0]
    itr, _ = next(GroupKFold(n_splits=INNER_STREET).split(np.zeros(len(tr)), groups=groups[tr]))
    tb = [d["bags"][tr[i]] for i in itr]
    t = time.time()
    ladder.fit_mil(tb, tb[:5], 0.5, 1e-3, (max(EPOCHS),), "cpu")
    secs = time.time() - t
    per_bag = secs / len(tb)
    est = {s: sum(run_sizes(d, [s])) * per_bag / 60 for s in ("street", "area")}
    total = est["street"] + est["area"]
    schemes = ["street", "area"] if total <= LIMIT_MIN else ["street"]
    print(f"BENCH: one {max(EPOCHS)}-epoch MIL run on {len(tb)} bags: {secs:.1f} s on CPU")
    print(f"estimate: leave-street-out {est['street']:.0f} min + leave-area-out {est['area']:.0f} min = {total:.0f} min "
          f"({len(run_sizes(d, ['street', 'area']))} runs)")
    print(f"rule R3 (registered): > {LIMIT_MIN} min -> leave-street-out only | decision: {' + '.join(schemes)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), bags=len(tb),
                                                    cpu_s=round(secs, 2), estimate_min=round(total, 1),
                                                    schemes=schemes), indent=1))
    print(f"saved: {(OUT / 'bench.json').relative_to(ROOT)}")


def run():
    bj = OUT / "bench.json"
    if not bj.exists():
        stop("run --bench first (it applies the registered rule R3)")
    schemes = json.loads(bj.read_text())["schemes"]
    d = load_checked()
    r1_oof, r1_choices = round1(d)
    print(f"MIL ROUND 2 (EXPLORATORY) | mil_round2.py {ladder.sha(__file__)[:12]} | ladder.py "
          f"{ladder.sha(ROOT / '05_training/ladder.py')[:12]} | {len(d['y'])} segments, {len(np.unique(d['streets']))} "
          f"streets | schemes: {', '.join(schemes)}")
    print(f"grid: dropout {sorted({dr for dr, _ in GRID})} x weight decay {sorted({wd for _, wd in GRID})} x epochs "
          f"{list(EPOCHS)} | started {time.strftime('%H:%M')}", flush=True)
    out = d["seg"][["seg_key", "rd20full", "pci23", "pci23_d"]].copy()
    choices, inner, tabs, checks = [], [], [], []
    for scheme in schemes:
        _, outer, _ = ladder.folds(d, scheme)
        fold_now = np.full(len(d["y"]), -1)
        for f, (_, te) in enumerate(outer):
            fold_now[te] = f
        if not np.array_equal(fold_now, r1_oof[f"fold_{scheme}"].to_numpy()):
            stop(f"{scheme}: the outer folds differ from the registered run's")
        oof2, fold, ch, inn = cv_all(d, scheme)
        choices += ch
        inner += inn
        out[f"fold_{scheme}"] = fold
        out[f"{scheme} | MIL round 2"] = oof2
        n, ok, lines = check_round1(scheme, inn, r1_choices)
        checks.append((scheme, n, ok, lines))
        ref = {lab: r1_oof[f"{scheme} | {col}"].to_numpy(float) for lab, col in COMPARE.items()}
        tabs.append((summarize(d, scheme, oof2, ref), ch))
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "oof_predictions.csv", index=False)
    pd.DataFrame(choices).to_csv(LOGS / "mil_round2_choices.csv", index=False)
    pd.DataFrame(inner).to_csv(LOGS / "mil_round2_inner_mae.csv", index=False)
    print("\nCHECK (registered): round 2 reproduces round 1's inner MAE wherever round 1's choice is in the new grid")
    good = True
    for scheme, n, ok, lines in checks:
        print(f"   {scheme}: {ok}/{n} reproduced")
        print("\n".join(lines))
        good &= n > 0 and ok == n
    if not good:
        stop("CHECK FAILED: round 2 does not reproduce round 1 -> no summary written; paste this output")
    print("CHECK PASS")
    pd.concat([t for t, _ in tabs]).to_csv(LOGS / "mil_round2_summary.csv", index=False)
    for t, ch in tabs:
        show(t, ch)
    print(f"\nfinished {time.strftime('%H:%M')} | saved: {(LOGS / 'mil_round2_summary.csv').relative_to(ROOT)}, "
          f"mil_round2_choices.csv, mil_round2_inner_mae.csv; {(OUT / 'oof_predictions.csv').relative_to(ROOT)}")
    print("EXPLORATORY: the registered rung 5 (14.1 / 16.9), Gate 2, H1 and H3 are unchanged (R4).")


# ------------------------------------------------------------------------------------- selftest
def selftest():
    """real torch on synthetic bags: (1) this loop = ladder.cv_mil exactly, (2) the round-1 check passes when the
    grids overlap, (3) the network learns, (4) the summary and its verdicts work"""
    import torch  # noqa: F401  (fails here, on purpose, if torch is missing)
    ok = {}
    d = ladder.synthetic(True)
    g, outer, _ = ladder.folds(d, "street")
    grid1, ck1 = [(0.25, 1e-4), (0.5, 1e-3)], (25, 50)
    grid2, ck2 = grid1 + [(0.7, 1e-2)], (25, 50, 75)          # contains every round-1 choice
    print("=== 1) this loop vs ladder.cv_mil (same grid, same folds, 2 inner folds)")
    oof_l, rec_l = ladder.cv_mil(d, g, outer, 2, grid=grid1, ckpts=ck1, log=False)
    oof_m, _, ch_m, _ = cv_all(d, "street", grid=grid1, ckpts=ck1, k_street=2, log=False)
    diff = float(np.abs(oof_l - oof_m).max())
    same = [(r["dropout"], r["weight_decay"], r["epochs"]) for r in rec_l] == \
           [(c["dropout"], c["weight_decay"], c["epochs"]) for c in ch_m]
    ok["same_as_ladder"] = diff < 1e-6 and same
    print(f"   max difference in predictions {diff:.1e} (want < 1e-6) | same choices: {same}")
    print("=== 2) round-1 check: a longer grid that contains round 1's choices must reproduce their inner MAE")
    r1 = pd.DataFrame([dict(scheme="street", **r) for r in rec_l])
    _, _, _, inn2 = cv_all(d, "street", grid=grid2, ckpts=ck2, k_street=2, log=False)
    n, good, lines = check_round1("street", inn2, r1)
    print("\n".join(lines))
    ok["check_round1"] = n == len(rec_l) and good == n
    print(f"   {good}/{n} reproduced")
    print("=== 3) it learns: nested MIL beats the mean predictor")
    m0 = float(np.abs(d["y"] - d["y"].mean()).mean())
    m_mil = float(np.abs(oof_m - d["y"]).mean())
    ok["learns"] = m_mil < 0.9 * m0
    print(f"   MIL MAE {m_mil:.2f} vs mean {m0:.2f} (want < 90%)")
    print("=== 4) summary: identical predictions -> no clear change; 5 points better -> improves")
    ref = {"round 1 (rung 5)": oof_m, "images (rung 4)": oof_m, "metadata boosting (rung 2b)": oof_m}
    t_same = summarize(d, "street", oof_m, ref)
    better = oof_m + np.sign(d["y"] - oof_m) * np.minimum(5, np.abs(d["y"] - oof_m))
    t_better = summarize(d, "street", better, ref)
    v_same = t_same.loc[t_same["model"] == "difference: round 2 - round 1 (rung 5)", "verdict"].item()
    v_better = t_better.loc[t_better["model"] == "difference: round 2 - round 1 (rung 5)", "verdict"].item()
    ok["summary"] = v_same == "no clear change" and v_better == "round 2 improves on round 1"
    print(f"   identical -> {v_same} | 5 points better -> {v_better}")
    good_all = all(ok.values())
    print(f"\nSELFTEST {'OK' if good_all else 'FAILED'}: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in ok.items()))
    if not good_all:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MIL round 2 (exploratory): extended grid, same nested CV as rung 5")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.bench:
        bench()
    else:
        run()
