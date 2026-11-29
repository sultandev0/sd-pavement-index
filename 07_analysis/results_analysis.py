# 07_analysis/results_analysis.py
# Model/pipeline analysis for the Results section (Module 6). Reads the frozen ladder outputs and the analysis tables;
# never changes a registered result. Everything here is DESCRIPTIVE unless the frozen ladder already registered it.
#   1. paired comparisons (MAE differences with street-bootstrap CIs) recomputed from the saved out-of-fold predictions
#   2. ablations vs the frozen configuration (rung 4), paired on common segments
#   3. rung-4 validation curve: training and inner-CV MAE across the ridge penalty grid (the quantity used for tuning)
#   4. rung-4 learning curve: held-out MAE vs the number of training streets (nested alpha), leave-street-out folds
#   5. screening view: flag "Poor or worse" (PCI < 55) from out-of-fold predictions; band confusion matrix
# Usage (project root, pavement env):
#   python 07_analysis/results_analysis.py      # reads data/modeling_4C (frozen ladder outputs + trim30 tables),
#                                               # writes 07_analysis/tables/ (~1 min on CPU)
#   python 07_analysis/results_analysis.py --data <flat folder> --out <dir>   # same, from a folder of copies named
#       oof_predictions.csv, oof_<ablation>.csv, gate2.csv, segments_trim30.csv, frames_trim30.csv, frame_vectors_trim30.npz
# Before writing anything it re-computes the registered Gate 2 rows and checks them against the ladder's gate2.csv.

import argparse, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", category=LinAlgWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_training"))
import v6_v7 as v6          # noqa: E402  (features, ridge pipeline, alpha grid: exactly as registered)
import ladder as L          # noqa: E402  (tune, folds, boot_diff, band edges)

R1, R2A, R2B, R3, R4, R5 = "1 mean predictor", L.R2A, L.R2B, L.R3, L.R4, L.R5
COMB = L.COMB
ABLATIONS = {"trim15": "End trim 15 m", "trim37": "End trim 37 m", "vec_cls": "CLS token only",
             "vec_patch_mean": "Patch mean only", "pool_mean": "Mean-only pooling"}
SEED = 0


def col(scheme, model):
    return f"{scheme} | {model}"


def paired(oof, a, b, scheme):
    y = oof["pci23"].to_numpy()
    ea, eb = np.abs(oof[col(scheme, a)].to_numpy() - y), np.abs(oof[col(scheme, b)].to_numpy() - y)
    dif, lo, hi = L.boot_diff(ea, eb, oof["rd20full"].to_numpy())
    return dict(scheme=scheme, a=a, b=b, MAE_a=ea.mean(), MAE_b=eb.mean(), diff=dif, lo=lo, hi=hi)


def comparisons(oof):
    pairs = [(R4, R2B, "Gate 2 (registered)"), (R5, R2B, "context"), (R4, R1, "H1"), (R4, R3, "not a light meter"),
             (R5, R4, "MIL vs linear probe"), (COMB, R2B, "exploratory"), (R2B, R2A, "metadata models")]
    rows = [dict(role=role, **paired(oof, a, b, s)) for a, b, role in pairs for s in ("street", "area")]
    return pd.DataFrame(rows)


def locate(data):
    """file paths: the repository layout (data/modeling_4C) by default, or a flat folder of renamed copies"""
    if data is None:
        b = v6.ROOT / "data/modeling_4C"
        return dict(oof=b / "ladder/frozen_mil/oof_predictions.csv", gate2=b / "ladder/frozen_mil/gate2.csv",
                    abl=lambda t: b / f"ladder/{t}/oof_predictions.csv", segments=b / "trim30/segments.csv",
                    frames=b / "trim30/frames.csv", npz=b / "trim30/frame_vectors.npz")
    d = Path(data)
    return dict(oof=d / "oof_predictions.csv", gate2=d / "gate2.csv", abl=lambda t: d / f"oof_{t}.csv",
                segments=d / "segments_trim30.csv", frames=d / "frames_trim30.csv", npz=d / "frame_vectors_trim30.npz")


def check_gate2(comp, gate2_file):
    """the recomputed Gate 2 rows must equal the ladder's saved gate2.csv (proof against a known answer)"""
    g = pd.read_csv(gate2_file)
    g = g[g["role"] == "GATE 2"].set_index("scheme")
    c = comp[comp["role"] == "Gate 2 (registered)"].set_index("scheme")
    worst = max(float(np.abs(c.loc[s, k] - g.loc[s, v])) for s in ("street", "area")
                for k, v in (("diff", "difference"), ("lo", "ci_low"), ("hi", "ci_high")))
    print(f"CHECK Gate 2 vs gate2.csv: max |difference| {worst:.1e} -> {'PASS' if worst < 1e-9 else 'FAIL'}")
    if worst >= 1e-9:
        sys.exit("STOP: the recomputed Gate 2 does not match the frozen ladder output")


def ablations(oof, paths):
    rows = []
    for tag, label in ABLATIONS.items():
        ab = pd.read_csv(paths["abl"](tag))
        m = oof.merge(ab, on="seg_key", suffixes=("", "_ab"))
        for s in ("street", "area"):
            y = m["pci23"].to_numpy()
            e_ab = np.abs(m[col(s, R4) + "_ab"].to_numpy() - y)
            e_fr = np.abs(m[col(s, R4)].to_numpy() - y)
            dif, lo, hi = L.boot_diff(e_ab, e_fr, m["rd20full"].to_numpy())
            yb = ab["pci23"].to_numpy()
            g_ab = L.boot_diff(np.abs(ab[col(s, R4)].to_numpy() - yb), np.abs(ab[col(s, R2B)].to_numpy() - yb),
                               ab["rd20full"].to_numpy())
            rows.append(dict(variant=label, tag=tag, scheme=s, n=len(ab), n_common=len(m),
                             MAE4_variant=np.abs(ab[col(s, R4)] - yb).mean(), MAE4_frozen_common=e_fr.mean(),
                             MAE4_variant_common=e_ab.mean(), diff_vs_frozen=dif, lo=lo, hi=hi,
                             gate2_style_diff=g_ab[0], gate2_lo=g_ab[1], gate2_hi=g_ab[2]))
    return pd.DataFrame(rows)


def load_features(paths):
    fr = pd.read_csv(paths["frames"], index_col="row")
    vec = v6.vectors(np.load(paths["npz"]), "concat_cls_patchmean")
    segs = pd.read_csv(paths["segments"])
    seg = segs[segs["set_primary"]].reset_index(drop=True)
    keys = seg["seg_key"].tolist()
    return seg, v6.pooled(fr, vec, keys), seg["pci23"].to_numpy(float), seg["rd20full"].to_numpy(), \
        int(fr["seg_key"].isin(keys).sum())


def inner_curve(X, y, g, k):
    """for each alpha: inner-CV validation MAE (pooled, as in tune) and mean training MAE over the inner fits"""
    val, trn = [], []
    for a in v6.ALPHAS:
        ev, et = [], []
        for tr, va in GroupKFold(n_splits=min(k, len(np.unique(g)))).split(X, y, g):
            m = v6.ridge_pipe(a).fit(X[tr], y[tr])
            ev.append(np.abs(np.clip(m.predict(X[va]), 0, 100) - y[va]))
            et.append(np.abs(np.clip(m.predict(X[tr]), 0, 100) - y[tr]).mean())
        val.append(np.concatenate(ev).mean()); trn.append(np.mean(et))
    return np.array(val), np.array(trn)


def validation_curve(X, y, streets):
    d = dict(streets=streets, y=y, areas=streets)
    g, outer, k_in = L.folds(d, "street")
    rows = []
    for f, (tr, te) in enumerate(outer):
        val, trn = inner_curve(X[tr], y[tr], g[tr], k_in)
        for a, v, t in zip(v6.ALPHAS, val, trn):
            rows.append(dict(fold=f, alpha=a, inner_val_MAE=v, train_MAE=t, chosen=bool(a == v6.ALPHAS[np.argmin(val)])))
    return pd.DataFrame(rows)


def learning_curve(X, y, streets, fracs=(0.2, 0.4, 0.6, 0.8, 1.0), reps=10):
    d = dict(streets=streets, y=y, areas=streets)
    g, outer, k_in = L.folds(d, "street")
    rng = np.random.default_rng(SEED)
    rows = []
    for f, (tr, te) in enumerate(outer):
        st = np.unique(g[tr])
        for frac in fracs:
            for r in range(1 if frac == 1.0 else reps):
                keep = st if frac == 1.0 else rng.choice(st, size=max(3, int(round(frac * len(st)))), replace=False)
                sub = tr[np.isin(g[tr], keep)]
                a = L.tune(v6.ridge_pipe, v6.ALPHAS, X[sub], y[sub], g[sub], k_in)
                m = v6.ridge_pipe(a).fit(X[sub], y[sub])
                rows.append(dict(fold=f, frac=frac, rep=r, n_streets=len(keep), n_segments=len(sub), alpha=a,
                                 test_MAE=np.abs(np.clip(m.predict(X[te]), 0, 100) - y[te]).mean(),
                                 train_MAE=np.abs(np.clip(m.predict(X[sub]), 0, 100) - y[sub]).mean(),
                                 mean_pred_MAE=np.abs(y[sub].mean() - y[te]).mean()))
    return pd.DataFrame(rows)


def band_index(p):
    """0 = Failed ... 6 = Good, City edges 10/25/40/55/70/85 (left-inclusive), as in ladder.metrics"""
    return np.searchsorted(L.EDGES, p, side="right")


def screening(oof, threshold=55.0):
    y = oof["pci23"].to_numpy()
    rows = []
    for s in ("street", "area"):
        for m in (R2B, R4, R5, COMB):
            p = oof[col(s, m)].to_numpy()
            t, f = y < threshold, p < threshold
            tp, fp, fn, tn = int((t & f).sum()), int((~t & f).sum()), int((t & ~f).sum()), int((~t & ~f).sum())
            rows.append(dict(scheme=s, model=m, TP=tp, FP=fp, FN=fn, TN=tn, recall=tp / (tp + fn),
                             precision=tp / (tp + fp), exact_band=float(np.mean(band_index(p) == band_index(y))),
                             within_one_band=float(np.mean(np.abs(band_index(p) - band_index(y)) <= 1))))
    return pd.DataFrame(rows)


def confusion(oof, scheme, model):
    y, p = oof["pci23"].to_numpy(), oof[col(scheme, model)].to_numpy()
    cm = np.zeros((7, 7), int)
    for a, b in zip(band_index(y), band_index(p)):
        cm[a, b] += 1
    return cm                                                   # rows = City band, cols = predicted band (0 = Failed)


def main():
    ap = argparse.ArgumentParser(description="Results-section analysis (descriptive; reads the frozen ladder outputs)")
    ap.add_argument("--data", help="flat folder of copies (default: the repository's data/modeling_4C)")
    ap.add_argument("--out", help="output folder (default: 07_analysis/tables)")
    a = ap.parse_args()
    paths = locate(a.data)
    out = Path(a.out) if a.out else HERE / "tables"
    out.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(paths["oof"])
    comp = comparisons(oof)
    check_gate2(comp, paths["gate2"])
    comp.to_csv(out / "paired_comparisons.csv", index=False)
    abl = ablations(oof, paths); abl.to_csv(out / "ablations_paired.csv", index=False)
    scr = screening(oof); scr.to_csv(out / "screening.csv", index=False)
    for s, m in (("street", R4), ("street", R2B)):
        np.savetxt(out / f"confusion_{s}_{m.split()[0]}.csv", confusion(oof, s, m), fmt="%d", delimiter=",")
    seg, X, y, streets, n_frames = load_features(paths)
    print(f"data: {len(y)} primary segments, {len(np.unique(streets))} streets, {n_frames} frames in the bags")
    vc = validation_curve(X, y, streets); vc.to_csv(out / "validation_curve_rung4.csv", index=False)
    lc = learning_curve(X, y, streets); lc.to_csv(out / "learning_curve_rung4.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPAIRED COMPARISONS (A - B, MAE; 95% street-bootstrap CI)"); print(comp.round(2).to_string(index=False))
    print("\nABLATIONS vs registered (rung 4)"); print(abl[["variant", "scheme", "n_common", "diff_vs_frozen", "lo", "hi"]].round(2).to_string(index=False))
    print("\nSCREENING (PCI < 55)"); print(scr.round(3).to_string(index=False))
    print("\nVALIDATION CURVE (mean over outer street folds)")
    print(vc.groupby("alpha")[["inner_val_MAE", "train_MAE"]].mean().round(2).to_string())
    print("\nLEARNING CURVE"); print(lc.groupby("frac")[["n_segments", "test_MAE", "train_MAE"]].mean().round(2).to_string())
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
