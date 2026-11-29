# 07_analysis/results_figures.py
# Report figures for the Results section, drawn at their printed size (column width 3.3 in, appendix 6.5 in).
# Inputs: the frozen ladder outputs (oof_predictions.csv, h3_stale_predictions.csv) and the tables written by
# 07_analysis/results_analysis.py (validation_curve_rung4.csv, learning_curve_rung4.csv, confusion_*.csv).
# Colors: validated categorical slots 1-3 (blue, orange, aqua), fixed per entity in every figure:
#   images (rung 4) / training data = blue, metadata (rung 2b) / held-out data = orange, combined = aqua.
# Every series also has its own marker shape and a direct label or legend, so identity never rests on color alone.
# Usage (project root, after results_analysis.py):
#   python 07_analysis/results_figures.py      # reads data/modeling_4C + 07_analysis/tables, writes 07_analysis/figures/
#   python 07_analysis/results_figures.py --data <flat folder> --analysis <tables dir> --out <dir>
# Figure 4 is the single-fold MIL learning curve from 05_training/mil_training_demo.ipynb, cropped to its MAE panel.

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
EDGES = [10, 25, 40, 55, 70, 85]
BANDS = ["Good", "Satisfactory", "Fair", "Poor", "Very Poor", "Serious", "Failed"]
COLW = 3.3
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / ".git").exists())

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 100,
    "axes.titlelocation": "left", "axes.titleweight": "bold"})


def save(fig, out, name):
    fig.savefig(out / name, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def fig_optimization(an, out):
    """(a) rung-4 validation curve over the ridge penalty, (b) learning curve over training size"""
    vc = pd.read_csv(an / "validation_curve_rung4.csv")
    lc = pd.read_csv(an / "learning_curve_rung4.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLW, 4.3), gridspec_kw=dict(hspace=0.55))
    g = vc.groupby("alpha")
    al = g.size().index.to_numpy()
    for colname, c, m, lab in (("train_MAE", BLUE, "o", "training folds"), ("inner_val_MAE", ORANGE, "s", "inner validation folds")):
        mu, lo, hi = g[colname].mean(), g[colname].min(), g[colname].max()
        a.fill_between(al, lo, hi, color=c, alpha=0.15, lw=0)
        a.plot(al, mu, color=c, lw=1.4, marker=m, ms=3.2, mec="white", mew=0.4, label=lab)
    chosen = vc[vc["chosen"]]["alpha"]
    a.axvspan(chosen.min() / 1.4, chosen.max() * 1.4, color=REF, alpha=0.15, lw=0)
    a.text(np.sqrt(chosen.min() * chosen.max()), 23.5, f"chosen\n({chosen.min():g}–{chosen.max():.0f})",
           ha="center", va="top", fontsize=6, color=INK2)
    mp = lc[lc["frac"] == 1.0]["mean_pred_MAE"].mean()
    for ax in (a, b):
        ax.axhline(mp, color=REF, lw=0.8, ls=(0, (4, 3)))
    a.text(al[0], mp + 0.6, "mean predictor", fontsize=6, color=INK2, va="bottom")
    a.set_xscale("log"); a.set_ylim(-0.5, 28); a.set_xlim(al[0] / 1.6, al[-1] * 1.6)
    a.set_xlabel("ridge penalty α (log scale)"); a.set_ylabel("MAE (PCI points)")
    a.set_title("(a) Validation curve, image ridge (rung 4)")
    a.text(0.02, 0.38, "overfits: fits training\nstreets almost exactly", transform=a.transAxes, fontsize=6, color=INK2)
    a.text(0.98, 0.38, "underfits", transform=a.transAxes, fontsize=6, color=INK2, ha="right")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), handlelength=1.6)

    s = lc.groupby("frac").agg(n=("n_segments", "mean"), te=("test_MAE", "mean"), te_sd=("test_MAE", "std"),
                               tr=("train_MAE", "mean"), tr_sd=("train_MAE", "std"))
    for k, c, m, lab in (("tr", BLUE, "o", "training streets"), ("te", ORANGE, "s", "held-out streets")):
        b.fill_between(s["n"], s[k] - s[f"{k}_sd"], s[k] + s[f"{k}_sd"], color=c, alpha=0.15, lw=0)
        b.plot(s["n"], s[k], color=c, lw=1.4, marker=m, ms=3.2, mec="white", mew=0.4, label=lab)
    for n, v in zip(s["n"], s["te"]):
        b.annotate(f"{v:.1f}", (n, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6, color=INK)
    b.text(s["n"].iloc[0], mp + 0.6, "mean predictor", fontsize=6, color=INK2, va="bottom")
    b.set_ylim(0, 28); b.set_xlim(20, 145)
    b.set_xlabel("training segments (outer training fold, subsampled by street)"); b.set_ylabel("MAE (PCI points)")
    b.set_title("(b) Learning curve, image ridge (rung 4)")
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=1.6)
    save(fig, out, "fig5_optimization.png")


def fig_scatter(oof, out):
    y = oof["pci23"].to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.95), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (m, c, mk, lab) in zip(axs, (("4 DINOv2 ridge", BLUE, "o", "Images (rung 4)"),
                                         ("2b metadata boosting", ORANGE, "s", "Metadata (rung 2b)"))):
        p = oof[f"street | {m}"].to_numpy()
        for e in EDGES:
            ax.axvline(e, color=GRID, lw=0.5, zorder=0); ax.axhline(e, color=GRID, lw=0.5, zorder=0)
        ax.grid(False)
        ax.plot([0, 100], [0, 100], color=REF, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.scatter(y, p, s=9, marker=mk, color=c, edgecolor="white", linewidth=0.3, alpha=0.85, zorder=2)
        ax.set_xlim(-2, 102); ax.set_ylim(-2, 102); ax.set_aspect("equal")
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(lab, fontweight="bold")
        ax.text(98, 4, f"MAE {np.abs(p - y).mean():.1f}", ha="right", fontsize=6.5)
        ax.set_xlabel("City 2023 PCI")
    axs[0].set_ylabel("predicted PCI (out-of-fold)")
    g = oof[oof["rd20full"] == "GREENFORD DR"].iloc[0]
    axs[0].annotate("Greenford Dr", (g["pci23"], g["street | 4 DINOv2 ridge"]), xytext=(14, 92), fontsize=6,
                    color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    save(fig, out, "fig6_scatter.png")


def fig_bands(oof, out):
    y, band = oof["pci23"].to_numpy(), oof["pci23_d"].to_numpy()
    models = (("2b metadata boosting", ORANGE, "s", "Metadata (2b)"), ("4 DINOv2 ridge", BLUE, "o", "Images (4)"),
              ("combined 2a+4 (exploratory)", AQUA, "D", "Combined (exploratory)"))
    fig, ax = plt.subplots(figsize=(COLW, 2.6))
    rows = list(range(len(BANDS)))[::-1]
    for r, bnd in zip(rows, BANDS):
        k = band == bnd
        vals = [np.abs(oof.loc[k, f"street | {m}"].to_numpy() - y[k]).mean() for m, *_ in models]
        ax.plot([min(vals), max(vals)], [r, r], color="#d9d9d9", lw=1.2, zorder=1, solid_capstyle="round")
        for (m, c, mk, lab), v, dy in zip(models, vals, (0.2, 0.0, -0.2)):
            ax.plot([v, v], [r, r + dy], color="#d9d9d9", lw=0.8, zorder=1)
            ax.scatter(v, r + dy, s=20, marker=mk, color=c, edgecolor="white", linewidth=0.5, zorder=3,
                       label=lab if bnd == BANDS[0] else None)
    ax.set_yticks(rows); ax.set_yticklabels([f"{b} (n={int((band == b).sum())})" for b in BANDS])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 30); ax.set_xlabel("MAE (PCI points), leave-street-out")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.9)
    save(fig, out, "fig7_bands.png")


def fig_h3(h3, out):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(COLW, 2.75))
    ax.plot([0, 100], [0, 100], color=REF, lw=0.8, ls=(0, (4, 3)))
    mp = h3["mean_predictor"].mean()
    ax.axhline(mp, color=REF, lw=0.8, ls=":")
    ax.scatter(h3["pci23"], h3["metadata_2a"], s=12, marker="s", color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
    ax.scatter(h3["pci23"], h3["images_4"], s=12, marker="o", color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
    gc = h3[h3["rd20full"] == "GOLD COAST DR"]
    x0 = gc["pci23"].mean()
    ax.text(1.5, 50, "Gold Coast Dr\n(6 segments)", fontsize=6, color=INK, va="center")
    for yv in (gc["images_4"].mean() - 4, gc["metadata_2a"].mean() + 3):
        ax.annotate("", (x0, yv), xytext=(x0, 57 if yv > 50 else 43), arrowprops=dict(arrowstyle="->", lw=0.5, color=INK2))
    hs = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=4, label=f"Images (4), mean {h3['images_4'].mean():.1f}"),
          Line2D([], [], marker="s", ls="", color=ORANGE, mec="white", ms=4, label=f"Metadata (2a), mean {h3['metadata_2a'].mean():.1f}"),
          Line2D([], [], color=REF, lw=0.8, ls=":", label=f"Mean predictor ({mp:.0f})"),
          Line2D([], [], color=REF, lw=0.8, ls=(0, (4, 3)), label="Prediction = 2023 label")]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.0)
    ax.set_xlim(0, 100); ax.set_ylim(0, 105)
    ax.set_xlabel("City 2023 PCI (measured before the repair)"); ax.set_ylabel("predicted PCI")
    save(fig, out, "fig8_h3.png")


def fig_confusion(an, out):
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(wspace=0.35))
    short = ["Failed", "Serious", "V. Poor", "Poor", "Fair", "Sat.", "Good"]
    for ax, (f, lab) in zip(axs, (("confusion_street_4.csv", "Images (rung 4)"),
                                  ("confusion_street_2b.csv", "Metadata (rung 2b)"))):
        cm = np.loadtxt(an / f, delimiter=",", dtype=int)[::-1, ::-1]           # Good first
        ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"]),
                  vmin=0, vmax=cm.max())
        for i in range(7):
            for j in range(7):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                            color="white" if cm[i, j] > 0.55 * cm.max() else INK)
        for i in range(7):                                                      # within-one-band corridor
            for j in (i - 1, i, i + 1):
                if 0 <= j < 7:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=0.6 if j != i else 1.0,
                                               ec=INK2 if j != i else INK))
        lab_short = short[::-1]
        ax.set_xticks(range(7)); ax.set_xticklabels(lab_short, rotation=45, ha="right")
        ax.set_yticks(range(7)); ax.set_yticklabels(lab_short)
        ax.grid(False)
        acc = np.trace(cm) / cm.sum(); w1 = sum(cm[i, j] for i in range(7) for j in range(7) if abs(i - j) <= 1) / cm.sum()
        ax.set_title(f"{lab}\nexact band {acc:.0%}, within one band {w1:.0%}", fontsize=7)
        ax.set_xlabel("predicted band (out-of-fold)"); ax.set_ylabel("City 2023 band")
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, out, "figF1_confusion.png")


def fig_mil_crop(src, out):
    """Figure 4: the MAE panel of the notebook's two-panel learning-curve figure (2178 x 793 px at 200 dpi)"""
    from PIL import Image
    if not src.exists():
        print(f"skip Figure 4: {src} not found"); return
    im = Image.open(src)
    if im.size != (2178, 793):
        print(f"skip Figure 4: {src.name} is {im.size}, expected (2178, 793); crop by hand"); return
    im.crop((1105, 85, im.width, im.height)).save(out / "fig4_mil_curve_crop.png", dpi=(300, 300))


def main():
    ap = argparse.ArgumentParser(description="Results-section figures at print size")
    ap.add_argument("--data", help="flat folder of copies (default: data/modeling_4C/ladder/frozen_mil)")
    ap.add_argument("--analysis", help="results_analysis.py output (default: 07_analysis/tables)")
    ap.add_argument("--out", help="figure folder (default: 07_analysis/figures)")
    a = ap.parse_args()
    data = Path(a.data) if a.data else ROOT / "data/modeling_4C/ladder/frozen_mil"
    an = Path(a.analysis) if a.analysis else HERE / "tables"
    out = Path(a.out) if a.out else HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(data / "oof_predictions.csv")
    h3 = pd.read_csv(data / "h3_stale_predictions.csv")
    fig_mil_crop((data / "mil_training_curves.png") if a.data else ROOT / "05_training/figures/mil_training_curves.png", out)
    fig_optimization(an, out); fig_scatter(oof, out); fig_bands(oof, out); fig_h3(h3, out); fig_confusion(an, out)
    print("figures written to", out, "|", ", ".join(sorted(f.name for f in out.glob("*.png"))))


if __name__ == "__main__":
    main()
