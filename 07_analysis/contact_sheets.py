# 07_analysis/contact_sheets.py
# Error analysis, step 1: one contact sheet per segment for the largest model-vs-City disagreements, the repaired
# (H3) examples, and a few well-predicted reference segments, so causes can be tagged by eye.
# Each sheet shows up to 6 frames spread along the segment, cropped to the road band the model sees (the frozen strip,
# x 10-60%, extended slightly ahead: rows 74-90%). The crop removes the burned-in GPS overlay, but license plates of cars
# ahead or parked at the curb can still appear, so sheets are written under data/ (git-ignored) and never committed.
# The causes assigned by eye are committed as 07_analysis/tables/error_analysis_tags.csv (no imagery, no coordinates).
# Usage (project root, pavement env):
#   python 07_analysis/contact_sheets.py [--top 20] [--per-seg 6]   # sheets + a tagging template
#   python 07_analysis/contact_sheets.py --figure                   # the report's error-example figure (Figure 7),
#                                                                   # from frames chosen to show no plates or people
# Output: data/error_analysis/sheets/<nn>_<kind>_<seg_key>.jpg, data/error_analysis/tags.csv,
#         data/error_analysis/fig_error_examples.png (all git-ignored)

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / ".git").exists())
B = ROOT / "data/modeling_4C"
OUT = ROOT / "data/error_analysis"
CROP = dict(x0=0.10, x1=0.60, y0=0.74, y1=0.90)            # fractions of the frame (frozen strip: rows 78-90%)
WIDTH = 1280
# repaired segments named in the Results (H3) and DAY5 section 6.6, plus one typical repaired block
H3_KEYS = ["SS-012302-PV1", "SS-000607-PV1", "SS-013105-PV1", "SS-006618-PV1", "SS-010983-PV1", "SS-018664-PV1",
           "SS-016578-PV1", "SS-016204-PV1"]
CAUSES = ("model error | repaired since 2023 | map-matching error | shadow or lighting | occlusion | "
          "unusual pavement | label vs appearance | unclear")


def font(size):
    try:
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)
    except OSError:
        return ImageFont.load_default()


def pick(frames, k):
    """up to k frames spread evenly along the segment (ordered by distance to the segment end ahead)"""
    f = frames.sort_values("ahead_m", ascending=False) if "ahead_m" in frames else frames
    if len(f) <= k:
        return f
    return f.iloc[np.unique(np.linspace(0, len(f) - 1, k).round().astype(int))]


def strip(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    c = im.crop((int(CROP["x0"] * w), int(CROP["y0"] * h), int(CROP["x1"] * w), int(CROP["y1"] * h)))
    return c.resize((WIDTH, int(c.height * WIDTH / c.width)), Image.LANCZOS)


def sheet(rows, title_lines, out_path):
    strips, missing = [], 0
    for r in rows.itertuples():
        p = ROOT / r.file
        if not p.exists():
            missing += 1; continue
        s = strip(p)
        if hasattr(r, "ahead_m"):
            ImageDraw.Draw(s).text((8, 6), f"{r.ahead_m:.0f} m before segment end", fill="white", font=font(18),
                                   stroke_width=2, stroke_fill="black")
        strips.append(s)
    head = 26 * len(title_lines) + 14
    H = head + sum(s.height + 6 for s in strips)
    img = Image.new("RGB", (WIDTH, max(H, head + 40)), "white")
    d = ImageDraw.Draw(img)
    for i, t in enumerate(title_lines):
        d.text((8, 6 + 26 * i), t, fill="black", font=font(20 if i == 0 else 17))
    y = head
    for s in strips:
        img.paste(s, (0, y)); y += s.height + 6
    if not strips:
        d.text((8, head + 8), "no frames found on disk", fill="red", font=font(18))
    img.save(out_path, quality=88)
    return len(strips), missing


# Figure 7: one frame per example (segment, distance before the segment end), checked by eye for plates and people
EXAMPLES = [("SS-012302-PV1", 218, "Gold Coast Dr"), ("SS-012653-PV1", 38, "Greenford Dr"),
            ("SS-022805-PV1", 40, "Reagan Rd"), ("SS-009671-PV1", 123, "E St")]
FIG_ROWS = (0.76, 0.90)                                    # the sheet band without its top 4% (where the label sits)


def compose_examples(strips, titles, out_path):
    """stack road-band strips at column width (3.25 in) with a one-line title each"""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(strips), 1, figsize=(3.25, 0.69 * len(strips)), gridspec_kw=dict(hspace=0.32))
    for ax, im, t in zip(np.atleast_1d(axs), strips, titles):
        ax.imshow(np.asarray(im)); ax.set_axis_off()
        ax.set_title(t, loc="left", fontsize=6.3, pad=2, fontfamily="DejaVu Sans")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def figure():
    oof = pd.read_csv(B / "ladder/frozen_mil/oof_predictions.csv").set_index("seg_key")
    h3 = pd.read_csv(B / "ladder/frozen_mil/h3_stale_predictions.csv").set_index("seg_key")
    frames = pd.concat([pd.read_csv(B / "trim30/frames.csv"), pd.read_csv(B / "trim30/stale_frames.csv")])
    strips, titles = [], []
    for i, (k, m, name) in enumerate(EXAMPLES):
        f = frames[frames["seg_key"] == k]
        r = f.iloc[(f["ahead_m"] - m).abs().argsort().iloc[0]]
        im = Image.open(ROOT / r.file).convert("RGB")
        w, h = im.size
        c = im.crop((int(CROP["x0"] * w), int(FIG_ROWS[0] * h), int(CROP["x1"] * w), int(FIG_ROWS[1] * h)))
        strips.append(c.resize((WIDTH, int(c.height * WIDTH / c.width)), Image.LANCZOS))
        if k in h3.index:
            p = h3.loc[k]; lab, img, met = p.pci23, p.images_4, p.metadata_2a
        else:
            p = oof.loc[k]; lab, img, met = p.pci23, p["street | 4 DINOv2 ridge"], p["street | 2b metadata boosting"]
        titles.append(f"({'abcd'[i]}) {name}: City {lab:.0f}, images {img:.0f}, metadata {met:.0f}")
        print(f"{name}: {r.file} ({r.ahead_m:.0f} m before the segment end)")
    (OUT).mkdir(parents=True, exist_ok=True)
    compose_examples(strips, titles, OUT / "fig_error_examples.png")
    print(f"saved: {(OUT / 'fig_error_examples.png').relative_to(ROOT)} (git-ignored; check it for plates before use)")


def main():
    ap = argparse.ArgumentParser(description="contact sheets for the error analysis (images stay under data/)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--per-seg", type=int, default=6)
    ap.add_argument("--figure", action="store_true", help="only build the report's error-example figure")
    a = ap.parse_args()
    if a.figure:
        figure()
        return
    oof = pd.read_csv(B / "ladder/frozen_mil/oof_predictions.csv")
    h3 = pd.read_csv(B / "ladder/frozen_mil/h3_stale_predictions.csv")
    fr = pd.read_csv(B / "trim30/frames.csv")
    sf_path = B / "trim30/stale_frames.csv"
    sf = pd.read_csv(sf_path) if sf_path.exists() else None
    e = oof["street | 4 DINOv2 ridge"] - oof["pci23"]
    top = oof.assign(err=e).reindex(e.abs().sort_values(ascending=False).index).head(a.top)
    ref = []                                                      # best-predicted segment in four bands
    for band in ("Good", "Satisfactory", "Very Poor", "Failed"):
        g = oof[oof["pci23_d"] == band].assign(ae=e.abs())
        ref.append(g.sort_values("ae").index[0])
    jobs = [("miss", r) for r in top.index] + [("ref", i) for i in ref]
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    tags, n = [], 0
    for kind, i in jobs:
        r = oof.loc[i]; n += 1
        rows = pick(fr[fr["seg_key"] == r.seg_key], a.per_seg)
        t = [f"{n:02d} {'LARGEST MISS' if kind == 'miss' else 'REFERENCE (well predicted)'}: {r.rd20full} "
             f"({r.seg_key}), {str(r.cpname).title()}",
             f"City 2023 PCI {r.pci23:.1f} ({r.pci23_d}) | images {r['street | 4 DINOv2 ridge']:.1f} | metadata "
             f"{r['street | 2b metadata boosting']:.1f} | MIL {r['street | 5 attention-MIL']:.1f} | "
             f"{int((fr['seg_key'] == r.seg_key).sum())} kept frames (leave-street-out predictions)"]
        got, miss = sheet(rows, t, OUT / "sheets" / f"{n:02d}_{kind}_{r.seg_key}.jpg")
        tags.append(dict(no=n, kind=kind, seg_key=r.seg_key, street=r.rd20full, pci23=r.pci23, band=r.pci23_d,
                         images=round(r["street | 4 DINOv2 ridge"], 1), metadata=round(r["street | 2b metadata boosting"], 1),
                         frames_shown=got, frames_missing=miss, cause="", note=""))
    for k in H3_KEYS:
        hr = h3[h3["seg_key"] == k]
        if hr.empty:
            print(f"skip {k}: not in the stale set"); continue
        r = hr.iloc[0]; n += 1
        rows = pick(sf[sf["seg_key"] == k], a.per_seg) if sf is not None else pd.DataFrame(columns=["file", "ahead_m"])
        t = [f"{n:02d} REPAIRED AFTER/DURING THE SURVEY (H3): {r.rd20full} ({k}), {str(r.cpname).title()}",
             f"City 2023 PCI {r.pci23:.1f} (before the repair) | images {r.images_4:.1f} | metadata {r.metadata_2a:.1f} | "
             f"repair ended after the survey: {'yes' if r.repaired_after_survey_end else 'no'}"]
        got, miss = sheet(rows, t, OUT / "sheets" / f"{n:02d}_h3_{k}.jpg")
        tags.append(dict(no=n, kind="h3", seg_key=k, street=r.rd20full, pci23=r.pci23, band="", images=round(r.images_4, 1),
                         metadata=round(r.metadata_2a, 1), frames_shown=got, frames_missing=miss, cause="", note=""))
    t = pd.DataFrame(tags)
    t.to_csv(OUT / "tags.csv", index=False)
    print(f"{len(t)} sheets in {OUT.relative_to(ROOT)}/sheets | frames shown {t.frames_shown.sum()}, missing on disk "
          f"{t.frames_missing.sum()} | stale table {'found' if sf is not None else 'NOT FOUND (H3 sheets empty)'}")
    print(f"tag each row of {OUT.relative_to(ROOT)}/tags.csv with one cause: {CAUSES}")


if __name__ == "__main__":
    main()
