"""
make_mechanism_figure.py -- why the models fail differently (three panels), from mechanism_checks.py (10 draws).

    python make_mechanism_figure.py [--out-dir DIR]      -> DIR/mechanisms.pdf, .png

A  RBF SVM: share of hit windows predicted as "walking downstairs", against alpha (beta = 1; Gaussian at alpha = 2)
B  accelerometer X, alpha 1.5/1/0.75: ASR at beta = +1 minus ASR at beta = -1, lying vs upright windows
C  ASR at alpha = 0.5, beta = 1, with the perturbed features as they are and limited to their training range
Single-axis attacks; means over 10 perturbation draws, whiskers are 95% confidence intervals.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import replicates as rp
from make_scale_figures import COL, INK, INK2, MODELS, NICE, SENSORS, style

DOWNSTAIRS, LYING = 3, 6
POSTURE = {"lying": "#0f4a96", "upright": "#84b9f3"}


def load():
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("output/mechanism_check/draws/pred_seed*.parquet"))])
    assert d["draw"].nunique() == rp.N_DRAWS
    d["cc"] = d["n"] * (d["y"] == d["clean"])
    d["flip"] = d["cc"] * (d["pred"] != d["y"])
    return d


def ratio(d, num, den, by):
    """100 * sum(num) / sum(den) for each group (rows) and draw (columns)."""
    g = d.groupby([*by, "draw"])[[num, den]].sum()
    return (100 * g[num] / g[den]).unstack("draw")


def panel_rbf(ax, d):
    s = d[(d["arch"] == "svm_rbf") & (d["version"] == "raw") & (d["beta"] >= 0) & d["alpha"].isin([2, 1.5, 1, 0.5])]
    s = s.assign(down=s["n"] * (s["pred"] == DOWNSTAIRS), true=s["n"] * (s["y"] == DOWNSTAIRS))
    t = rp.ci(ratio(s, "down", "n", ["sensor", "alpha"]))
    for k in SENSORS:
        y = t.loc[k].sort_index(ascending=False)
        ax.errorbar(y.index, y["mean"], yerr=y["half"], color=COL[k], linewidth=1.4, marker="o", markersize=3.5,
                    elinewidth=0.9, capsize=2)
    ax.text(1.25, 91, "Accelerometer", fontsize=6.5, color=INK, ha="center", va="top")
    ax.text(1.02, 66, "Gyroscope", fontsize=6.5, color=INK, ha="left", va="top")
    true = 100 * s["true"].sum() / s["n"].sum()
    ax.axhline(true, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(2.0, true + 2, f"actual share ({true:.0f}%)", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlim(2.12, 0.38)
    ax.set_xticks([2, 1.5, 1, 0.5])
    ax.set_ylim(0, 100)
    ax.set_xlabel("α (heavier tails →)", fontsize=7, color=INK)
    ax.set_ylabel("Hit windows predicted as\n“walking downstairs” (%)", fontsize=7, color=INK)
    return t


def dots(ax, y, r, color, **kw):
    ax.errorbar(r["mean"], y, xerr=r["half"], color=color, marker="o", markersize=4.5, elinewidth=0.9, capsize=2,
                linestyle="none", zorder=3, **kw)


def panel_orientation(ax, d, pos):
    s = d[(d["version"] == "raw") & (d["sensor"] == "acc") & (d["axis"] == "X") & (d["beta"] != 0)
          & d["alpha"].isin([1.5, 1, 0.75]) & (d["y"] <= LYING)]
    s = s.assign(posture=np.where(s["y"] == LYING, "lying", "upright"), plus=s["beta"] > 0)
    p = ratio(s, "flip", "cc", ["arch", "posture", "plus"])
    t = rp.ci(p.xs(True, level="plus") - p.xs(False, level="plus"))
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=1.5)
    for a, y in pos.items():
        ax.plot(t.loc[a, "mean"], [y, y], color="#d0d0d0", linewidth=1.5, zorder=2)
        for k, c in POSTURE.items():
            dots(ax, y, t.loc[(a, k)], c, label=k.capitalize() if y == 0 else None)
    ax.set_xlim(-6, 40)
    ax.set_xlabel("ASR(β = 1) − ASR(β = −1)\n(percentage points)", fontsize=7, color=INK)
    return t


def panel_clip(ax, d, pos):
    t = rp.ci(ratio(d[(d["alpha"] == 0.5) & (d["beta"] == 1)], "flip", "cc", ["sensor", "arch", "version"]))
    for a, y in pos.items():
        if a in ("cnn", "gru"):
            ax.text(50, y, "no features to limit", fontsize=6.5, color=INK2, ha="center", va="center")
            continue
        for k, dy in (("acc", -0.17), ("gyro", 0.17)):
            raw, cl = t.loc[(k, a, "raw")], t.loc[(k, a, "clipped")]
            ax.plot([raw["mean"], cl["mean"]], [y + dy] * 2, color=COL[k], linewidth=1.2, zorder=2)
            dots(ax, y + dy, raw, COL[k])
            dots(ax, y + dy, cl, COL[k], markerfacecolor="white")
    ax.set_xlim(0, 100)
    ax.set_xlabel("ASR at α = 0.5 (%)", fontsize=7, color=INK)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="output/mechanism_check")
    args = ap.parse_args()
    d = load()
    fig = plt.figure(figsize=(6.3, 3.5), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2], sharey=ax_b)
    pos = {a: i for i, (_, a) in enumerate(MODELS)}
    for ax in (ax_a, ax_b, ax_c):
        style(ax)
    for ax in (ax_b, ax_c):
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e4e4e4", linewidth=0.6)
    print(panel_rbf(ax_a, d).round(1), panel_orientation(ax_b, d, pos).round(1), panel_clip(ax_c, d, pos).round(1), sep="\n")
    ax_b.set_yticks(list(pos.values()), [NICE[a] for a in pos])
    ax_b.set_ylim(len(pos) - 0.5, -0.5)
    ax_c.tick_params(labelleft=False)
    for ax, title in ((ax_a, "A  RBF SVM falls back\nto one class"), (ax_b, "B  Direction matters\nwhen lying down"),
                      (ax_c, "C  Limiting features to\ntheir training range")):
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    dot = lambda c, l, **k: plt.Line2D([], [], color=c, marker="o", markersize=4.5, linestyle="none", label=l, **k)
    kw = dict(fontsize=6.5, frameon=False, handletextpad=0.2, columnspacing=1.0, title_fontsize=6.5)
    fig.legend(handles=[dot(POSTURE["lying"], "B: lying"), dot(POSTURE["upright"], "B: upright"),
                        dot(COL["acc"], "C: accelerometer"), dot(COL["gyro"], "C: gyroscope"),
                        dot(INK2, "C: as is"), dot(INK2, "C: limited", markerfacecolor="white")],
               loc="outside lower center", ncol=6, **kw)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"mechanisms.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
