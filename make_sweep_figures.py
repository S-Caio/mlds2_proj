"""
make_sweep_figures.py -- results of scale_sweep.py: ASR and collapse share against the noise scale k, one line per alpha.

    python make_sweep_figures.py       -> texts/figures/{sweep_acc,sweep_gyro}.{pdf,png}, output/scale_sweep/summary.csv

ASR: average over axes, beta (six non-zero values; beta = 0 at alpha = 2) and draws. Collapse share: share of the errors that
go to the most common wrong class, from the errors pooled over axis, beta and draw (hidden below 100 errors).
Ceiling: ASR reached if every window is assigned to that class.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_scale_figures import INK, INK2, MODELS, NICE, SENSORS, style

OUT = "output/scale_sweep"
FIG = "texts/figures"
RAMP = plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 7))                      # light = alpha 2, dark = alpha 0.5
KEYS = ["sensor", "arch", "k", "alpha"]


def load(pattern="pred_seed*.parquet"):
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{OUT}/{pattern}"))], ignore_index=True)
    d["cc"] = d.n.where(d.clean == d.y, 0)
    d["flip"] = d.n.where((d.clean == d.y) & (d.pred != d.y), 0)
    return d


def summary(d):
    d = d[(d.beta != 0) | (d.alpha == 2)]
    c = d.groupby([*KEYS, "axes", "beta", "replicate", "model_seed"])[["flip", "cc"]].sum()
    out = (100 * c.flip / c.cc).groupby(KEYS).mean().rename("asr").to_frame()
    e = d.groupby([*KEYS, "pred"]).flip.sum().unstack("pred", fill_value=0)
    out["errors"], out["wrong_class"] = e.sum(axis=1), e.idxmax(axis=1)
    out["collapse_share"] = (100 * e.max(axis=1) / e.sum(axis=1)).where(out.errors >= 100)
    y = d.groupby([*KEYS, "y"]).cc.sum().unstack("y", fill_value=0)
    out["ceiling"] = [100 * (1 - y.loc[i].get(w, 0) / y.loc[i].sum()) for i, w in out.wrong_class.items()]
    return out.reset_index()


def figure(t, sensor, note="", name="sweep"):
    fig, ax = plt.subplots(4, 4, figsize=(6.6, 7.0), sharex=True, sharey=True, layout="constrained")
    for i, (_, arch) in enumerate(MODELS):
        for r, col in enumerate(["asr", "collapse_share"]):
            a = ax[2 * (i // 4) + r, i % 4]
            style(a)
            for c, (al, g) in zip(RAMP, sorted(t[(t.sensor == sensor) & (t.arch == arch)].groupby("alpha"), reverse=True)):
                a.plot(g.k, g[col], color=c, marker="o", markersize=3, linewidth=1.3, label=f"α = {al:g}")
            if r == 0:
                a.set_title(NICE[arch], fontsize=8, color=INK)
                a.axhline(t[(t.sensor == sensor) & (t.arch == arch)].sort_values("asr").ceiling.iloc[-1], color=INK2,
                          linewidth=.8, linestyle=(0, (4, 3)))
            if i % 4 == 0:
                a.set_ylabel(["ASR (%)", "Errors to top\nwrong class (%)"][r], fontsize=7.5, color=INK)
    ax[0, 0].set(xscale="log", ylim=(0, 103), xticks=[.1, .3, 1, 3, 10])
    ax[0, 0].set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax[0, 0].minorticks_off()
    fig.supxlabel("Noise scale k (γ = k · σ of the clean channel)", fontsize=8, color=INK)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=7, frameon=False, fontsize=7,
               handlelength=1.3, columnspacing=1.0, title=SENSORS[sensor]["name"] + " (mean over β = ±0.6, ±0.8, ±1)" + note, title_fontsize=8.5)
    for e in ("pdf", "png"):
        fig.savefig(f"{FIG}/{name}_{sensor}.{e}", dpi=300)


if __name__ == "__main__":
    d = load()
    print(d.groupby("k").replicate.unique())
    t = summary(d)
    t.to_csv(f"{OUT}/summary.csv", index=False)
    for v in ("asr", "collapse_share"):
        print(v), print(t.pivot(index=["sensor", "arch", "alpha"], columns="k", values=v).round(0).to_string())
    for s in SENSORS:
        figure(t, s)
