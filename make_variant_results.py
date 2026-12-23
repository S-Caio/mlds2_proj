"""
make_variant_results.py -- report table and figure from noise_variants.py (gamma = 1, single axes, 10 draws).

    python make_variant_results.py

Writes
    texts/sensor_limit.csv                 ASR at alpha = 0.5, beta = 1: original, signal limited to the sensor range
                                           (acc +-2 g, gyro +-10 rad/s), features limited to their training range
    texts/figures/offset_spikes.{pdf,png}  ASR(beta = +1) - ASR(beta = -1), accelerometer, alpha 1.5/1/0.75: full noise,
                                           spikes only (burst median removed), offset only (burst median)
    output/mechanism_check/variant_ci.csv  all estimates with 95% intervals over test subjects
"""
import glob
from multiprocessing import get_context

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_scale_figures import INK, INK2, MODELS, NICE, SENSORS, style
from subject_bootstrap import Boot

GROUPS = {"lying": [6], "upright": [1, 2, 3, 5], "all": list(range(1, 13))}         # upright: walking (3 classes), standing
VARIANTS = {"none": ("Full noise", "#1f1f1f", "o"), "nomed": ("Spikes only", "#257de0", "s"), "offset": ("Offset only", "#f47230", "D")}
PANELS = [("lying", "X", "Lying, axis X"), ("upright", "X", "Walking and standing, axis X"),
          ("upright", "Y", "Walking and standing, axis Y")]
SHOWN = ["rf", "xgb", "cnn", "gru"]


def load():
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("output/mechanism_check/variants/pred_seed*_part*.parquet"))],
                  ignore_index=True).rename(columns={"axis": "axes", "draw": "replicate"})
    ok = d.y == d.clean
    d["cc"], d["flip"] = d.n.where(ok, 0), d.n.where(ok & (d.pred != d.y), 0)
    return d


def work(arch):
    x, out = D[D.arch == arch], []

    def add(test, group, axis, variant, r):
        out.append(dict(arch=arch, test=test, group=group, axis=axis, variant=variant, **r))
    skew = x[x.alpha.isin([1.5, 1, .75]) & (x.sensor == "acc") & x.variant.isin(list(VARIANTS))]
    for g, classes in GROUPS.items():
        for ax in "XYZ":
            b = Boot(skew[(skew["axes"] == ax) & skew.y.isin(classes)])
            for v in VARIANTS:
                m = b.d.variant == v
                add("beta", g, ax, v, b.diff(m & (b.d.beta == 1), m & (b.d.beta == -1)))
                add("asr_skew", g, ax, v, b.asr(m & (b.d.beta != 0)))
    for s in SENSORS:
        for al in ("all", .5):
            b = Boot(x[(x.sensor == s) & x.variant.isin(["none", "clip", "fclip"]) & ((x.alpha == al) if al != "all" else True)])
            for v in b.d.variant.unique():
                add("asr", s, str(al), v, b.asr(b.d.variant == v))
                if v != "none":
                    add("change", s, str(al), v, b.diff(b.d.variant == v, b.d.variant == "none"))
    return out


def figure(r):
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5), sharex=True, sharey=True, layout="constrained")
    for a, (g, axis, title) in zip(ax, PANELS):
        style(a)
        a.grid(axis="y", visible=False)
        a.grid(axis="x", color="#e4e4e4", linewidth=.6)
        a.axvline(0, color=INK2, linewidth=.8, zorder=1.5)
        for i, (v, (label, col, mark)) in enumerate(VARIANTS.items()):
            q = r[(r.test == "beta") & (r.group == g) & (r.axis == axis) & (r.variant == v)].set_index("arch").loc[SHOWN]
            a.errorbar(q.est, np.arange(4) + .22 * (i - 1), xerr=[q.est - q.lo, q.hi - q.est], color=col, marker=mark, markersize=4,
                       linestyle="none", elinewidth=1, capsize=2, zorder=3, label=label)
        a.set_title(title, fontsize=8, color=INK)
    ax[0].set_yticks(range(4), [NICE[a] for a in SHOWN])
    ax[0].set_ylim(3.5, -.5)
    fig.supxlabel("ASR(β = +1) − ASR(β = −1) (percentage points)", fontsize=7.5, color=INK)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, fontsize=7.5)
    for e in ("pdf", "png"):
        fig.savefig(f"texts/figures/offset_spikes.{e}", dpi=300)


if __name__ == "__main__":
    D = load()
    print("beta at alpha = 0.5:", D[D.alpha == .5].beta.unique())
    with get_context("fork").Pool(4) as p:
        r = pd.DataFrame(sum(p.map(work, [a for _, a in MODELS]), []))
    r.to_csv("output/mechanism_check/variant_ci.csv", index=False)
    q = r[(r.test == "asr") & (r.axis == "0.5")]
    print("largest interval half-width in the table:", max((q.hi - q.est).max(), (q.est - q.lo).max()).round(1))
    t = q.assign(col=q.group + "_" + q.variant, est=q.est.map("{:.0f}".format)).pivot(index="arch", columns="col", values="est")
    t = t.loc[[a for _, a in MODELS]].fillna("–")
    t.index = t.index.map(NICE)
    t.rename_axis("model").to_csv("texts/sensor_limit.csv")
    print(t)
    figure(r)
