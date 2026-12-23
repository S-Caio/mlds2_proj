"""
make_subject_tables.py -- tables and figure of the report that rest on test-subject intervals, and the collapse table.

    python make_subject_tables.py          needs output/replicates/{full,beta0} and output/mechanism_check/draws (gamma = 1)

Writes
    texts/asr_subject.csv        per model: ASR, 95% interval over test subjects, SD between the 3 training seeds
    texts/asr_by_axis.csv        the same ASR and interval for each single axis
    texts/collapse.csv           single axes, alpha 2 and 0.5: ASR, share of errors in the most common wrong class, ceiling
    texts/figures/beta_by_axis.{pdf,png}   ASR(beta > 0) - ASR(beta < 0) per axis
    output/mechanism_check/subject_ci.csv  all intervals (ASR, alpha and beta differences)
"""
import glob
from multiprocessing import get_context

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_mechanism_figure as mech
import replicates as rp
from make_scale_figures import COL, INK, INK2, MODELS, NICE, SENSORS, style
from subject_bootstrap import Boot

CI = "output/mechanism_check/subject_ci.csv"
ORDER = [NICE[a] for _, a in MODELS]
CLASS = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
NEAR = 3                                                       # points below the ceiling that still count as "at the ceiling"


def work(arch):
    d = ALL[ALL.arch == arch]
    skew = pd.concat([d[(d.alpha < 2) & (d.beta != 0)]] + [d[d.alpha == 2].assign(beta=b) for b in rp.BETAS])
    b, out = Boot(skew), []
    x = b.d

    def add(kind, sensor, axes, r):
        out.append(dict(kind=kind, sensor=sensor, axes=axes, **r))
    add("table", "both", "all", b.asr(x.cc >= 0))
    for s in SENSORS:
        for ax in ("all", *"XYZ"):
            m = (x.sensor == s) & ((x["axes"] == ax) | (ax == "all"))
            add("asr", s, ax, b.asr(m))
            add("beta+ - beta-", s, ax, b.diff(m & (x.alpha < 2) & (x.beta > 0), m & (x.alpha < 2) & (x.beta < 0)))
        m = x.sensor == s
        add("a0.5 - a2", s, "all", b.diff(m & (x.alpha == .5), m & (x.alpha == 2)))
        z = Boot(pd.concat([skew[(skew.alpha < 2) & (skew.beta.abs() == 1)], d[(d.beta == 0) & (d.alpha < 2)]]))
        add("|b|=1 - 0", s, "all", z.diff((z.d.sensor == s) & (z.d.beta != 0), (z.d.sensor == s) & (z.d.beta == 0)))
    return pd.DataFrame(out).assign(model=NICE[arch])


def collapse():
    d = mech.load()
    d = d[(d.version == "raw") & (d.beta >= 0) & d.alpha.isin([2, .5])]
    print("collapse table, beta values:", d.groupby("alpha").beta.unique().to_dict())
    rows = []
    for (s, a, al), x in d.groupby(["sensor", "arch", "alpha"]):
        e = x.groupby("pred").flip.sum()
        k, asr = e.idxmax(), 100 * x.flip.sum() / x.cc.sum()
        ceiling = 100 * (1 - x[x.y == k].cc.sum() / x.cc.sum())
        rows.append(dict(model=NICE[a], sensor=s, alpha=al, asr=f"{asr:.0f}", share=f"{100 * e.max() / e.sum():.0f}",
                         wrong_class=CLASS[k - 1], ceiling=f"{ceiling:.0f}", at_ceiling=int(asr > ceiling - NEAR)))
    t = pd.DataFrame(rows)
    t["model"] = pd.Categorical(t.model, ORDER)
    t.sort_values(["model", "sensor", "alpha"], ascending=[True, True, False]).to_csv("texts/collapse.csv", index=False)


def axis_figure(r):
    r = r[(r.kind == "beta+ - beta-") & (r["axes"] != "all")]
    fig, ax = plt.subplots(2, 3, figsize=(6.3, 4.4), sharex=True, sharey=True, layout="constrained")
    for i, s in enumerate(SENSORS):
        for j, x in enumerate("XYZ"):
            a = ax[i, j]
            style(a)
            a.grid(axis="y", visible=False)
            a.grid(axis="x", color="#e4e4e4", linewidth=.6)
            a.axvline(0, color=INK2, linewidth=.8, zorder=1.5)
            g = r[(r.sensor == s) & (r["axes"] == x)].set_index("model").loc[ORDER]
            a.errorbar(g.est, range(8), xerr=[g.est - g.lo, g.hi - g.est], color=COL[s], marker="o", markersize=4,
                       linestyle="none", elinewidth=1, capsize=2, zorder=3)
            a.set_title(f"{SENSORS[s]['name']} {x}", fontsize=8, color=INK)
            if i:
                a.set_xlabel("ASR(β > 0) − ASR(β < 0)\n(percentage points)", fontsize=7, color=INK)
    ax[0, 0].set_yticks(range(8), ORDER)
    ax[0, 0].set_ylim(7.5, -.5)
    for e in ("pdf", "png"):
        fig.savefig(f"texts/figures/beta_by_axis.{e}", dpi=300)


if __name__ == "__main__":
    cols = ["arch", "sensor", "axes", "alpha", "beta", "replicate", "model_seed", "user", "flip", "cc"]
    ALL = pd.concat([pd.read_parquet(p) for x in (rp.DIR, rp.DIR_BETA0) for p in sorted(glob.glob(x + "/counts_seed*.parquet"))])
    ALL = ALL[ALL.group == "hit"][cols]
    ALL["axes"] = ALL["axes"].astype(str)
    with get_context("fork").Pool(4) as p:
        r = pd.concat(p.map(work, [a for _, a in MODELS]))
    r.to_csv(CI, index=False)
    old = pd.read_csv("texts/asr_summary.csv").set_index("model")                          # family and row order
    t = r[r.kind == "table"].set_index("model").loc[old.index]
    assert np.allclose(t.est, old.asr_hit_pct, atol=.051), "ASR differs from asr_summary.csv"
    f1 = lambda v: v.map("{:.1f}".format)
    pd.DataFrame(dict(family=old.family, asr=f1(t.est), lo=f1(t.lo), hi=f1(t.hi), seed_sd=f1(t.seed_sd))).to_csv("texts/asr_subject.csv")
    a = r[(r.kind == "asr") & (r["axes"] != "all")]
    a = a.assign(est=f1(a.est), lo=f1(a.lo), hi=f1(a.hi), model=pd.Categorical(a.model, ORDER)).sort_values(["model", "sensor", "axes"])
    a[["model", "sensor", "axes", "est", "lo", "hi"]].to_csv("texts/asr_by_axis.csv", index=False)
    collapse()
    axis_figure(r)
