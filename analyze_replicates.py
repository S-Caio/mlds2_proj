"""
analyze_replicates.py -- how much does the hit-window ASR depend on the perturbation draw?

Reads output/replicates/<grid>/counts_seed*.parquet (run_replicates.py). ASR = sum flip / sum cc, averaged over
the training seeds. Three sources of spread, all in percentage points:
    draw    SD between replicates (new burst positions + noise)
    model   SD between training seeds, of the mean over replicates
    subject bootstrap SE from resampling the test subjects (pooled over replicates, so draw noise is mostly gone)
Writes to output/replicates/<grid>/ :
    spread_by_config.csv   config x model
    spread_by_model.csv    model, ASR averaged over the configs
    paired_contrasts.csv   differences within a replicate (same bursts) vs the SD expected without pairing
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

N_BOOT = 2000


def asr(d, by):
    t = d.groupby(by)[["flip", "cc"]].sum()
    return 100 * t["flip"] / t["cc"]


def spread(d, configs):
    """d: hit-window counts of one model. Mean over `configs` of the ASR, and its spread by source."""
    d = d[d.config_id.isin(configs)]
    per = asr(d, ["replicate", "model_seed", "config_id"])
    rep = per.groupby("replicate").mean()
    mod = per.groupby("model_seed").mean()
    # subject bootstrap: counts as arrays (model_seed x config) x subject
    t = d.groupby(["model_seed", "config_id", "user"])[["flip", "cc"]].sum()
    F, C = t["flip"].unstack("user").to_numpy(float), t["cc"].unstack("user").to_numpy(float)
    n = F.shape[1]
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=N_BOOT).T
    boot = 100 * ((F @ w) / (C @ w)).mean(0)
    return dict(asr=rep.mean(), draw_sd=rep.std(ddof=1), draw_min=rep.min(), draw_max=rep.max(),
                model_sd=mod.std(ddof=1), subject_se=boot.std(ddof=1), stored_run=rep.get(0, np.nan),
                reps_for_1pt=int(np.ceil((1.96 * rep.std(ddof=1)) ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="output/replicates/pilot")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "counts_seed*.parquet")))
    d = pd.concat(map(pd.read_parquet, files))
    d = d[d.group == "hit"]
    cfgs = sorted(d.config_id.unique())
    assert (d.groupby("replicate").config_id.nunique() == len(cfgs)).all(), "incomplete replicate"
    print(f"{len(files)} replicates x {len(cfgs)} configs x {d.arch.nunique()} models")
    nw = d[d.model_seed == 0].groupby(["family", "arch", "config_id", "replicate"]).n.sum().groupby("family").agg(["min", "max"])
    print("windows hit per replicate:\n", nw, "\n")

    by_cfg = pd.DataFrame([dict(config_id=c, arch=a, **spread(g, [c]))
                           for (c, a), g in d.groupby(["config_id", "arch"])])
    by_mod = pd.DataFrame([dict(arch=a, **spread(g, cfgs)) for a, g in d.groupby("arch")]).sort_values("asr")
    by_cfg.to_csv(os.path.join(args.dir, "spread_by_config.csv"), index=False)
    by_mod.to_csv(os.path.join(args.dir, "spread_by_model.csv"), index=False)

    # paired contrasts, averaged over the channel sets (and over the listed cells for acc - gyro)
    p = asr(d, ["arch", "sensor", "axes", "alpha", "beta", "replicate", "model_seed"])
    p = p.groupby(["arch", "sensor", "axes", "alpha", "beta", "replicate"]).mean()
    cell = p.groupby(["arch", "alpha", "beta", "replicate"]).mean().unstack(["alpha", "beta"])
    sens = p.groupby(["arch", "sensor", "replicate"]).mean().unstack("sensor")
    pairs = {"alpha 2 -> 1 (beta 1)": (cell[(1.0, 1.0)], cell[(2.0, 0.0)]),
             "alpha 1 -> 0.5 (beta 1)": (cell[(0.5, 1.0)], cell[(1.0, 1.0)]),
             "beta -1 -> 1 (alpha 1)": (cell[(1.0, 1.0)], cell[(1.0, -1.0)]),
             "acc - gyro": (sens["acc"], sens["gyro"])}
    rows = []
    for name, (x, y) in pairs.items():
        for a in by_mod.arch:
            dx = (x - y)[a]
            rows.append(dict(contrast=name, arch=a, mean_diff=dx.mean(), sd_paired=dx.std(ddof=1),
                             sd_unpaired=np.hypot(x[a].std(ddof=1), y[a].std(ddof=1)),
                             n_same_sign=int((np.sign(dx) == np.sign(dx.mean())).sum()), n=len(dx)))
    con = pd.DataFrame(rows)
    con.to_csv(os.path.join(args.dir, "paired_contrasts.csv"), index=False)

    pd.set_option("display.width", 200)
    print(by_mod.round(2).to_string(index=False), "\n")
    print("single configs, distribution of each spread:\n",
          by_cfg[["draw_sd", "model_sd", "subject_se", "reps_for_1pt"]].describe().round(2), "\n")
    print("largest draw SD:\n", by_cfg.nlargest(8, "draw_sd").round(2).to_string(index=False), "\n")
    print(con.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
