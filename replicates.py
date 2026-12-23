"""
replicates.py -- loader for the 10-draw run (run_replicates.py --grid full --by-channels) shared by the table and
figure scripts of the write-up.

load() gives one row per draw x config x model x training seed: ASR on hit windows, in %.
At alpha = 2 only one config exists (beta has no effect); load() repeats it for the six beta values, so that an
average over configs weights every alpha equally, exactly as in the original 504-config run.

mean_ci(): mean over the draws and the 95% t-interval of that mean. The interval covers new burst positions and
noise values only; not the choice of test subjects or the training seed.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import t as student

DIR = "output/replicates/full"
DIR_BETA0 = "output/replicates/beta0"      # beta = 0 at alpha < 2, same draws (run_replicates.py --grid beta0)
BETAS = [-1.0, -0.8, -0.6, 0.6, 0.8, 1.0]
N_DRAWS, N_CONFIGS = 10, 444
N_CONFIGS_BETA0 = 72
KEYS = ["replicate", "family", "arch", "sensor", "axes", "n_axes", "alpha", "beta", "model_seed"]


def counts(folder=DIR, n_configs=N_CONFIGS):
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(folder, "counts_seed*.parquet")))],
                  ignore_index=True)
    d = d[d["group"] == "hit"]
    n = d.groupby(["replicate", "arch", "model_seed"])["config_id"].nunique()
    assert d["replicate"].nunique() == N_DRAWS and n.eq(n_configs).all(), "incomplete run"
    return d


def load():
    t = counts().groupby(KEYS)[["flip", "cc"]].sum().reset_index()
    t["asr"] = 100 * t["flip"] / t["cc"]
    g = t[t["alpha"] == 2]
    return pd.concat([t[t["alpha"] < 2]] + [g.assign(beta=b) for b in BETAS], ignore_index=True)


def load_beta0():
    """The beta = 0 rows that load() leaves out: the separate run at alpha < 2 and the Gaussian config at alpha = 2.
    Kept apart so that averages over beta (tables, text) stay on the six skewed values."""
    t = pd.concat([counts(DIR_BETA0, N_CONFIGS_BETA0), counts().query("alpha == 2")])
    t = t.groupby(KEYS)[["flip", "cc"]].sum().reset_index()
    assert t["beta"].eq(0).all()
    return t.assign(asr=100 * t["flip"] / t["cc"])


def per_draw(d, by):
    """ASR of each draw (columns) for every group in `by` (rows): plain mean over configs and training seeds."""
    return d.groupby([*by, "replicate"])["asr"].mean().unstack("replicate")


def ci(p):
    """p: rows x draws -> DataFrame mean, half (95% t half-width), lo, hi, sd."""
    n = p.shape[1]
    sd = p.std(axis=1, ddof=1)
    half = student.ppf(0.975, n - 1) * sd / np.sqrt(n)
    m = p.mean(axis=1)
    return pd.DataFrame(dict(mean=m, half=half, lo=m - half, hi=m + half, sd=sd))


def mean_ci(d, by):
    return ci(per_draw(d, by))
