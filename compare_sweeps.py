"""
compare_sweeps.py -- noise-scale sweep with the perturbed signal limited to the sensor range vs without limit (scale_sweep.py).

    python compare_sweeps.py       -> texts/figures/{sweep_limit_acc,sweep_limit_gyro}.{pdf,png},
                                      output/scale_sweep_limit/{summary,subject_ci}.csv

Both sweeps share burst positions and random numbers, so every difference is paired. Lines and ASR average the six non-zero beta
values (alpha = 2: beta has no effect). Intervals: 95% over test subjects (subject_bootstrap.py).
"""
from multiprocessing import get_context

import pandas as pd

import make_sweep_figures as msf
from make_scale_figures import MODELS, NICE, SENSORS
from subject_bootstrap import Boot

FREE, LIM = "output/scale_sweep", "output/scale_sweep_limit"
UNIT = ("limit", "sensor", "axes", "alpha", "beta", "replicate")


def load(folder, limit):
    msf.OUT = folder
    return msf.load().assign(limit=limit)


def work(job):
    arch, k = job
    x, out = D[(D.arch == arch) & (D.k == k)], []

    def add(test, sensor, r):
        out.append(dict(model=NICE[arch], k=k, test=test, sensor=sensor, **r))
    for s in SENSORS:
        b = Boot(x[(x.sensor == s) & ((x.beta != 0) | (x.alpha == 2))], UNIT)
        lim, a = b.d.limit, b.d.alpha
        add("asr", s, b.asr(lim))
        add("limited - free", s, b.diff(lim, ~lim))
        add("a0.5 - a2, free", s, b.diff(~lim & (a == .5), ~lim & (a == 2)))
        add("a0.5 - a2, limited", s, b.diff(lim & (a == .5), lim & (a == 2)))
        add("a0.5 - a1, limited", s, b.diff(lim & (a == .5), lim & (a == 1)))
    b = Boot(x[(x.sensor == "acc") & (x["axes"] == "X") & (x.y == 6) & (x.alpha < 2) & (x.beta != 0)], UNIT)
    for name, m in (("free", ~b.d.limit), ("limited", b.d.limit)):
        add(f"lying acc X b+ - b-, {name}", "acc", b.diff(m & (b.d.beta > 0), m & (b.d.beta < 0)))
    return out


if __name__ == "__main__":
    lim, free = load(LIM, True), load(FREE, False)
    key = ["k", "sensor", "axes", "replicate", "alpha", "beta"]
    assert len(lim[key].drop_duplicates()) == len(free[key].drop_duplicates()) == 3870, "sweep incomplete"
    t = msf.summary(lim)
    t.to_csv(f"{LIM}/summary.csv", index=False)
    for s in SENSORS:
        msf.figure(t, s, ", signal limited to the sensor range", "sweep_limit")
    D = pd.concat([lim, free], ignore_index=True)
    with get_context("fork").Pool(8) as p:
        r = pd.DataFrame(sum(p.map(work, [(a, k) for _, a in MODELS for k in sorted(D.k.unique())], chunksize=1), []))
    r.to_csv(f"{LIM}/subject_ci.csv", index=False)
    r["t"] = [f"{e:.1f} [{lo:.1f},{hi:.1f}] {p}" for e, lo, hi, p in zip(r.est, r.lo, r.hi, r.pos)]
    print(r.pivot(index=["test", "sensor", "model"], columns="k", values="t").to_string())
    for v in ("asr", "collapse_share"):
        print("\n", v, "(limited)")
        print(t[t.alpha.isin([2, 1, .5])].pivot(index=["sensor", "arch", "alpha"], columns="k", values=v).round(0).to_string())
