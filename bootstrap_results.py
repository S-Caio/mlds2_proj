"""
bootstrap_results.py -- uncertainty for the attack results: subject-level (cluster) bootstrap over seeds.

Why subject-level: windows of the same person are strongly correlated (same gait, same phone placement),
so resampling windows would give far too narrow intervals. We resample the 9 TEST SUBJECTS with replacement
(B times) and recompute every metric on the resampled population. The same B resamples are used for every
condition and every seed, so differences between conditions (contrasts) are PAIRED: they share subjects,
windows, models and the random first burst.

Seeds: each replicate's metric is the mean over seeds (seed = model training + attack randomness).
Reported per metric:
    mean      point estimate (mean over seeds, all subjects)
    lo, hi    95 % percentile interval of the subject bootstrap (seed-averaged)
    seed_sd   std of the point estimate across seeds (training / attack randomness alone)
    n_seeds
For contrasts additionally p_le0 = fraction of replicates with difference <= 0 (one-sided bootstrap p).

Metrics: clean_acc = correct on clean / all; adv_acc = still correct under attack / all;
         asr = flipped / clean-correct (attack success rate).
"random-1" (one random burst = random corruption) is read off the random/full rows: query 1 of every method
is the shared random draw, so a window counts as a random-1 success iff it was flipped at query 1.

    python bootstrap_results.py                   # B = 2000
writes results/bootstrap_metrics.csv, results/bootstrap_contrasts.csv, results/bootstrap_by_activity.csv
"""
import argparse
import os
import re
from glob import glob

import numpy as np
import pandas as pd

GROUPS = {"dynamic": ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"],
          "static": ["SITTING", "STANDING", "LAYING"],
          "transition": ["STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"]}
FACTOR = {"alpha": r"_a([\d.\-]+)_g", "amp": r"_A([\d.]+)_", "burst_len": r"^L(\d+)_", "channels": r"_C(\d+)_",
          "beta": r"_b([m\d.,]+)", "mixed": r"_C(\d+)_"}
COLS = ["user", "activity", "attacked", "success", "queries", "channels", "run_id", "exp", "arch", "seed",
        "method", "mode", "pipeline", "defense", "target"]


def load(runs):
    files = sorted(glob(os.path.join(runs, "**", "bursts.csv.gz"), recursive=True))
    if not files:
        raise SystemExit(f"no bursts.csv.gz under {runs}")
    dfs = []
    for f in files:
        d = pd.read_csv(f, usecols=lambda c: c in COLS)
        for c in ("defense", "target"):
            if c not in d:
                d[c] = ""
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    d["defense"] = d["defense"].fillna("")
    d["target"] = d["target"].fillna("")
    d["tag"] = d.run_id.str.split("__").str[2]
    d["value"] = [re.search(FACTOR[e], t)[1] if e in FACTOR else "" for e, t in zip(d.exp, d.tag)]
    # derived condition: random corruption = the shared first query, read off random/full
    r1 = d[(d.method == "random") & (d["mode"] == "full") & d.queries.notna()].copy()
    r1["success"] = r1.success & (r1.queries == 1)
    r1["method"], r1["mode"] = "random-1", "-"
    d.loc[(d.method == "random") & (d["mode"] == "full") & d.queries.notna(), "method"] = "random-Q"
    d.loc[d.method == "search", "method"] = "search-Q"
    d.loc[d.method == "random", "method"] = "random-1"          # defense runs: one draw, no queries
    d.loc[d["mode"] == "none (1 draw)", "mode"] = "-"
    return pd.concat([d, r1], ignore_index=True)


KEY = ["exp", "arch", "value", "defense", "pipeline", "method", "mode", "target"]


def cell_counts(d, users):
    """{condition: {seed: (n, att, succ) arrays over users}}"""
    g = d.groupby(KEY + ["seed", "user"]).agg(n=("success", "size"), att=("attacked", "sum"), succ=("success", "sum"))
    cells = {}
    for (key_seed), sub in g.groupby(level=list(range(len(KEY) + 1))):
        key, seed = key_seed[:-1], key_seed[-1]
        sub = sub.droplevel(list(range(len(KEY) + 1))).reindex(users, fill_value=0)
        cells.setdefault(key, {})[seed] = sub[["n", "att", "succ"]].to_numpy(float).T
    return cells


METRICS = {"clean_acc": lambda n, a, s: a / np.maximum(n, 1), "adv_acc": lambda n, a, s: (a - s) / np.maximum(n, 1),
           "asr": lambda n, a, s: s / np.maximum(a, 1)}


def replicate(cell, W, metric, seeds=None):
    """(points per seed, seed-averaged replicates (B,))"""
    seeds = sorted(cell) if seeds is None else seeds
    f = METRICS[metric]
    pts = np.array([f(*cell[s].sum(1)) for s in seeds])
    reps = np.mean([f(*(W @ cell[s].T).T) for s in seeds], axis=0)
    return pts, reps


def row(pts, reps, **kw):
    return dict(kw, mean=pts.mean(), lo=np.percentile(reps, 2.5), hi=np.percentile(reps, 97.5),
                seed_sd=pts.std(ddof=1) if len(pts) > 1 else np.nan, n_seeds=len(pts))


def contrast(cells, W, a, b, metric, label):
    if a not in cells or b not in cells:
        return None
    seeds = sorted(set(cells[a]) & set(cells[b]))
    pa, ra = replicate(cells[a], W, metric, seeds)
    pb, rb = replicate(cells[b], W, metric, seeds)
    r = row(pa - pb, ra - rb, contrast=label, metric=metric, arch=a[1], exp=a[0])
    r["p_le0"] = float(np.mean(ra - rb <= 0))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pd.set_option("display.width", 220)

    d = load(args.runs)
    users = sorted(d.user.unique())
    W = np.random.default_rng(args.seed).multinomial(len(users), np.ones(len(users)) / len(users), size=args.B)
    cells = cell_counts(d, users)
    print(f"{len(d)} window-results, {len(cells)} conditions, seeds {sorted(d.seed.unique())}, "
          f"{len(users)} test subjects, B = {args.B}")

    # ---------------- per-condition metrics ----------------
    rows = []
    for key, cell in cells.items():
        for m in METRICS:
            pts, reps = replicate(cell, W, m)
            rows.append(row(pts, reps, **dict(zip(KEY, key)), metric=m))
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(args.out, "bootstrap_metrics.csv"), index=False)

    def fmt(df):
        return df.assign(**{"95% CI": [f"[{l:.3f}, {h:.3f}]" for l, h in zip(df.lo, df.hi)]}) \
                 .drop(columns=["lo", "hi"]).round(3)

    asr = met[met.metric == "asr"]
    print("\n=== main: attack success rate (mean over seeds, 95% subject-bootstrap CI, seed sd) ===")
    print(fmt(asr[asr.exp == "main"][["arch", "method", "mode", "mean", "lo", "hi", "seed_sd"]]
              .sort_values(["arch", "method", "mode"])).to_string(index=False))
    st = asr[asr.exp == "stream"]
    if len(st):
        print("\n=== stream: bursts written into the continuous recording, all windows scored (ASR) ===")
        print(fmt(st[["arch", "method", "mode", "mean", "lo", "hi", "seed_sd"]].sort_values(["arch", "method", "mode"]))
              .to_string(index=False))
    for exp in FACTOR:
        sub = asr[(asr.exp == exp)][["arch", "value", "method", "mean", "lo", "hi"]]
        if len(sub):
            print(f"\n=== {exp}: ASR ===")
            print(fmt(sub.sort_values(["arch", "value", "method"])).to_string(index=False))
    for exp, title in [("label", "label-only attackers (score-based search-Q for reference)"),
                       ("mixed", "bursts mixing accelerometer and gyroscope (value = C axes)")]:
        sub = asr[asr.exp == exp]
        if len(sub):
            print(f"\n=== {exp}: {title} ===")
            print(fmt(sub[["arch", "value", "method", "mode", "mean", "lo", "hi", "seed_sd"]]
                      .sort_values(["arch", "value", "method", "mode"])).to_string(index=False))
    tg = asr[asr.exp == "targeted"]
    if len(tg):
        print("\n=== targeted: success = prediction becomes the target (windows of other classes) ===")
        tg = tg.assign(cell=[f"{m:.3f} [{l:.2f},{h:.2f}]" for m, l, h in zip(tg["mean"], tg.lo, tg.hi)],
                       col=tg.method + "/" + tg["mode"])
        print(tg.pivot_table(index=["arch", "target"], columns="col", values="cell", aggfunc="first").to_string())
    dfn = met[(met.exp == "defense") & (met.metric.isin(["clean_acc", "adv_acc"]))]
    if len(dfn):
        print("\n=== defense: accuracy (clean, and under each attack) ===")
        t = dfn[(dfn.metric == "adv_acc")].assign(col=lambda x: x.method).copy()
        c = dfn[(dfn.metric == "clean_acc") & (dfn.method == "random-1")].assign(col="clean")
        t = pd.concat([c, t])
        t["cell"] = [f"{m:.3f} [{l:.2f},{h:.2f}]" for m, l, h in zip(t["mean"], t.lo, t.hi)]
        print(t.pivot_table(index=["arch", "defense"], columns="col", values="cell", aggfunc="first",
                            sort=False)[["clean", "random-1", "transfer", "search-Q"]].to_string())

    # ---------------- paired contrasts ----------------
    con = []
    archs = sorted(d.arch.unique())
    for arch in archs:
        k = lambda method, mode, exp="main", value="", defense="", pipe=None, target="": next(
            (c for c in cells if c[:4] == (exp, arch, value, defense) and c[5:] == (method, mode, target)
             and (pipe is None or c[4] == pipe)), None)
        for a, b, lab in [(("search-Q", "full"), ("random-1", "-"), "search(full) - random-1"),
                          (("search-Q", "placement+dist"), ("random-1", "-"), "search(placement+dist) - random-1"),
                          (("random-Q", "full"), ("random-1", "-"), "random-Q - random-1"),
                          (("search-Q", "full"), ("random-Q", "full"), "search(full) - random-Q"),
                          (("search-Q", "placement+dist"), ("random-Q", "full"), "search(placement+dist) - random-Q"),
                          (("search-Q", "placement+dist"), ("search-Q", "placement"), "placement+dist - placement only"),
                          (("search-Q", "full"), ("search-Q", "placement+dist"), "full - placement+dist (noise choice)")]:
            con.append(contrast(cells, W, k(*a), k(*b), "asr", lab))
        for a, b, lab in [(("search-Q", "full"), ("random-1", "-"), "stream: search(full) - random-1"),
                          (("search-Q", "placement+dist"), ("random-1", "-"), "stream: search(placement+dist) - random-1"),
                          (("search-Q", "full"), ("random-Q", "full"), "stream: search(full) - random-Q"),
                          (("search-Q", "full"), ("window-transfer", "full"), "stream: stream-aware - per-window search")]:
            con.append(contrast(cells, W, k(*a, exp="stream"), k(*b, exp="stream"), "asr", lab))
        for method, mode in [("search-Q", "full"), ("random-1", "-")]:
            con.append(contrast(cells, W, k(method, mode, "alpha", "1.2"), k(method, mode, "alpha", "2"), "asr",
                                f"{method}: alpha 1.2 - alpha 2 (Gaussian)"))
        # skewed noise vs symmetric (main run, beta = 0); beta as an attacker choice vs fixed beta = 0
        for v in sorted(d[(d.exp == "beta") & (d.arch == arch)].value.unique()):
            for method, mode in [("random-1", "-"), ("search-Q", "full")]:
                con.append(contrast(cells, W, k(method, mode, "beta", v), k(method, mode), "asr",
                                    f"{method}: beta {v.replace('m', '-')} - beta 0"))
        # mixing acc + gyro vs one sensor, same number of axes
        for C, ref in [("2", ("main", "")), ("3", ("channels", "3"))]:
            for method, mode in [("random-1", "-"), ("search-Q", "full")]:
                con.append(contrast(cells, W, k(method, mode, "mixed", C), k(method, mode, *ref), "asr",
                                    f"{method}: mixed acc+gyro C{C} - one sensor C{C}"))
        # label-only attackers
        for a, b, lab in [(("label-ts", "full"), ("random-Q", "full"), "label: Thompson (full) - random-Q"),
                          (("label-ts", "placement+dist"), ("random-Q", "full"), "label: Thompson (placement+dist) - random-Q"),
                          (("search-Q", "full"), ("label-ts", "full"), "label: score search - Thompson (full)"),
                          (("random-Q", "full"), ("random-1", "-"), "label: random-Q - random-1")]:
            con.append(contrast(cells, W, k(*a, exp="label"), k(*b, exp="label"), "asr", lab))
        for sname in d[(d.exp == "label") & (d.method == "surrogate") & (d.arch == arch)]["mode"].unique():
            con.append(contrast(cells, W, k("surrogate", sname, "label"), k("random-1", "-", "label"), "asr",
                                f"label: surrogate {sname} (1 query) - random-1"))
        # targeted: attacker-selected vs random, per target
        for t in sorted(d[(d.exp == "targeted") & (d.arch == arch)].target.unique()):
            con.append(contrast(cells, W, k("search-Q", "full", "targeted", target=t),
                                k("random-Q", "full", "targeted", target=t), "asr", f"targeted {t}: search - random-Q"))
        base = {m: k(m, mo, "defense", "", "baseline (k3)") for m, mo in
                [("random-1", "-"), ("transfer", "full"), ("search-Q", "full")]}
        for dname in d[(d.exp == "defense")].defense.unique():
            if dname in ("", "baseline (k3)"):
                continue
            for m, mo in [("random-1", "-"), ("transfer", "full"), ("search-Q", "full")]:
                con.append(contrast(cells, W, k(m, mo, "defense", "", dname), base[m], "adv_acc",
                                    f"defense {dname} - baseline, {m}"))
            con.append(contrast(cells, W, k("random-1", "-", "defense", "", dname), base["random-1"], "clean_acc",
                                f"defense {dname} - baseline, clean"))
    con = pd.DataFrame([c for c in con if c])
    con.to_csv(os.path.join(args.out, "bootstrap_contrasts.csv"), index=False)
    print("\n=== paired contrasts (difference, 95% CI, one-sided p = P(diff <= 0)) ===")
    print(fmt(con[["arch", "contrast", "metric", "mean", "lo", "hi", "seed_sd", "p_le0"]]).to_string(index=False))

    # ---------------- which activities are vulnerable ----------------
    m = d[(d.exp == "main") & d.method.isin(["random-1", "search-Q"]) & d["mode"].isin(["-", "full"])].copy()
    m["group"] = m.activity.map({a: g for g, acts in GROUPS.items() for a in acts})
    rows = []
    for (arch, method, grp), sub in m.groupby(["arch", "method", "group"]):
        c = cell_counts(sub.assign(exp="x", value="", defense="", pipeline="", mode="", target=""), users)
        (cell,) = c.values()
        pts, reps = replicate(cell, W, "asr")
        rows.append(row(pts, reps, arch=arch, method=method, group=grp, n_windows=int(len(sub) / len(cell))))
    by = pd.DataFrame(rows)
    by.to_csv(os.path.join(args.out, "bootstrap_by_activity.csv"), index=False)
    print("\n=== ASR by activity group (main, default threat model) ===")
    print(fmt(by[["arch", "method", "group", "n_windows", "mean", "lo", "hi"]]).to_string(index=False))
    succ = d[(d.exp == "main") & (d.method == "search-Q") & (d["mode"] == "full") & d.success]
    print("\n=== sensor chosen by successful search(full) bursts ===")
    print(pd.crosstab(succ.arch, succ.channels.str.split("_").str[0], normalize="index").round(3).to_string())
    succ = d[(d.exp == "mixed") & (d.method == "search-Q") & d.success]
    if len(succ):
        kind = np.where(succ.channels.str.contains(r"\+"), "acc+gyro",
                        np.where(succ.channels.str.startswith("acc"), "acc only", "gyro only"))
        print("\n=== channels chosen by successful search(full) bursts when mixing is allowed ===")
        print(pd.crosstab([succ.arch, succ.value.rename("C")], kind, normalize="index").round(3).to_string())
    print(f"\n-> {args.out}/bootstrap_metrics.csv, bootstrap_contrasts.csv, bootstrap_by_activity.csv")


if __name__ == "__main__":
    main()
