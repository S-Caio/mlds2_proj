"""
noise_variants.py -- which part of the burst does the damage? One perturbation draw per call, same burst positions and
random numbers as run_replicates.py, but the noise (or the perturbed signal) is modified:

    nomed    the median of each 25-sample burst is subtracted (per channel): spikes without offset
    offset   every sample of a burst is replaced by the burst's median: offset without spikes
    clip     the perturbed samples are limited to the sensor range (acc +-2 g, gyro +-10 rad/s): saturation
    none     unchanged; must reproduce the stored counts
    fclip    unchanged noise, but every feature limited to its training range (tabular models; scored with none)

    python noise_variants.py --task T [--filter REGEX]       T = 10 * part + seed (part 0-2, seed 0-9)

nomed, offset: accelerometer, alpha 1.5/1/0.75, beta +-1. none, clip: the 36 configs of mechanism_checks.py. Single axes.
Writes output/mechanism_check/variants/pred_seed<R>_part<P>.parquet (columns as in mechanism_checks.py + variant, user).
"""
import argparse
import os
import re
import shutil
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import featurize_perturbed as fz
import mechanism_checks as mc
import perturb_data as pdt
import run_replicates as rr

OUT = "output/mechanism_check/variants"
N_PARTS = 3
LIMIT = {"acc": 2.0, "gyro": 10.0}
_stable = pdt.stable_s0


def variant_noise(variant):
    def f(V, W, alpha, beta):
        eta = _stable(V, W, alpha, beta)
        b = eta.reshape(-1, pdt.GRID["burst_len"][0])            # one row per burst
        med = np.median(b, axis=1, keepdims=True)
        return {"nomed": b - med, "offset": np.broadcast_to(med, b.shape)}.get(variant, b).reshape(-1)
    return f


def tasks():
    skew = [j for j in mc.jobs() if j[0] == "acc" and j[2]["alpha"] in (1.5, 1.0, 0.75) and j[2]["beta"] != 0]
    return [(v, j) for v in ("nomed", "offset") for j in skew] + [(v, j) for v in ("none", "clip") for j in mc.jobs()]


def limit_signal(cdir, job):
    """Limit the perturbed samples (perturbed channels, inside bursts) to the sensor range, in place."""
    sensor, axes, _ = job
    cols = [pdt.AXIS_IDX[a] for a in axes]
    for name, g in pd.read_csv(os.path.join(cdir, "bursts.csv")).groupby("file"):
        p = os.path.join(cdir, "RawData", name)
        assert not os.path.islink(p)
        x = np.loadtxt(p)
        idx = np.concatenate([np.arange(s, e) for s, e in zip(g["start"], g["end"])])
        x[np.ix_(idx, cols)] = np.clip(x[np.ix_(idx, cols)], -LIMIT[sensor], LIMIT[sensor])
        np.savetxt(p, x, fmt=pdt.FLOAT_FMT)


def make(task):
    variant, job = task
    pdt._G["out_dir"] = os.path.join(TMP, variant)
    pdt.stable_s0 = variant_noise(variant)
    cid, _ = pdt.run_config(job)
    cdir = os.path.join(pdt._G["out_dir"], cid)
    if variant == "clip":
        limit_signal(cdir, job)
    fz.run_one(cdir)
    return variant, cdir


def _init(tmp, seed):
    global TMP
    TMP = tmp
    rr._init(tmp, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--filter", default=None, help="regex on <variant>/<config_id>; ignores the part")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    part, seed = divmod(args.task, 10)
    os.makedirs(args.out, exist_ok=True)
    todo = tasks()
    todo = [t for t in todo if re.search(args.filter, f"{t[0]}/{pdt.config_id(*t[1])}")] if args.filter else todo[part::N_PARTS]
    t0, rows = time.time(), []
    with tempfile.TemporaryDirectory(prefix="har_var_") as tmp:
        tmp = os.path.realpath(tmp)
        with Pool(args.jobs, initializer=_init, initargs=(tmp, seed)) as pool:              # fork before torch threads
            done = pool.imap_unordered(make, todo)
            import evaluate_perturbed as ep
            ev = ep.Evaluator(nn_archs=rr.NN_ARCHS)
            import glob
            from har_utils import invert_minmax
            ref = pd.concat([pd.read_parquet(p) for p in glob.glob(f"output/replicates/full/counts_seed{seed}_set*.parquet")])
            ref = ref[ref.group == "hit"].groupby(["config_id", "arch", "model_seed"])[["cc", "flip"]].sum()
            full = pd.read_parquet(ep.FEATURES)
            Xtr = invert_minmax(full[~full.user_Id.isin(ev.users)], ev.scaler)[ev.cols].to_numpy(np.float64)
            lo, hi = Xtr.min(0), Xtr.max(0)
            for i, (variant, cdir) in enumerate(done, 1):
                m = ep.config_meta(cdir)

                def add(name, arch, s, y, c, p, u):
                    g = pd.DataFrame(dict(user=u, y=y + 1, clean=c + 1, pred=p + 1)).value_counts().rename("n").reset_index()
                    rows.append(g.assign(arch=arch, model_seed=s, variant=name, config_id=m["config_id"], draw=seed,
                                         sensor=m["sensor"], axis=m["axes"], alpha=m["alpha"], beta=m["beta"]))
                for fam, arch, s, y, c, p, masks, users in ev.predict(cdir):
                    h = masks["hit"]
                    cc, flip = int((h & (c == y)).sum()), int((h & (c == y) & (p != y)).sum())
                    want = tuple(ref.loc[(m["config_id"], arch, s)])
                    assert cc == want[0] and (variant != "none" or flip == want[1]), f"{cdir} {arch} {s} differs"
                    add(variant, arch, s, y[h], c[h], p[h], users[h])
                if variant == "none":
                    f = pd.read_parquet(os.path.join(cdir, "features", "har_features_scaled.parquet"))
                    hit, _ = ep.groups(ev.fwin, pd.read_csv(os.path.join(cdir, "bursts.csv")))
                    Q = np.clip(invert_minmax(f, ev.scaler)[ev.cols].to_numpy(np.float64)[hit], lo, hi).astype(np.float32)
                    for (arch, s), mdl in ev.tab.items():
                        add("fclip", arch, s, ev.y_tab[hit], ev.tab_clean[(arch, s)][hit], mdl.predict(Q), ev.fwin[hit, 1])
                shutil.rmtree(cdir)
                print(f"[{i}/{len(todo)}] {variant} {m['config_id']} ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(rows).to_parquet(f"{args.out}/pred_seed{seed}_part{part}.parquet", index=False)


if __name__ == "__main__":
    main()
