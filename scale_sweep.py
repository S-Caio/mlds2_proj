"""
scale_sweep.py -- noise scale relative to each channel's normal variation: gamma = k * sigma_c, with sigma_c the standard
deviation of the clean raw signal of channel c over all recordings of the training subjects. No clipping by default;
with --limit the perturbed samples are limited to the sensor range (acc +-2 g, gyro +-10 rad/s).

Grid: k {0.1, 0.3, 1, 3, 10} x alpha 2 .. 0.5 x beta {0, +-0.6, +-0.8, +-1} (one config at alpha = 2) x 6 single axes.
Burst positions and random numbers are those of run_replicates.py, so a draw is paired across k, alpha and beta.

    python scale_sweep.py --task T      T = 30 * seed + 6 * (index of k) + channel (0-5); seeds 0-2 = tasks 0-89
    python scale_sweep.py --check       gamma = 1 must reproduce the stored counts of draw 0; also runs the extreme k

Add --limit to either call for the sensor-limited sweep (its check compares with the "clip" runs of noise_variants.py).

Writes output/scale_sweep/ (with --limit: output/scale_sweep_limit/) pred_seed<R>_k<k>_<sensor>_<axis>.parquet: number of hit windows per
user x true class x clean prediction x prediction x model x training seed x config.
"""
import argparse
import glob
import os
import shutil
import tempfile
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

import featurize_perturbed as fz
import noise_variants as nv
import perturb_data as pdt
import run_replicates as rr

OUT = "output/scale_sweep"
LIMIT = False
K = [0.1, 0.3, 1.0, 3.0, 10.0]
BETA = [-1.0, -0.8, -0.6, 0.0, 0.6, 0.8, 1.0]


def sigmas():
    test = set(pdt.load_subjects("dataset/Test/subject_id_test.txt"))
    _, _, recs = pdt.load_raw(rr.RAW)
    return {(s, a): v for s in pdt.SENSORS
            for a, v in zip("XYZ", np.concatenate([np.loadtxt(f[s]) for (_, u), f in sorted(recs.items())
                                                   if u not in test]).std(axis=0))}


def make(task):
    k, job = task
    cid, _ = pdt.run_config(job)
    cdir = os.path.join(pdt._G["out_dir"], cid)
    if LIMIT:
        nv.limit_signal(cdir, job)
    fz.run_one(cdir)
    return k, cdir


def main():
    global OUT, LIMIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", action="store_true", help="limit the perturbed samples to the sensor range")
    args = ap.parse_args()
    LIMIT, OUT = args.limit, OUT + "_limit" * args.limit
    os.makedirs(OUT, exist_ok=True)
    pdt.GRID["beta"] = BETA
    grid = [j for j in pdt.build_grid(1)]
    if args.check:
        seed, name, sig = 0, "check", sigmas()
        pd.Series(sig).rename_axis(["sensor", "axis"]).rename("sigma").to_csv(f"{OUT}/sigma.csv")
        pick = [("acc", "X", 2.0, 0.0), ("acc", "X", 1.0, 1.0), ("gyro", "Z", 0.5, 1.0 if LIMIT else -1.0)]
        sel = [j for j in grid if (j[0], j[1][0], j[2]["alpha"], j[2]["beta"]) in pick]
        assert len(sel) == 3
        todo = [(0.0, j) for j in sel]                                                # k = 0 marks gamma = 1 raw unit
        todo += [(k, (s, a, dict(p, scale=k * sig[s, a[0]]))) for s, a, p in sel for k in (K[0], K[-1])]
    else:
        seed, r = divmod(args.task, 30)
        ki, c = divmod(r, 6)
        k, (sensor, axes) = K[ki], pdt.channel_sets(1)[c]
        sig = pd.read_csv(f"{OUT}/sigma.csv").set_index(["sensor", "axis"]).sigma
        todo = [(k, (s, a, dict(p, scale=k * sig[s, a[0]]))) for s, a, p in grid if (s, a) == (sensor, axes)]
        assert len(todo) == 43
        name = f"seed{seed}_k{k:g}_{sensor}_{axes[0]}"
    t0, rows = time.time(), []
    with tempfile.TemporaryDirectory(prefix="har_sweep_") as tmp:
        tmp = os.path.realpath(tmp)
        with get_context("fork").Pool(args.jobs, initializer=rr._init, initargs=(tmp, seed)) as pool:   # before torch threads
            done = pool.imap_unordered(make, todo)
            import evaluate_perturbed as ep
            ev = ep.Evaluator(nn_archs=rr.NN_ARCHS)
            ref = pd.concat([pd.read_parquet(p) for p in glob.glob(f"output/replicates/full/counts_seed{seed}_set*.parquet")])
            ref = ref[ref.group == "hit"].groupby(["sensor", "axes", "alpha", "beta", "arch", "model_seed"])[["cc", "flip"]].sum()
            if LIMIT and args.check:                                   # gamma = 1 with the limit: the "clip" variant, draw 0
                v = pd.concat([pd.read_parquet(p) for p in glob.glob(f"{nv.OUT}/pred_seed{seed}_part*.parquet")])
                v = v[v.variant == "clip"].rename(columns={"axis": "axes"})
                v = v.assign(cc=v.n.where(v.clean == v.y, 0), flip=v.n.where((v.clean == v.y) & (v.pred != v.y), 0))
                ref = v.groupby(ref.index.names)[["cc", "flip"]].sum()
            for i, (k, cdir) in enumerate(done, 1):
                m = ep.config_meta(cdir)
                for _, arch, s, y, c, p, masks, users in ev.predict(cdir):
                    h = masks["hit"]
                    cc, flip = int((h & (c == y)).sum()), int((h & (c == y) & (p != y)).sum())
                    want = ref.loc[(m["sensor"], m["axes"], m["alpha"], m["beta"] if m["beta"] else (0.0 if m["alpha"] == 2 else 1.0),
                                    arch, s)]
                    assert cc == want.cc and (k or flip == want.flip), f"{cdir} {arch} {s}: {cc} {flip} {tuple(want)}"
                    g = pd.DataFrame(dict(user=users[h], y=y[h] + 1, clean=c[h] + 1, pred=p[h] + 1)).value_counts().rename("n")
                    rows.append(g.reset_index().assign(arch=arch, model_seed=s, replicate=seed, k=k, sensor=m["sensor"],
                                                       axes=m["axes"], alpha=m["alpha"], beta=m["beta"]))
                    if args.check:
                        print(f"k={k:<4g} {m['sensor']} {m['axes']} a{m['alpha']} b{m['beta']} {arch} {s}: ASR {100 * flip / cc:.1f}")
                shutil.rmtree(cdir)
                print(f"[{i}/{len(todo)}] k={k:g} {m['config_id']} ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(rows).to_parquet(f"{OUT}/pred_{name}.parquet", index=False)
    print("done", name)


if __name__ == "__main__":
    main()
