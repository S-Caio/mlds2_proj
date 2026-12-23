"""
mechanism_checks.py -- why do the models fail? One perturbation draw per call (regenerated as in run_replicates.py).

    python mechanism_checks.py --seed R [--filter REGEX]

Single-axis configs: accelerometer, alpha 1.5/1/0.75, beta +-1 (asymmetry by posture) and both sensors,
alpha 2/1.5/1/0.5, beta 1 (clipping, RBF default class). Hit windows only. Writes to output/mechanism_check/draws/:
    pred_seed<R>.parquet  window counts per config x model x training seed x version x true, clean and perturbed class
                          (version: raw, or clipped = every feature limited to its training range; tabular only)
    rbf_seed<R>.parquet   per config: largest RBF kernel value to any support vector (median, share < 1e-3)
Every config is checked against the stored counts of the same draw (output/replicates/full).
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

import perturb_data as pdt
import run_replicates as rr

OUT = "output/mechanism_check/draws"


def jobs():
    want = {("acc", a, b) for a in (1.5, 1.0, 0.75) for b in (1.0, -1.0)}
    want |= {(s, a, 1.0) for s in ("acc", "gyro") for a in (1.5, 1.0, 0.5)} | {(s, 2.0, 0.0) for s in ("acc", "gyro")}
    return [j for j in pdt.build_grid() if len(j[1]) == 1 and (j[0], j[2]["alpha"], j[2]["beta"]) in want]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--filter", default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    todo = [j for j in jobs() if not args.filter or re.search(args.filter, pdt.config_id(*j))]
    assert todo
    t0, rows, rbf = time.time(), [], []
    with tempfile.TemporaryDirectory(prefix="har_mech_") as tmp:
        tmp = os.path.realpath(tmp)
        with Pool(args.jobs, initializer=rr._init, initargs=(tmp, args.seed)) as pool:      # fork before torch threads
            done = pool.imap_unordered(rr.make_config, todo)
            import glob
            import evaluate_perturbed as ep
            from har_utils import invert_minmax
            ev = ep.Evaluator(nn_archs=rr.NN_ARCHS)
            full = pd.read_parquet(ep.FEATURES)
            Xtr = invert_minmax(full[~full.user_Id.isin(ev.users)], ev.scaler)[ev.cols].to_numpy(np.float64)
            lo, hi = Xtr.min(0), Xtr.max(0)
            ref = pd.concat([pd.read_parquet(p) for p in glob.glob(f"output/replicates/full/counts_seed{args.seed}_set*.parquet")])
            ref = ref[ref.group == "hit"].groupby(["config_id", "arch", "model_seed"])[["cc", "flip"]].sum()
            svc = ev.tab[("svm_rbf", 0)]
            sv = svc[1].support_vectors_
            for i, cdir in enumerate(done, 1):
                meta = ep.config_meta(cdir)
                cid = meta["config_id"]
                key = dict(config_id=cid, sensor=meta["sensor"], axis=meta["axes"], alpha=meta["alpha"], beta=meta["beta"],
                           draw=args.seed)

                def add(arch, s, version, y, c, p):
                    g = pd.DataFrame(dict(y=y + 1, clean=c + 1, pred=p + 1)).value_counts().rename("n").reset_index()
                    rows.append(g.assign(arch=arch, model_seed=s, version=version, **key))
                for fam, arch, s, y, c, p, masks, users in ev.predict(cdir):
                    h = masks["hit"]
                    got = (int((h & (c == y)).sum()), int((h & (c == y) & (p != y)).sum()))
                    assert got == tuple(ref.loc[(cid, arch, s)]), f"{cid} {arch} {s}: {got} differs from the stored run"
                    add(arch, s, "raw", y[h], c[h], p[h])
                f = pd.read_parquet(os.path.join(cdir, "features", "har_features_scaled.parquet"))
                hit, _ = ep.groups(ev.fwin, pd.read_csv(os.path.join(cdir, "bursts.csv")))
                P = np.clip(invert_minmax(f, ev.scaler)[ev.cols].to_numpy(np.float64), -1e30, 1e30)[hit]
                Q = np.clip(P, lo, hi).astype(np.float32)
                for (arch, s), m in ev.tab.items():
                    add(arch, s, "clipped", ev.y_tab[hit], ev.tab_clean[(arch, s)][hit], m.predict(Q))
                Z = svc[0].transform(P.astype(np.float32)).astype(np.float64)
                d2 = (Z ** 2).sum(1)[:, None] + (sv ** 2).sum(1)[None] - 2 * Z @ sv.T
                k = np.exp(-svc[1]._gamma * np.maximum(d2.min(1), 0))
                rbf.append(dict(key, kmax_median=np.median(k), kmax_tiny=(k < 1e-3).mean()))
                shutil.rmtree(cdir)
                print(f"[{i}/{len(todo)}] {cid} ok ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(rows).to_parquet(f"{args.out}/pred_seed{args.seed}.parquet", index=False)
    pd.DataFrame(rbf).to_parquet(f"{args.out}/rbf_seed{args.seed}.parquet", index=False)


if __name__ == "__main__":
    main()
