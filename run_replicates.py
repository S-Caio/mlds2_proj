"""
run_replicates.py -- repeat the perturbation experiment with new burst positions and noise draws, keeping
only the results.

One replicate = one value of --seed in perturb_data.py. For every config: perturb the raw data in a
temporary folder on the compute node, compute the features, score the clean-trained models, delete the
data. Everything random is derived from the seed, so any replicate can be regenerated exactly with
    python perturb_data.py --seed R --filter '^<config_id>$' --out-dir <some folder>
Replicate 0 is the stored run in perturbed_data/caio. Within a replicate all alpha/beta share the same burst
positions and underlying random numbers (paired comparisons), exactly as in perturb_data.py.

    sbatch run_replicates.sh                           # pilot: 16 configs, seeds 0-9 (one array task per seed)
    sbatch --array=0-119 run_replicates.sh --grid full --by-channels
                                                       # full grid, seeds 0-9: task = 10 * channel set + seed
    sbatch run_replicates.sh --grid beta0              # beta = 0 at alpha < 2 (72 configs), seeds 0-9
    python run_replicates.py --seed 0 --filter '^acc_X__a1_b1_' --jobs 1      # quick test

Writes to output/replicates/<grid>/ :
    counts_seed<R>.parquet  per config x model x training seed x test subject x window group:
                            n windows, cc = correct on clean input, flip = of those, wrong after perturbation
                            (ASR = sum flip / sum cc; per subject so that subjects can be resampled later)
    (with --by-channels: counts_seed<R>_set<K>.parquet and run_seed<R>_set<K>.json, K = channel set 0-11)
    bursts_seed<R>.csv      burst positions (the same for every config of a replicate)
    run_seed<R>.json        configs, seed, git commit, code hashes, package versions
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import featurize_perturbed as fz
import perturb_data as pdt

RAW = "dataset/RawData"
SCALER = "output/scaler_minmax.csv"
OUT = "output/replicates"
CODE = ["perturb_data.py", "featurize_perturbed.py", "process_data_fixed.py", "har_utils.py",
        "evaluate_perturbed.py", "raw_windows.py", "models.py", "run_replicates.py"]
NN_ARCHS = ["cnn", "gru"]                                  # the raw-data MLP is not in the report

# pilot: one single channel and one pair per sensor, at the ends and the middle of the alpha range
PILOT_CHANNELS = [("acc", ("X",)), ("acc", ("Y", "Z")), ("gyro", ("X",)), ("gyro", ("Y", "Z"))]
PILOT_POINTS = [(2.0, 0.0), (1.0, -1.0), (1.0, 1.0), (0.5, 1.0)]


def select(grid):
    if grid == "beta0":        # symmetric noise, not in the full grid; same seeds -> paired with its draws
        pdt.GRID["beta"] = [0.0]
        return [j for j in pdt.build_grid() if j[2]["alpha"] < 2]
    jobs = pdt.build_grid()
    if grid == "pilot":
        jobs = [(s, a, p) for s, a, p in jobs
                if (s, a) in PILOT_CHANNELS and (p["alpha"], p["beta"]) in PILOT_POINTS]
        assert len(jobs) == len(PILOT_CHANNELS) * len(PILOT_POINTS)
    return jobs


def _init(tmp, seed):
    pdt._init(RAW, tmp, seed, pdt.load_subjects("dataset/Test/subject_id_test.txt"), True)
    fz._init(SCALER)


def make_config(job):
    cid, _ = pdt.run_config(job)
    cdir = os.path.join(pdt._G["out_dir"], cid)
    fz.run_one(cdir)
    return cdir


def provenance(args, jobs):
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    import scipy, sklearn, torch, xgboost
    return dict(seed=args.seed, grid=args.grid, configs=[pdt.config_id(*j) for j in jobs],
                git_commit=git("rev-parse", "HEAD"),
                uncommitted_code=[f for f in CODE if git("status", "--porcelain", "--", f)],
                code_sha256={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in CODE},
                versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                              scipy=scipy.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                              xgboost=xgboost.__version__),
                host=platform.node(), command=" ".join(sys.argv))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), help="replicate")
    ap.add_argument("--grid", choices=["pilot", "full", "beta0"], default="pilot")
    ap.add_argument("--filter", default=None, help="regex on config_id")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--out", default=None, help=f"default: {OUT}/<grid>")
    ap.add_argument("--by-channels", action="store_true",
                    help="split the grid by channel set: --seed (the array index) = 10 * set + seed, seeds 0-9")
    args = ap.parse_args()
    part = None
    if args.by_channels:
        part, args.seed = divmod(args.seed, 10)
    out = args.out or os.path.join(OUT, args.grid)
    os.makedirs(out, exist_ok=True)

    jobs = select(args.grid)
    if args.filter:
        jobs = [j for j in jobs if re.search(args.filter, pdt.config_id(*j))]
    if part is not None:
        sets = pdt.channel_sets()
        jobs = [j for j in jobs if (j[0], j[1]) == sets[part]]
    name = f"seed{args.seed}" + (f"_set{part:02d}" if part is not None else "")
    assert jobs, "no configs selected"
    print(f"replicate seed {args.seed}: {len(jobs)} configs, {args.jobs} workers", flush=True)

    t0 = time.time()
    rows, ref_bursts = [], None
    with tempfile.TemporaryDirectory(prefix="har_rep_") as tmp:
        tmp = os.path.realpath(tmp)
        with Pool(args.jobs, initializer=_init, initargs=(tmp, args.seed)) as pool:   # fork before torch threads
            done = pool.imap_unordered(make_config, jobs)
            from evaluate_perturbed import Evaluator, config_meta
            ev = Evaluator(nn_archs=NN_ARCHS)
            for i, cdir in enumerate(done, 1):
                meta = config_meta(cdir)
                b = pd.read_csv(os.path.join(cdir, "bursts.csv"))[["exp", "user", "start", "end"]]
                assert ref_bursts is None or b.equals(ref_bursts), "burst positions differ between configs"
                ref_bursts = b
                for family, arch, s, y, clean_pred, pert_pred, masks, users in ev.predict(cdir):
                    cc = clean_pred == y
                    flip = cc & (pert_pred != y)
                    for g, m in masks.items():
                        for u in np.unique(users):
                            k = m & (users == u)
                            rows.append(dict(meta, replicate=args.seed, family=family, arch=arch, model_seed=s,
                                             user=u, group=g, n=int(k.sum()), cc=int((cc & k).sum()),
                                             flip=int((flip & k).sum())))
                shutil.rmtree(cdir)                                    # results kept, data dropped
                print(f"[{i}/{len(jobs)}] {meta['config_id']} ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_parquet(os.path.join(out, f"counts_{name}.parquet"), index=False)
    if not part:                                               # same for every channel set
        ref_bursts.to_csv(os.path.join(out, f"bursts_seed{args.seed}.csv"), index=False)
    with open(os.path.join(out, f"run_{name}.json"), "w") as f:
        json.dump(provenance(args, jobs), f, indent=2)
    print(f"-> {out}/*_{name}.*  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
