"""
featurize_perturbed.py -- build features for every perturbed config.

For each perturbed_data/<cid>/ this writes
    perturbed_data/<cid>/features/har_features_scaled.parquet   (test subjects only)
scaled with the ONE global scaler saved by the clean run (output/scaler_minmax.csv, fitted on all
training-subject rows pooled). Raw features: har_utils.invert_minmax(df, har_utils.load_scaler(...)).
Training subjects are never perturbed, so their features are the clean ones in
output/har_features_scaled.parquet.

Requires the clean run first (python process_data_fixed.py -> output/scaler_minmax.csv).

    python featurize_perturbed.py --jobs 8                       # everything
    python featurize_perturbed.py --task-id 3 --n-tasks 24       # one SLURM array slice
    python featurize_perturbed.py --filter '^acc_X__' --jobs 4
"""
import argparse
import os
import re
import time
from glob import glob
from multiprocessing import Pool

from har_utils import apply_minmax, load_scaler, write_features
from process_data_fixed import build_features

_REF = {}


def _init(scaler_path):
    _REF["scaler"] = load_scaler(scaler_path)


def run_one(cdir):
    fdir = os.path.join(cdir, "features")
    done = os.path.join(fdir, "har_features_scaled.parquet")   # written atomically = completion marker
    if os.path.exists(done):
        return cdir, "skipped", 0.0
    t0 = time.time()
    Dataset = build_features(os.path.join(cdir, "RawData"), users="test")
    os.makedirs(fdir, exist_ok=True)
    write_features(apply_minmax(Dataset, _REF["scaler"]), done)
    return cdir, "done", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perturbed-dir", default="perturbed_data")
    ap.add_argument("--scaler", default="output/scaler_minmax.csv")
    ap.add_argument("--filter", default=None, help="regex on config_id")
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = ap.parse_args()

    assert os.path.exists(args.scaler), f"{args.scaler} missing: run process_data_fixed.py first"
    cdirs = sorted(os.path.dirname(p) for p in glob(os.path.join(args.perturbed_dir, "*", "config.json")))
    if args.filter:
        cdirs = [c for c in cdirs if re.search(args.filter, os.path.basename(c))]
    cdirs = cdirs[args.task_id::args.n_tasks]
    print(f"task {args.task_id}/{args.n_tasks}: {len(cdirs)} configs, {args.jobs} workers", flush=True)

    t0 = time.time()
    with Pool(args.jobs, initializer=_init, initargs=(args.scaler,)) as pool:
        for i, (cdir, status, dt) in enumerate(pool.imap_unordered(run_one, cdirs), 1):
            print(f"[{i}/{len(cdirs)}] {status:7s} {os.path.basename(cdir)} ({dt:.0f}s, total {time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
