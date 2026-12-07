"""
train_classifiers.py -- train the compact classifiers (cnn, gru, feat) on CLEAN training subjects.

For every architecture (cnn, gru, feat) and every training-time median kernel k this writes
    models/<arch>_k<k>.pt
and appends clean test accuracy / macro-F1 for every TEST-time kernel to
    results/clean_accuracy.csv

Subject-separated throughout: the 9 official UCI test subjects are never seen in training;
3 of the 21 training subjects are held out for model selection (best validation macro-F1).

    python train_classifiers.py                               # cnn + gru + feat, k in {1, 3, 5, 9}
    python train_classifiers.py --seed 1 --models-dir models/seed1 --results results/clean_accuracy_seed1.csv
    python train_classifiers.py --archs cnn --median-ks 3 --epochs 5    # quick test
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from models import Pipeline, macro_f1, train_pipeline
from raw_windows import load_dataset, split

VAL_USERS = (25, 27, 30)          # held-out training subjects for model selection


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", nargs="+", default=["cnn", "gru", "feat"])
    ap.add_argument("--median-ks", nargs="+", type=int, default=[1, 3, 5, 9],
                    help="training-time median kernels (3 = UCI default = undefended baseline)")
    ap.add_argument("--test-ks", nargs="+", type=int, default=[1, 3, 5, 7, 9, 11])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results", default="results/clean_accuracy.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))

    d = load_dataset()
    assert not set(VAL_USERS) & set(d["test_users"].tolist())
    fit_users = [u for u in d["train_users"] if u not in VAL_USERS]
    tr, va, te = split(d, fit_users), split(d, VAL_USERS), split(d, d["test_users"])
    print(f"windows: fit {tr.sum()}  val {va.sum()}  test {te.sum()}", flush=True)

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.results), exist_ok=True)
    rows = []
    for arch in args.archs:
        for k in args.median_ks:
            path = os.path.join(args.models_dir, f"{arch}_k{k}.pt")
            t0 = time.time()
            if os.path.exists(path) and not args.overwrite:
                pipe = Pipeline.load(path)
                print(f"loaded {path}", flush=True)
            else:
                pipe = train_pipeline(arch, d["X"][tr], d["y"][tr], d["X"][va], d["y"][va], median_k=k,
                                      epochs=args.epochs, seed=args.seed,
                                      log=lambda s: print(s, flush=True))
                pipe.save(path)
                print(f"saved {path} ({time.time() - t0:.0f}s)", flush=True)
            for tk in sorted(set(args.test_ks) | {k}):
                p = pipe.with_median(tk)
                yhat = p.predict(d["X"][te])
                rows.append(dict(seed=args.seed, arch=arch, train_k=k, test_k=tk, acc=float(np.mean(yhat == d["y"][te])),
                                 macro_f1=macro_f1(d["y"][te], yhat), n_test=int(te.sum())))
                print(f"  test  train-k {k} test-k {tk:2d}: acc {rows[-1]['acc']:.4f}  "
                      f"macro-F1 {rows[-1]['macro_f1']:.4f}", flush=True)

    new = pd.DataFrame(rows)
    if os.path.exists(args.results):
        old = pd.read_csv(args.results)
        keys = ["seed", "arch", "train_k", "test_k"]
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["seed", "arch", "train_k", "test_k"]).to_csv(args.results, index=False)
    print(f"-> {args.results}")


if __name__ == "__main__":
    main()
