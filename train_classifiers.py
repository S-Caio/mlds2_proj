"""
train_classifiers.py -- train the compact classifiers (cnn, gru, feat) on CLEAN training subjects.

For every architecture (cnn, gru, feat) and every training-time median kernel k this writes
    models/<arch>_k<k>.pt
and appends clean test accuracy / macro-F1 for every TEST-time kernel to
    results/clean_accuracy.csv

Subject-separated throughout: the test subjects are never seen in training; 3 training subjects are
held out for model selection (best validation macro-F1). --fold -1 (default) = official UCI split
(9 test subjects); --fold 0..4 = subject cross-validation folds (6 test subjects each, raw_windows.fold_split).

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
from raw_windows import fold_split, load_dataset, split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", nargs="+", default=["cnn", "gru", "feat"])
    ap.add_argument("--median-ks", nargs="+", type=int, default=[1, 3, 5, 9],
                    help="training-time median kernels (3 = UCI default = undefended baseline)")
    ap.add_argument("--test-ks", nargs="+", type=int, default=[1, 3, 5, 7, 9, 11])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = official split, 0..4 = CV fold")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results", default="results/clean_accuracy.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))

    d = load_dataset()
    fit_users, val_users, test_users = fold_split(d, args.fold)
    tr, va, te = split(d, fit_users), split(d, val_users), split(d, test_users)
    print(f"fold {args.fold}: test subjects {test_users}, val {val_users}", flush=True)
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
                rows.append(dict(fold=args.fold, seed=args.seed, arch=arch, train_k=k, test_k=tk, acc=float(np.mean(yhat == d["y"][te])),
                                 macro_f1=macro_f1(d["y"][te], yhat), n_test=int(te.sum())))
                print(f"  test  train-k {k} test-k {tk:2d}: acc {rows[-1]['acc']:.4f}  "
                      f"macro-F1 {rows[-1]['macro_f1']:.4f}", flush=True)

    new = pd.DataFrame(rows)
    if os.path.exists(args.results):
        old = pd.read_csv(args.results)
        if "fold" not in old:
            old.insert(0, "fold", -1)
        keys = ["fold", "seed", "arch", "train_k", "test_k"]
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["fold", "seed", "arch", "train_k", "test_k"]).to_csv(args.results, index=False)
    print(f"-> {args.results}")


if __name__ == "__main__":
    main()
