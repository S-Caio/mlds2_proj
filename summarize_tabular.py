"""
summarize_tabular.py -- clean test accuracy / macro-F1 of the tabular models (train_tabular.py), next to the
raw-window NNs' undefended baseline (train_classifiers.py: variant "", train_k = test_k = 3).

    python summarize_tabular.py --nn-dir <folder with Noam's clean_accuracy_seed*.csv and clean_accuracy_fold*.csv>

Prints, per model: official split (mean +- sd over seeds 0..2) and 5-fold subject CV (mean +- sd over
folds of the seed-mean). Writes output/tabular/results/clean_summary.csv.
"""
import argparse
import glob
import os

import pandas as pd

TAB = "output/tabular/results/clean_accuracy_tabular.csv"


def load_nn(nn_dir):
    files = sorted(glob.glob(os.path.join(nn_dir, "clean_accuracy_*.csv")))
    if not files:
        return pd.DataFrame()
    nn = pd.concat([pd.read_csv(f, keep_default_na=False, dtype={"variant": str}) for f in files])
    nn = nn[(nn["variant"] == "") & (nn["train_k"] == 3) & (nn["test_k"] == 3)].copy()
    nn["family"] = "raw-window NN"
    return nn


def summarize(df):
    out = []
    for (fam, arch), g in df.groupby(["family", "arch"], sort=False):
        off = g[g["fold"] == -1]
        cv = g[g["fold"] >= 0].groupby("fold")[["acc", "macro_f1"]].mean()     # seed-mean per fold
        out.append(dict(family=fam, arch=arch,
                        official_acc=off["acc"].mean(), official_acc_sd=off["acc"].std(),
                        official_f1=off["macro_f1"].mean(), official_f1_sd=off["macro_f1"].std(),
                        n_seeds=off["seed"].nunique(),
                        cv_acc=cv["acc"].mean(), cv_acc_sd=cv["acc"].std(),
                        cv_f1=cv["macro_f1"].mean(), cv_f1_sd=cv["macro_f1"].std(), n_folds=len(cv)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tabular", default=TAB)
    ap.add_argument("--nn-dir", default=None)
    ap.add_argument("--out", default="output/tabular/results/clean_summary.csv")
    args = ap.parse_args()

    tab = pd.read_csv(args.tabular, keep_default_na=False, dtype={"variant": str})
    tab["family"] = "561 features"
    df = pd.concat([tab, load_nn(args.nn_dir)] if args.nn_dir else [tab], ignore_index=True)
    s = summarize(df)
    s.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    fmt = lambda m, sd: f"{m:.3f} ± {sd:.3f}" if pd.notna(sd) else f"{m:.3f}"
    show = pd.DataFrame({
        "family": s["family"], "model": s["arch"],
        "official acc": [fmt(a, b) for a, b in zip(s.official_acc, s.official_acc_sd)],
        "official macro-F1": [fmt(a, b) for a, b in zip(s.official_f1, s.official_f1_sd)],
        "CV acc": [fmt(a, b) for a, b in zip(s.cv_acc, s.cv_acc_sd)],
        "CV macro-F1": [fmt(a, b) for a, b in zip(s.cv_f1, s.cv_f1_sd)],
    })
    print(show.to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
