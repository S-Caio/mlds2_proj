"""
train_tabular.py -- tabular classifiers on OUR 561 HAPT features (process_data_fixed.py), trained on CLEAN
training subjects and tested on CLEAN test subjects.

Same protocol as Noam's train_classifiers.py (threat-model-attacks branch) for the raw-window NNs, so the
numbers are directly comparable:
    * subject split: fold_split() below reproduces raw_windows.fold_split exactly.
      --fold -1 = official UCI split (21 train / 9 test subjects; subjects 25, 27, 30 of the training set
      held out for model selection); --fold 0..4 = subject CV folds (6 test subjects each, 3 validation
      subjects drawn from the other 24).
    * models are fit on the 'fit' subjects only; hyperparameters (and XGBoost's number of trees) are
      chosen on validation macro-F1; the selected model is evaluated once on the test subjects.
    * --seed changes the model's randomness only (the split is fixed), like for the NNs.
    * results rows have the same columns as results/clean_accuracy.csv (+ a few extra).

Input: output/har_features_scaled.parquet is min-max scaled with ONE scaler fitted on the official
training subjects. We invert it to raw features, and every model carries its own scaler fitted on the
fit subjects of its split (StandardScaler, like the NNs' per-channel standardisation). So no statistics of
test subjects leak in CV folds, and a saved model takes RAW features: perturbed features can later be
inverted with the same output/scaler_minmax.csv and fed to it unchanged.

Classifiers (arch):
    svm_rbf    : SVC, RBF kernel, grid over C (gamma='scale')
    svm_linear : LinearSVC, grid over C
    xgb        : XGBoost, grid over max_depth / learning rate, early stopping on validation log-loss
    rf         : random forest, grid over max_features
    logreg     : multinomial logistic regression, grid over C
    mlp        : MLP (ReLU, Adam), grid over hidden layers / L2 alpha; early stopping on a random 10% of
                 the fit windows (sklearn's internal split), model selection still on validation subjects

    python train_tabular.py                          # official split, seed 0, all archs
    python train_tabular.py --fold 2 --seed 1
    python train_tabular.py --archs svm_rbf --quick  # smoke test (smallest grid)

Writes output/tabular/models/<split>/seed<S>/<arch>.joblib and
       output/tabular/results/clean_accuracy_tabular.csv (one row per dataset/fold/seed/arch; re-runs replace).
"""
import argparse
import itertools
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

from har_utils import invert_minmax, load_scaler

FEATURES = "output/har_features_scaled.parquet"
SCALER = "output/scaler_minmax.csv"
TRAIN_SUBJECTS = "dataset/Train/subject_id_train.txt"
TEST_SUBJECTS = "dataset/Test/subject_id_test.txt"
OUT = "output/tabular"
N_FOLDS = 5
N_VAL = 3
OFFICIAL_VAL_USERS = (25, 27, 30)
N_CLASSES = 12
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
                  "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"]
# the feature pipeline (har_utils.CFG) applies a median filter of kernel 3 = the NNs' train_k/test_k 3
MEDIAN_K = 3


# ----------------------------------------------------------------------------- split (= raw_windows.py)
def load_subjects(path):
    return sorted(set(np.loadtxt(path, dtype=int).ravel().tolist()))


def fold_split(fold=-1, user_ids=tuple(range(1, 31)), seed=0):
    """(fit, val, test) subjects; identical to raw_windows.fold_split for dataset 'hapt'."""
    if fold < 0:
        train, test = load_subjects(TRAIN_SUBJECTS), load_subjects(TEST_SUBJECTS)
        val = list(OFFICIAL_VAL_USERS)
    else:
        assert 0 <= fold < N_FOLDS
        perm = np.random.default_rng(seed).permutation(sorted(int(u) for u in user_ids))
        test = sorted(perm[fold::N_FOLDS].tolist())
        train = [int(u) for u in perm if u not in test]
        val = sorted(np.random.default_rng([seed, fold]).choice(train, N_VAL, replace=False).tolist())
    fit = sorted(u for u in train if u not in val)
    assert not (set(fit) | set(val)) & set(test)
    return fit, sorted(val), sorted(test)


# ----------------------------------------------------------------------------- models
def grid(arch, quick=False):
    g = {
        # first grids (C 1..100 / 0.01..1) mostly chose an edge value: widened on 15 Dec 2026
        "svm_rbf": dict(C=[1, 10, 100, 300, 1000, 3000, 10000]),
        "svm_linear": dict(C=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1]),
        "xgb": dict(max_depth=[4, 6], learning_rate=[0.1, 0.05]),
        "rf": dict(max_features=["sqrt", 0.1]),
        "logreg": dict(C=[0.1, 1, 10]),
        "mlp": dict(hidden=[(256,), (256, 128)], alpha=[1e-4, 1e-2]),
    }[arch]
    if quick:
        g = {k: v[:1] for k, v in g.items()}
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def make_model(arch, params, seed, n_jobs):
    if arch == "svm_rbf":
        clf = SVC(kernel="rbf", gamma="scale", C=params["C"], random_state=seed)
    elif arch == "svm_linear":
        clf = LinearSVC(C=params["C"], max_iter=20000, random_state=seed)
    elif arch == "logreg":
        clf = LogisticRegression(C=params["C"], max_iter=5000)
    elif arch == "rf":
        clf = RandomForestClassifier(n_estimators=500, max_features=params["max_features"],
                                     n_jobs=n_jobs, random_state=seed)
    elif arch == "xgb":
        clf = XGBClassifier(n_estimators=2000, early_stopping_rounds=50, eval_metric="mlogloss",
                            max_depth=params["max_depth"], learning_rate=params["learning_rate"],
                            subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                            n_jobs=n_jobs, random_state=seed)
    elif arch == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=params["hidden"], alpha=params["alpha"], max_iter=500,
                            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                            random_state=seed)
    else:
        raise ValueError(arch)
    return make_pipeline(StandardScaler(), clf)


def fit_model(model, arch, X_fit, y_fit, X_val, y_val):
    if arch == "xgb":
        # early stopping needs the validation set in the scaler's space
        sc = model.named_steps["standardscaler"].fit(X_fit)
        model.named_steps["xgbclassifier"].fit(sc.transform(X_fit), y_fit,
                                               eval_set=[(sc.transform(X_val), y_val)], verbose=False)
    else:
        model.fit(X_fit, y_fit)
    return model


def macro_f1(y, yhat):
    """Macro-F1 over the classes present in y or yhat (= models.macro_f1 of the NN code)."""
    labels = np.union1d(y, yhat)
    return float(f1_score(y, yhat, labels=labels, average="macro", zero_division=0))


# ----------------------------------------------------------------------------- main
def load_features(features=FEATURES, scaler=SCALER):
    df = pd.read_parquet(features)
    raw = invert_minmax(df, load_scaler(scaler))
    cols = [c for c in raw.columns if c not in ("activity_Id", "user_Id")]
    assert len(cols) == 561, len(cols)
    X = raw[cols].to_numpy(np.float32)
    y = raw["activity_Id"].to_numpy(int) - 1
    user = raw["user_Id"].to_numpy(int)
    return X, y, user, cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", nargs="+", default=["svm_rbf", "svm_linear", "xgb", "rf", "logreg", "mlp"])
    ap.add_argument("--fold", type=int, default=-1, help="-1 = official split, 0..4 = CV fold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default=FEATURES)
    ap.add_argument("--scaler", default=SCALER)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--quick", action="store_true", help="smallest grid (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    X, y, user, cols = load_features(args.features, args.scaler)
    fit_u, val_u, test_u = fold_split(args.fold, user_ids=np.unique(user))
    fi, va, te = np.isin(user, fit_u), np.isin(user, val_u), np.isin(user, test_u)
    split_name = "official" if args.fold < 0 else f"fold{args.fold}"
    print(f"hapt {split_name}: test subjects {test_u}, val {val_u}", flush=True)
    print(f"windows: fit {fi.sum()}  val {va.sum()}  test {te.sum()}", flush=True)

    mdir = os.path.join(args.out, "models", split_name, f"seed{args.seed}")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    results = os.path.join(args.out, "results", "clean_accuracy_tabular.csv")
    cm_dir = os.path.join(args.out, "results", "confusion")
    os.makedirs(cm_dir, exist_ok=True)

    rows = []
    for arch in args.archs:
        path = os.path.join(mdir, f"{arch}.joblib")
        t0 = time.time()
        if os.path.exists(path) and not args.overwrite:
            saved = joblib.load(path)
            model, params, val_f1 = saved["model"], saved["params"], saved["val_macro_f1"]
            print(f"loaded {path}", flush=True)
        else:
            best = (-1.0, None, None)
            for params in grid(arch, args.quick):
                m = fit_model(make_model(arch, params, args.seed, n_jobs), arch, X[fi], y[fi], X[va], y[va])
                f1 = macro_f1(y[va], m.predict(X[va]))
                extra = (f"  trees {m.named_steps['xgbclassifier'].best_iteration + 1}" if arch == "xgb" else "")
                print(f"  [{arch}] {params}{extra}: val macro-F1 {f1:.4f}", flush=True)
                if f1 > best[0]:
                    best = (f1, m, params)
            val_f1, model, params = best
            joblib.dump(dict(model=model, params=params, val_macro_f1=val_f1, arch=arch, features=cols,
                             fold=args.fold, seed=args.seed, fit_users=fit_u, val_users=val_u,
                             test_users=test_u, input="raw 561 features (invert_minmax of the parquet)"),
                        path)
            print(f"saved {path} ({time.time() - t0:.0f}s)", flush=True)
        yhat = model.predict(X[te])
        row = dict(dataset="hapt", fold=args.fold, seed=args.seed, arch=arch, variant="", train_k=MEDIAN_K,
                   test_k=MEDIAN_K, acc=float(np.mean(yhat == y[te])), macro_f1=macro_f1(y[te], yhat),
                   n_test=int(te.sum()), val_macro_f1=float(val_f1), params=json.dumps(params),
                   seconds=round(time.time() - t0, 1))
        rows.append(row)
        cm = pd.DataFrame(confusion_matrix(y[te], yhat, labels=range(N_CLASSES)),
                          index=ACTIVITY_NAMES, columns=ACTIVITY_NAMES)
        cm.to_csv(os.path.join(cm_dir, f"{split_name}_seed{args.seed}_{arch}.csv"))
        print(f"  test  {arch:10s}: acc {row['acc']:.4f}  macro-F1 {row['macro_f1']:.4f}  ({params})", flush=True)

    new = pd.DataFrame(rows)
    keys = ["dataset", "fold", "seed", "arch", "variant", "train_k", "test_k"]
    # several array tasks append to the same CSV: take a lock while merging
    lock = results + ".lock"
    for _ in range(600):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(1)
    else:
        raise RuntimeError(f"could not lock {lock}")
    try:
        if os.path.exists(results):
            old = pd.read_csv(results, keep_default_na=False, dtype={"variant": str})
            old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values(keys).to_csv(results, index=False)
    finally:
        os.close(fd)
        os.remove(lock)
    print(f"-> {results}")


if __name__ == "__main__":
    main()
