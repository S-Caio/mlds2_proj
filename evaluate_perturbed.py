"""
evaluate_perturbed.py -- attack success rate (ASR) of the clean-trained models on every perturbed config.

Models (all trained on CLEAN data, official UCI split, seeds 0..2):
    tabular : output/tabular/models/official/seed<S>/<arch>.joblib  (train_tabular.py) on OUR 561 features
              perturbed_data/caio/<cid>/features/har_features_scaled.parquet, turned back into raw features
              with invert_minmax + output/scaler_minmax.csv (the models carry their own scaler)
    nn      : models/seed<S>/<arch>_k3.pt (Noam's train_classifiers.py, undefended baseline: median k = 3)
              on raw windows cut from perturbed_data/caio/<cid>/RawData with raw_windows.make_windows

ASR (same definition as run_attacks.py): among the test windows a model classifies CORRECTLY on clean input,
the fraction it misclassifies on the perturbed input. Computed for three window groups:
    hit    : window overlaps at least one burst                                   (headline ASR)
    spill  : no overlap, but starts within SPILL_S seconds after a burst ended
             (the feature pipeline's causal filters carry the burst into these windows)
    all    : every test window
Window positions: feature windows start at label_start - 2 (har_utils window_shift = -2, 1-based label
start used as 0-based index), NN windows at label_start - 1 (raw_windows.make_windows); both 128 long.

    python evaluate_perturbed.py --task-id 0 --n-tasks 1 --filter '^acc_X__a2_'   # quick test
    sbatch run_evaluate_perturbed.sh --tab-archs mlp --nn-archs --tag mlp         # one new model only
    sbatch run_evaluate_perturbed.sh                                              # all 504 configs
Writes output/perturbed_eval/parts/[<tag>_]<task>.csv; combine + plot with plot_asr.py.
"""
import argparse
import glob
import json
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import torch

from har_utils import CFG, invert_minmax, load_scaler
from models import Pipeline
from raw_windows import make_windows

PERTURBED = "perturbed_data/caio"
CLEAN_RAW = "dataset/RawData"
FEATURES = "output/har_features_scaled.parquet"
SCALER = "output/scaler_minmax.csv"
TAB_MODELS = "output/tabular/models/official"
NN_MODELS = "models"
TEST_SUBJECTS = "dataset/Test/subject_id_test.txt"
OUT = "output/perturbed_eval/parts"
TAB_ARCHS = ["svm_linear", "svm_rbf", "logreg", "xgb", "rf", "mlp"]
NN_ARCHS = ["cnn", "gru", "feat"]
SEEDS = [0, 1, 2]
WINDOW, STEP, FS = 128, 64, 50
SPILL_S = 5.0


def test_users():
    return sorted(set(np.loadtxt(TEST_SUBJECTS, dtype=int).ravel().tolist()))


def labels(raw_dir=CLEAN_RAW):
    lab = np.loadtxt(os.path.join(raw_dir, "labels.txt"), dtype=int)
    return lab[np.isin(lab[:, 1], test_users())]


def feature_window_starts(lab):
    """(exp, user, start) of every feature window, in the order of process_data_fixed (Windowing_type_1)."""
    out = []
    for e, u, a, s, t in lab:
        for cur in range(s, t - (WINDOW - 2), STEP):
            out.append((e, u, max(cur + CFG["window_shift"], 0)))
    return np.array(out)


def load_test_recordings(raw_dir, users):
    recs = {}
    for p in sorted(glob.glob(os.path.join(raw_dir, "acc_exp*_user*.txt"))):
        m = re.search(r"acc_exp(\d+)_user(\d+)\.txt$", p)
        e, u = int(m[1]), int(m[2])
        if u not in users:
            continue
        acc = np.loadtxt(p)
        gyro = np.loadtxt(os.path.join(raw_dir, f"gyro_exp{m[1]}_user{m[2]}.txt"))
        n = min(len(acc), len(gyro))
        recs[(e, u)] = np.hstack([acc[:n], gyro[:n]])
    return recs


def groups(win, bursts):
    """win: (n, 3) exp, user, start. Returns boolean masks hit, spill."""
    hit = np.zeros(len(win), bool)
    spill = np.zeros(len(win), bool)
    for (e, u), b in bursts.groupby(["exp", "user"]):
        m = np.flatnonzero((win[:, 0] == e) & (win[:, 1] == u))
        if not len(m):
            continue
        st = win[m, 2][:, None]
        bs, be = b["start"].to_numpy()[None], b["end"].to_numpy()[None]
        hit[m] = ((bs < st + WINDOW) & (be > st)).any(1)
        gap = np.where(be <= st, st - be, np.inf).min(1) / FS
        spill[m] = ~hit[m] & (gap <= SPILL_S)
    return hit, spill


def asr_rows(meta, family, arch, seed, y, clean_pred, pert_pred, masks):
    cc = clean_pred == y
    flip = cc & (pert_pred != y)
    row = dict(meta, family=family, arch=arch, seed=seed, clean_acc=float(cc.mean()))
    for g, m in masks.items():
        n = int((cc & m).sum())
        row[f"n_{g}"] = int(m.sum())
        row[f"cc_{g}"] = n
        row[f"flip_{g}"] = int((flip & m).sum())
        row[f"asr_{g}"] = row[f"flip_{g}"] / n if n else np.nan
    return row


class Evaluator:
    """Clean-trained models + their clean predictions; predict(cdir) scores one perturbed config."""

    def __init__(self, tab_archs=TAB_ARCHS, nn_archs=NN_ARCHS):
        self.users = test_users()
        self.lab = labels()
        self.scaler = load_scaler(SCALER)

        # ---- clean reference: tabular (our features) ----
        clean = pd.read_parquet(FEATURES)
        clean = clean[clean.user_Id.isin(self.users)].reset_index(drop=True)
        self.cols = [c for c in clean.columns if c not in ("activity_Id", "user_Id")]
        self.y_tab = clean["activity_Id"].to_numpy() - 1
        self.fwin = feature_window_starts(self.lab)
        assert len(self.fwin) == len(clean)
        assert (self.fwin[:, 1] == clean["user_Id"].to_numpy()).all()
        self.tab = {(a, s): joblib.load(os.path.join(TAB_MODELS, f"seed{s}", f"{a}.joblib"))["model"]
                    for a in tab_archs for s in SEEDS}
        Xc = invert_minmax(clean, self.scaler)[self.cols].to_numpy(np.float32)
        self.tab_clean = {k: m.predict(Xc) for k, m in self.tab.items()}

        # ---- clean reference: NNs (raw windows) ----
        self.nn = {(a, s): Pipeline.load(os.path.join(NN_MODELS, f"seed{s}", f"{a}_k3.pt"))
                   for a in nn_archs for s in SEEDS}
        if self.nn:
            cw = make_windows(load_test_recordings(CLEAN_RAW, set(self.users)), self.lab)
            self.y_nn, self.nn_start = cw["y"], cw["start"]
            self.nwin = np.stack([cw["exp"], cw["user"], cw["start"]], 1)
            self.nn_clean = {k: p.predict(cw["X"]) for k, p in self.nn.items()}
        print(f"clean: {len(clean)} feature windows; models: tabular {tab_archs}, NN {nn_archs}", flush=True)

    def predict(self, cdir):
        """Yields (family, arch, seed, y, clean_pred, pert_pred, masks, window users) for every model."""
        bursts = pd.read_csv(os.path.join(cdir, "bursts.csv"))
        if self.tab:
            f = pd.read_parquet(os.path.join(cdir, "features", "har_features_scaled.parquet"))
            assert len(f) == len(self.y_tab) and (f["activity_Id"].to_numpy() - 1 == self.y_tab).all()
            Xp = invert_minmax(f, self.scaler)[self.cols].to_numpy(np.float64)
            Xp = np.clip(Xp, -1e30, 1e30).astype(np.float32)          # float32 models: keep values finite
            hit, spill = groups(self.fwin, bursts)
            masks = dict(hit=hit, spill=spill, all=np.ones(len(hit), bool))
            for (a, s), mdl in self.tab.items():
                yield ("tabular (561 features)", a, s, self.y_tab, self.tab_clean[(a, s)], mdl.predict(Xp),
                       masks, self.fwin[:, 1])
        if self.nn:
            pw = make_windows(load_test_recordings(os.path.join(cdir, "RawData"), set(self.users)), self.lab)
            assert (pw["y"] == self.y_nn).all() and (pw["start"] == self.nn_start).all()
            hit, spill = groups(self.nwin, bursts)
            masks = dict(hit=hit, spill=spill, all=np.ones(len(hit), bool))
            for (a, s), p in self.nn.items():
                yield ("NN (raw windows)", a, s, self.y_nn, self.nn_clean[(a, s)], p.predict(pw["X"]),
                       masks, self.nwin[:, 1])


def config_meta(cdir):
    m = json.load(open(os.path.join(cdir, "config.json")))
    return dict(config_id=m["config_id"], sensor=m["sensor"], axes="".join(m["axes"]),
                n_axes=len(m["axes"]), alpha=m["alpha"], beta=m["beta"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perturbed-dir", default=PERTURBED)
    ap.add_argument("--filter", default=None)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tab-archs", nargs="*", default=TAB_ARCHS, help="tabular models (may be empty)")
    ap.add_argument("--nn-archs", nargs="*", default=NN_ARCHS, help="raw-window NNs (may be empty)")
    ap.add_argument("--tag", default="", help="prefix of the part files, so a partial run adds to the others")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))

    cdirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.perturbed_dir, "*", "config.json")))
    if args.filter:
        cdirs = [c for c in cdirs if re.search(args.filter, os.path.basename(c))]
    cdirs = cdirs[args.task_id::args.n_tasks]
    print(f"task {args.task_id}/{args.n_tasks}: {len(cdirs)} configs", flush=True)

    ev = Evaluator(args.tab_archs, args.nn_archs)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for i, cdir in enumerate(cdirs, 1):
        t0 = time.time()
        meta = config_meta(cdir)
        for family, a, s, y, clean_pred, pert_pred, masks, _ in ev.predict(cdir):
            rows.append(asr_rows(meta, family, a, s, y, clean_pred, pert_pred, masks))
        print(f"[{i}/{len(cdirs)}] {meta['config_id']} ({time.time() - t0:.0f}s)", flush=True)

    tag = f"{args.tag}_" if args.tag else ""
    out = os.path.join(args.out, f"{tag}task{args.task_id:03d}_of{args.n_tasks}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
