"""
raw_windows.py -- dataset/RawData -> fixed-length RAW windows for the time-series classifiers.

Unlike process_data_fixed.py (561 hand-crafted features), the classifiers in models.py read the
raw 6-channel signal directly, so a burst can be injected and the model queried in memory, without
writing files or re-running the feature pipeline. That is what makes a query-based attacker feasible.

Windows follow the HAPT convention: 128 samples (2.56 s at 50 Hz), step 64 (50 % overlap),
fully inside one labelled activity segment of labels.txt.

    data = load_dataset()                  # cached in cache/raw_windows.npz after the first call
    data["X"]       (N, 6, 128) float32    raw acc_X, acc_Y, acc_Z (g), gyro_X, gyro_Y, gyro_Z (rad/s)
    data["y"]       (N,) int               activity 0..11 (= activity_Id - 1)
    data["user"], data["exp"]              subject / experiment of each window
    data["start"]   (N,) int               0-based sample index of the window in its recording
    data["sigma"]   (6,) float             per-channel std over all TRAINING-subject recordings
                                           (same definition as perturb_data.py)
    data["train_users"], data["test_users"]  official UCI split (21 / 9 subjects)
    data["user_n"], data["user_sum"], data["user_sumsq"]   per-subject sample counts / sums / sums of squares
                                           (rows = sorted subject ids 1..30), so sigma can be recomputed for
                                           any set of training subjects (see sigma_for, fold_split)

Subject-level cross-validation: fold_split(d, fold) gives (fit, val, test) subjects. fold = -1 is the
official UCI split; fold = 0..N_FOLDS-1 rotates a fixed random partition of all 30 subjects into
N_FOLDS test groups of 6 (training = the other 24, of which 3 are held out for model selection).

Datasets (load_dataset(dataset=...), registry DATASETS; d["dataset"], d["activity_names"] say which):
    hapt      UCI HAPT, phone at the waist (default; everything above)
    mhealth   UCI MHEALTH (dataset/mhealth_dataset/mHealth_subject<k>.log), 10 subjects, 50 Hz, 12 activities.
              Variant "mhealth" = the right-lower-arm IMU (acc + gyro: a smartwatch-like position), so the
              6-channel layout [acc_XYZ, gyro_XYZ] is the same as for HAPT. Label 0 (between activities,
              ~70 % of each file) is dropped; windows lie inside runs of one label, as for HAPT segments.
              ECG and magnetometers are not used. No official split: cross-validation only, 5 folds of
              2 test subjects, 1 validation subject. sigma = std over all samples of the training subjects.
              Units differ (acc m/s^2, gyro as recorded); irrelevant here, since burst amplitude is in units
              of sigma_c and the models standardise their inputs. Note: the arm accelerometer saturates
              around -22 / +20..26 m/s^2 (sensor range); bursts are added without re-saturating.
    Extension to several devices (e.g. chest acc + ankle acc/gyro + arm acc/gyro): add a variant to
    MHEALTH_VARIANTS; the channel layout stays in groups of 3 axes. threat_model / FeatureMLP currently
    assume exactly two groups [acc, gyro] and would need the group list as a parameter.
"""
import os
import re
from glob import glob

import numpy as np

RAW_DIR = "dataset/RawData"
TRAIN_SUBJECTS_FILE = "dataset/Train/subject_id_train.txt"
TEST_SUBJECTS_FILE = "dataset/Test/subject_id_test.txt"
CACHE = "cache/raw_windows.npz"
N_FOLDS = 5
OFFICIAL_VAL_USERS = (25, 27, 30)     # held-out training subjects for model selection (official split)

CHANNELS = ["acc_X", "acc_Y", "acc_Z", "gyro_X", "gyro_Y", "gyro_Z"]
SENSORS = ["acc", "gyro"]          # channel c belongs to sensor c // 3
FS = 50
WINDOW = 128
STEP = 64
N_CLASSES = 12
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
                  "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"]


MHEALTH_DIR = "dataset/mhealth_dataset"
MHEALTH_NAMES = ["STANDING", "SITTING", "LYING", "WALKING", "CLIMBING_STAIRS", "WAIST_BENDS", "ARM_ELEVATION",
                 "KNEE_BENDS", "CYCLING", "JOGGING", "RUNNING", "JUMP_FRONT_BACK"]
MHEALTH_COLS = {"chest_acc": (0, 1, 2), "ankle_acc": (5, 6, 7), "ankle_gyro": (8, 9, 10),
                "arm_acc": (14, 15, 16), "arm_gyro": (17, 18, 19)}          # 0-based columns; 23 = label
MHEALTH_VARIANTS = {"mhealth": ("arm_acc", "arm_gyro")}

# per dataset: activity names, cache, targets of the targeted attack, folds, validation subjects per fold,
# and whether an official train/test split exists
DATASETS = {
    "hapt": dict(names=None, cache=None, n_folds=5, n_val=3, official=True,
                 targets=["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]),
    "mhealth": dict(names=MHEALTH_NAMES, cache="cache/mhealth_arm.npz", n_folds=5, n_val=1, official=False,
                    targets=["STANDING", "SITTING", "LYING", "WALKING", "CYCLING", "RUNNING"]),
}


def load_subjects(path):
    return sorted(set(np.loadtxt(path, dtype=int).ravel().tolist()))


def load_recordings(raw_dir=RAW_DIR):
    """{(exp, user): (n_samples, 6) array}, labels (exp, user, act, start, end; 1-based, inclusive)."""
    recs = {}
    for p in sorted(glob(os.path.join(raw_dir, "acc_exp*_user*.txt"))):
        m = re.search(r"acc_exp(\d+)_user(\d+)\.txt$", p)
        acc = np.loadtxt(p)
        gyro = np.loadtxt(os.path.join(raw_dir, f"gyro_exp{m[1]}_user{m[2]}.txt"))
        n = min(len(acc), len(gyro))
        recs[(int(m[1]), int(m[2]))] = np.hstack([acc[:n], gyro[:n]])
    assert len(recs) == 61, f"expected 61 recordings in {raw_dir}, found {len(recs)}"
    labels = np.loadtxt(os.path.join(raw_dir, "labels.txt"), dtype=int)
    return recs, labels


def make_windows(recs, labels):
    X, y, user, exp, start = [], [], [], [], []
    for e, u, a, s, t in labels:
        rec = recs[(e, u)]
        seg_start, seg_end = s - 1, min(t, len(rec))          # -> 0-based, end exclusive
        for st in range(seg_start, seg_end - WINDOW + 1, STEP):
            X.append(rec[st:st + WINDOW].T)
            y.append(a - 1); user.append(u); exp.append(e); start.append(st)
    return dict(X=np.stack(X).astype(np.float32), y=np.array(y), user=np.array(user),
                exp=np.array(exp), start=np.array(start))


def channel_sigma(recs, users):
    return np.concatenate([r for (e, u), r in recs.items() if u in set(users)]).std(axis=0)


def user_stats(recs):
    users = sorted({u for _, u in recs})
    n = np.array([sum(len(r) for (e, u), r in recs.items() if u == uu) for uu in users], float)
    s1 = np.array([sum(r.sum(0) for (e, u), r in recs.items() if u == uu) for uu in users])
    s2 = np.array([sum((r ** 2).sum(0) for (e, u), r in recs.items() if u == uu) for uu in users])
    return np.array(users), n, s1, s2


def sigma_for(d, users):
    """Per-channel std over all recordings of `users` (pooled), from the cached per-subject sums."""
    m = np.isin(d["user_ids"], np.asarray(users))
    n, s1, s2 = d["user_n"][m].sum(), d["user_sum"][m].sum(0), d["user_sumsq"][m].sum(0)
    return np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))


def dataset_info(d):
    """Registry entry of the dataset d was loaded from (activity names filled in)."""
    name = str(d.get("dataset", "hapt"))
    info = dict(DATASETS[name], name=name)
    info["names"] = list(info["names"] or ACTIVITY_NAMES)
    return info


def fold_split(d, fold=-1, n_folds=None, seed=0):
    """(fit_users, val_users, test_users). fold = -1: official UCI split (HAPT only)."""
    info = dataset_info(d)
    n_folds = n_folds or info["n_folds"]
    if fold < 0 and not info["official"]:
        raise ValueError(f"{info['name']} has no official split: use --fold 0..{n_folds - 1}")
    if fold < 0:
        train, test = [int(u) for u in d["train_users"]], [int(u) for u in d["test_users"]]
        val = list(OFFICIAL_VAL_USERS)
    else:
        assert 0 <= fold < n_folds
        perm = np.random.default_rng(seed).permutation(sorted(int(u) for u in d["user_ids"]))
        test = sorted(perm[fold::n_folds].tolist())
        train = [int(u) for u in perm if u not in test]
        val = sorted(np.random.default_rng([seed, fold]).choice(train, info["n_val"], replace=False).tolist())
    fit = sorted(u for u in train if u not in val)
    assert not (set(fit) | set(val)) & set(test)
    return fit, sorted(val), sorted(test)


def load_mhealth(raw_dir=MHEALTH_DIR, variant="mhealth"):
    """Same format as load_recordings: {(exp, user): (n, 6)} with exp = user (one file per subject), and
    label segments (exp, user, act, start, end; 1-based, inclusive) = runs of one non-zero label."""
    cols = [c for g in MHEALTH_VARIANTS[variant] for c in MHEALTH_COLS[g]]
    recs, labels = {}, []
    files = sorted(glob(os.path.join(raw_dir, "mHealth_subject*.log")),
                   key=lambda p: int(re.search(r"subject(\d+)\.log$", p)[1]))
    assert len(files) == 10, f"expected 10 MHEALTH subject files in {raw_dir}, found {len(files)}"
    for p in files:
        u = int(re.search(r"subject(\d+)\.log$", p)[1])
        a = np.loadtxt(p)
        recs[(u, u)] = a[:, cols]
        lab = a[:, 23].astype(int)
        edges = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)]
        labels += [(u, u, lab[s], s + 1, e) for s, e in zip(edges[:-1], edges[1:]) if lab[s] != 0]
    return recs, np.array(labels, int)


def load_dataset(cache=None, rebuild=False, raw_dir=None, dataset="hapt"):
    info = DATASETS[dataset]
    cache = cache or info["cache"] or CACHE
    if os.path.exists(cache) and not rebuild:
        d = np.load(cache)
        if "user_n" in d.files:
            return dict({k: d[k] for k in d.files}, dataset=dataset)
    if dataset == "mhealth":
        recs, labels = load_mhealth(raw_dir or MHEALTH_DIR)
        d = make_windows(recs, labels)
        users = sorted({u for _, u in recs})
        # no official split: train_users = all subjects (sigma below is a reference only; folds recompute it)
        d.update(sigma=channel_sigma(recs, users), train_users=np.array(users), test_users=np.array([], int))
        return _finish(d, recs, cache, dataset)
    recs, labels = load_recordings(raw_dir or RAW_DIR)
    train_users, test_users = load_subjects(TRAIN_SUBJECTS_FILE), load_subjects(TEST_SUBJECTS_FILE)
    assert not set(train_users) & set(test_users)
    d = make_windows(recs, labels)
    d.update(sigma=channel_sigma(recs, train_users), train_users=np.array(train_users),
             test_users=np.array(test_users))
    return _finish(d, recs, cache, dataset)


def _finish(d, recs, cache, dataset):
    d["user_ids"], d["user_n"], d["user_sum"], d["user_sumsq"] = user_stats(recs)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}.npz"                 # atomic: concurrent readers never see a partial file
    np.savez_compressed(tmp, **d)
    os.replace(tmp, cache)
    return dict(d, dataset=dataset)


def split(d, users):
    """Boolean mask of windows belonging to the given subjects."""
    return np.isin(d["user"], np.asarray(users))


if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "hapt"
    d = load_dataset(rebuild=True, dataset=name)
    tr, te = split(d, d["train_users"]), split(d, d["test_users"])
    print(f"{name}: {len(d['y'])} windows: {tr.sum()} train, {te.sum()} test; X {d['X'].shape}")
    print("class counts (train):", dict(zip(dataset_info(d)["names"], np.bincount(d["y"][tr], minlength=N_CLASSES).tolist())))
    print("sigma:", dict(zip(CHANNELS, np.round(d["sigma"], 4).tolist())))
