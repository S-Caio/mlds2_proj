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
"""
import os
import re
from glob import glob

import numpy as np

RAW_DIR = "dataset/RawData"
TRAIN_SUBJECTS_FILE = "dataset/Train/subject_id_train.txt"
TEST_SUBJECTS_FILE = "dataset/Test/subject_id_test.txt"
CACHE = "cache/raw_windows.npz"

CHANNELS = ["acc_X", "acc_Y", "acc_Z", "gyro_X", "gyro_Y", "gyro_Z"]
SENSORS = ["acc", "gyro"]          # channel c belongs to sensor c // 3
FS = 50
WINDOW = 128
STEP = 64
N_CLASSES = 12
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
                  "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"]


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


def load_dataset(cache=CACHE, rebuild=False, raw_dir=RAW_DIR):
    if os.path.exists(cache) and not rebuild:
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    recs, labels = load_recordings(raw_dir)
    train_users, test_users = load_subjects(TRAIN_SUBJECTS_FILE), load_subjects(TEST_SUBJECTS_FILE)
    assert not set(train_users) & set(test_users)
    d = make_windows(recs, labels)
    d.update(sigma=channel_sigma(recs, train_users), train_users=np.array(train_users),
             test_users=np.array(test_users))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **d)
    return d


def split(d, users):
    """Boolean mask of windows belonging to the given subjects."""
    return np.isin(d["user"], np.asarray(users))


if __name__ == "__main__":
    d = load_dataset(rebuild=True)
    tr, te = split(d, d["train_users"]), split(d, d["test_users"])
    print(f"{len(d['y'])} windows: {tr.sum()} train, {te.sum()} test; X {d['X'].shape}")
    print("class counts (train):", np.bincount(d["y"][tr], minlength=N_CLASSES).tolist())
    print("sigma:", dict(zip(CHANNELS, np.round(d["sigma"], 4).tolist())))
