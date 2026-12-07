"""
process_data_fixed.py -- RawData folder -> 561 HAPT-style features per window.

    # clean data, all subjects: fits the scaler and writes
    #   output/scaler_minmax.csv  +  output/har_features_scaled.parquet
    python process_data_fixed.py

    # one perturbed config, test subjects only (training subjects are clean copies anyway),
    # scaled with the saved clean scaler
    python process_data_fixed.py --raw-dir perturbed_data/<cid>/RawData \
        --out-dir perturbed_data/<cid>/features --users test --scaler output/scaler_minmax.csv

Scaling: ONE global min-max scaler to [-1, 1], fitted on all training-subject rows pooled
(official UCI split, 7,767 windows from 21 subjects) and applied to every row and every config.
Only the scaled features are stored; to get raw features back:
    from har_utils import load_scaler, invert_minmax
    raw = invert_minmax(pd.read_parquet(path), load_scaler("output/scaler_minmax.csv"))

The comparison against the authors' X_train (Tests 1-7) lives in pipeline_diagnostics.py.
"""
#%%
import argparse
import os
import time
from glob import glob

import numpy as np
import pandas as pd

from har_utils import (import_raw_signals, import_labels_file, generate_time_signals,
                       Windowing_type_1, fast_fourier_transform, Dataset_Generation_PipeLine,
                       fit_minmax, apply_minmax, save_scaler, load_scaler, write_features)

TRAIN_SUBJECTS = "dataset/Train/subject_id_train.txt"
TEST_SUBJECTS = "dataset/Test/subject_id_test.txt"
LABEL_COLUMNS = ['experiment_number_ID', 'user_number_ID', 'activity_number_ID',
                 'Label_start_point', 'Label_end_point']


def load_subjects(path):
    return set(np.loadtxt(path, dtype=int).ravel().tolist())


def build_features(raw_dir="dataset/RawData", users="all", max_activity=12, return_intermediates=False):
    """raw_dir: folder laid out like dataset/RawData (61 acc + 61 gyro + labels.txt).
    users: 'all' | 'train' | 'test' -- which subjects' recordings to process.
    max_activity: 12 = all activities incl. postural transitions (10,908 windows vs. the authors'
                  10,929); 6 = basic activities only (reproduces the authors' basic windows)."""
    # ---------------- load raw data ----------------
    Raw_data_paths = sorted(glob(os.path.join(raw_dir, "*")))
    assert len(Raw_data_paths) == 123, f"expected 61 acc + 61 gyro + labels.txt in {raw_dir}"
    keep = (None if users == "all" else
            load_subjects({"train": TRAIN_SUBJECTS, "test": TEST_SUBJECTS}[users]))

    raw_dic = {}
    for i in range(61):
        key = Raw_data_paths[i][-16:-4]                       # expXX_userYY
        if keep is not None and int(key[-2:]) not in keep:
            continue
        acc = import_raw_signals(Raw_data_paths[i], ['acc_X', 'acc_Y', 'acc_Z'])
        gyro = import_raw_signals(Raw_data_paths[i + 61], ['gyro_X', 'gyro_Y', 'gyro_Z'])
        raw_dic[key] = pd.concat([acc, gyro], axis=1)

    Labels_Data_Frame = import_labels_file(Raw_data_paths[-1], LABEL_COLUMNS)
    if keep is not None:
        Labels_Data_Frame = Labels_Data_Frame[Labels_Data_Frame["user_number_ID"].isin(keep)]

    # ---------------- time-domain signals (Butterworth instead of FFT masking) ----------------
    time_sig_dic = generate_time_signals(raw_dic)

    # ---------------- windowing ----------------
    # (Windowing_type_2 = the repository's voting scheme; it does NOT reproduce the authors' windows.)
    t_windows = Windowing_type_1(time_sig_dic, Labels_Data_Frame, max_activity=max_activity)

    # ---------------- frequency-domain windows + features ----------------
    f_windows = {'f' + k[1:]: w.pipe(fast_fourier_transform) for k, w in t_windows.items()}
    Dataset = Dataset_Generation_PipeLine(t_windows, f_windows)   # 561 features + activity_Id + user_Id

    if return_intermediates:
        return dict(Dataset=Dataset, t_windows=t_windows, time_sig_dic=time_sig_dic,
                    raw_dic=raw_dic, Labels_Data_Frame=Labels_Data_Frame)
    return Dataset


def fit_train_scaler(Dataset):
    """ONE global min-max scaler fitted on all training-subject rows of Dataset (pooled)."""
    is_train = Dataset["user_Id"].astype(int).isin(load_subjects(TRAIN_SUBJECTS)).values
    assert is_train.any(), "no training-subject rows to fit the scaler on (pass --scaler)"
    return fit_minmax(Dataset.loc[is_train])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="dataset/RawData")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--users", choices=["all", "train", "test"], default="all")
    ap.add_argument("--max-activity", type=int, default=12)
    ap.add_argument("--scaler", default=None,
                    help="saved scaler CSV to apply (default: fit on this run's training rows and save it)")
    ap.add_argument("--prefix", default="har_features")
    ap.add_argument("--also-unscaled", action="store_true", help="also write the raw features (debugging)")
    args, _ = ap.parse_known_args(argv)   # tolerate ipykernel args when run interactively

    t0 = time.time()
    Dataset = build_features(args.raw_dir, users=args.users, max_activity=args.max_activity)
    print(f"{args.raw_dir} [{args.users}] -> Dataset shape {Dataset.shape} ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.scaler:
        assert os.path.exists(args.scaler), f"{args.scaler} missing: run the clean pipeline first"
        scaler = load_scaler(args.scaler)
    else:
        assert args.users != "test", "--users test has no training rows: pass --scaler output/scaler_minmax.csv"
        scaler = fit_train_scaler(Dataset)
        save_scaler(scaler, os.path.join(args.out_dir, "scaler_minmax.csv"))
    Dataset_scaled = apply_minmax(Dataset, scaler)

    write_features(Dataset_scaled, os.path.join(args.out_dir, f"{args.prefix}_scaled.parquet"))
    if args.also_unscaled:
        write_features(Dataset, os.path.join(args.out_dir, f"{args.prefix}.parquet"))
    print(f"Saved to {args.out_dir}/")
    return Dataset, Dataset_scaled


#%%
if __name__ == "__main__":
    Dataset, Dataset_scaled = main()
