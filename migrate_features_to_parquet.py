"""
migrate_features_to_parquet.py -- one-off: convert the existing CSV feature files to the new layout.

  1. fit the ONE global scaler on the training-subject rows of output/har_features.csv, save it to
     output/scaler_minmax.csv, and check it reproduces output/har_features_scaled.csv;
  2. for output/ and every perturbed_data/<cid>/features/: har_features_scaled.csv -> .parquet,
     check invert_minmax(parquet) == har_features.csv (labels + row order identical);
  3. delete both CSVs of a folder ONLY if its checks pass (failures are logged and kept).

    python migrate_features_to_parquet.py --jobs 8 [--dry-run]
"""
import argparse
import os
import sys
from glob import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd

from har_utils import LABEL_COLS, apply_minmax, invert_minmax, load_scaler, save_scaler, write_features
from process_data_fixed import fit_train_scaler

SCALER = "output/scaler_minmax.csv"
RTOL, ATOL = 1e-9, 1e-12
_A = {}


def _init(dry_run):
    _A["scaler"], _A["dry_run"] = load_scaler(SCALER), dry_run


def migrate(fdir):
    raw_csv = os.path.join(fdir, "har_features.csv")
    sc_csv = os.path.join(fdir, "har_features_scaled.csv")
    pq = os.path.join(fdir, "har_features_scaled.parquet")
    if not (os.path.exists(raw_csv) and os.path.exists(sc_csv)):
        return fdir, "skipped (CSVs missing)" if os.path.exists(pq) else "FAIL: no CSVs and no parquet"
    raw, sc = pd.read_csv(raw_csv), pd.read_csv(sc_csv)
    if _A["dry_run"]:
        pq = pq + ".dryrun"
    write_features(sc, pq)
    back = pd.read_parquet(pq)
    inv = invert_minmax(back, _A["scaler"])
    cols = list(_A["scaler"].index)
    ok = (list(back.columns) == list(raw.columns)
          and back[LABEL_COLS].equals(raw[LABEL_COLS])
          and np.array_equal(back[cols].to_numpy(), sc[cols].to_numpy(), equal_nan=True)
          and np.allclose(inv[cols].to_numpy(), raw[cols].to_numpy(), rtol=RTOL, atol=ATOL, equal_nan=True))
    if not ok:
        err = np.nanmax(np.abs(inv[cols].to_numpy() - raw[cols].to_numpy()))
        return fdir, f"FAIL: check failed (max abs inverse error {err:.3g}); CSVs kept"
    if _A["dry_run"]:
        os.remove(pq)
        return fdir, "ok (dry run)"
    os.remove(raw_csv)
    os.remove(sc_csv)
    return fdir, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--dry-run", action="store_true", help="run all checks, write/delete nothing permanent")
    args = ap.parse_args()

    # 1. scaler from the clean unscaled features (or reuse an existing one if that CSV is gone)
    if os.path.exists("output/har_features.csv"):
        clean = pd.read_csv("output/har_features.csv")
        scaler = fit_train_scaler(clean)
        ref = pd.read_csv("output/har_features_scaled.csv")
        cols = list(scaler.index)
        err = np.nanmax(np.abs(apply_minmax(clean, scaler)[cols].to_numpy() - ref[cols].to_numpy()))
        print(f"scaler reproduces output/har_features_scaled.csv: max abs diff {err:.2e}", flush=True)
        assert err < 1e-12, "refitted scaler does not reproduce the existing scaled features"
        save_scaler(scaler, SCALER)
        assert np.array_equal(load_scaler(SCALER).to_numpy(), scaler.to_numpy()), "scaler CSV round-trip lossy"
    else:
        assert os.path.exists(SCALER), "neither output/har_features.csv nor a saved scaler exists"
        print(f"reusing {SCALER}")

    # 2./3. convert every feature folder
    fdirs = ["output"] + sorted(glob("perturbed_data/*/features"))
    print(f"{len(fdirs)} feature folders", flush=True)
    with Pool(args.jobs, initializer=_init, initargs=(args.dry_run,)) as pool:
        res = list(pool.imap_unordered(migrate, fdirs))
    fails = [(f, s) for f, s in res if s.startswith("FAIL")]
    for f, s in sorted(res):
        if s.startswith("FAIL"):
            print(f"{f}: {s}")
    print(pd.Series([s.split(":")[0].split(" (")[0] for _, s in res]).value_counts().to_string())
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
