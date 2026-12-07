"""
perturb_data.py -- inject short bursts of alpha-stable noise into the HAPT RawData files.

For every point of a parameter grid x every allowed channel set, a full copy of
dataset/RawData/ is written to perturbed_data/<config_id>/RawData/ so the existing
feature pipeline can be pointed at it unchanged (same file names, same sort order,
123 entries). Only the files of the perturbed sensor are rewritten; the other
sensor's files and labels.txt are relative symlinks to the originals.

Threat model: inference-time (evasion) attack. Only recordings of the TEST subjects
(dataset/Test/subject_id_test.txt) are perturbed; all training-subject recordings are
symlinks to the clean originals. The noise reference scale sigma_c is computed from the
TRAINING subjects only (dataset/Train/subject_id_train.txt), so nothing about the test
data leaks into the attack parameters.

Channel sets (same-sensor only, as agreed for now):
    singles : acc_X, acc_Y, acc_Z, gyro_X, gyro_Y, gyro_Z
    pairs   : acc_XY, acc_XZ, acc_YZ, gyro_XY, gyro_XZ, gyro_YZ

Burst model (per recording, per config):
    * n_bursts bursts of burst_len samples, placed uniformly at random inside the
      labelled activity segments of labels.txt (so they actually hit windows used
      for training/testing), non-overlapping.
    * Inside a burst, each perturbed channel c gets additive noise
          eta = clip(scale * sigma_c * S(alpha, beta), +-clip * sigma_c)
      with S ~ standard alpha-stable (Nolan S1 parameterisation, unit scale, as in
      scipy.stats.levy_stable) and sigma_c the std of channel c over all training-subject
      recordings, then CLIPPED to [-clip * sigma_c, +clip * sigma_c] (the threat model's maximum
      amplitude A, see THREAT_MODEL.md; clip = None reproduces the old unbounded noise).
      Before clipping, eta ~ S(alpha, beta; gamma, 0) with stable scale parameter
      gamma = scale * sigma_c (exact for beta = 0 or alpha != 1).
      alpha = 2 is the Gaussian case (note: S(2, 0) = N(0, 2), i.e. std = sqrt(2)*scale).
    * Channels in a pair share the burst timing (one tampered sensor), but get
      independent noise draws.

Common random numbers: burst placement depends only on (seed, recording, burst_len,
n_bursts), and the underlying uniform/exponential variates used by the
Chambers-Mallows-Stuck sampler depend only on (seed, recording, channel, burst_len,
n_bursts). Configs that differ only in alpha/beta/scale therefore perturb the
same samples with the same randomness -> paired comparisons.

Outputs:
    perturbed_data/<config_id>/RawData/...   perturbed copy of RawData
    perturbed_data/<config_id>/config.json   parameters of this config
    perturbed_data/<config_id>/bursts.csv    file, experiment, user, start, end (0-based, end exclusive;
                                             test subjects only)
    perturbed_data/manifest.csv              one row per config

Usage:
    python perturb_data.py --dry-run                 # list grid + size estimate
    python perturb_data.py --jobs 8                  # run the whole grid
    python perturb_data.py --filter acc_X --limit 2  # quick test
"""
import argparse
import itertools
import json
import os
import re
import sys
import time
from glob import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd

# ===========================================================================
# Parameter grid -- edit here
# ===========================================================================
GRID = dict(
    alpha=[1.2, 1.5, 1.8, 2.0],   # stability index (2.0 = Gaussian baseline)
    beta=[0.0],                   # skewness (symmetric for now)
    scale=[0.5, 1.0, 2.0],        # stable scale parameter gamma, in units of the channel's global std
    burst_len=[25, 50, 100],      # samples per burst (0.5 s, 1 s, 2 s at 50 Hz)
    n_bursts=[20],                # bursts per recording
    clip=[3.0],                   # amplitude bound A in units of sigma_c (None = unbounded, old behaviour)
)

SENSORS = {"acc": ["X", "Y", "Z"], "gyro": ["X", "Y", "Z"]}
AXIS_IDX = {"X": 0, "Y": 1, "Z": 2}
FLOAT_FMT = "%.10g"


def channel_sets(max_order=2):
    """Same-sensor channel subsets of size 1..max_order, e.g. ('acc', ('X', 'Y'))."""
    out = []
    for sensor, axes in SENSORS.items():
        for k in range(1, max_order + 1):
            out += [(sensor, combo) for combo in itertools.combinations(axes, k)]
    return out


def config_id(sensor, axes, p):
    clip = "" if p.get("clip") is None else f"_c{p['clip']:g}"
    return (f"{sensor}_{''.join(axes)}__a{p['alpha']:g}_b{p['beta']:g}_s{p['scale']:g}"
            f"_L{p['burst_len']}_n{p['n_bursts']}{clip}")


def build_grid(max_order=2):
    keys = list(GRID)
    params = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    return [(sensor, axes, p) for sensor, axes in channel_sets(max_order) for p in params]


# ===========================================================================
# Alpha-stable sampling (Chambers-Mallows-Stuck, Nolan S1, unit scale, zero location)
# ===========================================================================
def cms_transform(V, W, alpha, beta):
    """V ~ U(-pi/2, pi/2), W ~ Exp(1) -> S(alpha, beta; 1, 0) in S1 parameterisation."""
    if abs(alpha - 1.0) < 1e-12:
        h = np.pi / 2 + beta * V
        return (2 / np.pi) * (h * np.tan(V) - beta * np.log((np.pi / 2) * W * np.cos(V) / h))
    t = beta * np.tan(np.pi * alpha / 2)
    B = np.arctan(t) / alpha
    S = (1 + t ** 2) ** (1 / (2 * alpha))
    return (S * np.sin(alpha * (V + B)) / np.cos(V) ** (1 / alpha)
            * (np.cos(V - alpha * (V + B)) / W) ** ((1 - alpha) / alpha))


# ===========================================================================
# Data loading
# ===========================================================================
def load_raw(raw_dir):
    paths = sorted(glob(os.path.join(raw_dir, "*")))
    assert len(paths) == 123, f"expected 61 acc + 61 gyro + labels.txt in {raw_dir}, got {len(paths)}"
    labels = np.loadtxt(os.path.join(raw_dir, "labels.txt"), dtype=int)  # exp, user, act, start, end (1-based, incl.)
    recs = {}
    for p in paths:
        m = re.match(r"(acc|gyro)_exp(\d+)_user(\d+)\.txt$", os.path.basename(p))
        if m:
            recs.setdefault((int(m[2]), int(m[3])), {})[m[1]] = p
    assert len(recs) == 61 and all(len(v) == 2 for v in recs.values())
    return paths, labels, recs


def load_subjects(path):
    return sorted(set(np.loadtxt(path, dtype=int).ravel().tolist()))


def global_channel_std(recs, users):
    """Per-channel std over all recordings of the given users (the training subjects)."""
    out = {}
    for sensor in SENSORS:
        x = np.concatenate([np.loadtxt(r[sensor]) for (exp, user), r in recs.items() if user in users])
        out[sensor] = x.std(axis=0)
    return out


# ===========================================================================
# Burst placement
# ===========================================================================
def place_bursts(segments, n_samples, burst_len, n_bursts, rng, max_tries=10000):
    """segments: array of (start, end) 0-based, end exclusive. Returns sorted list of (start, end)."""
    segs = [(s, min(e, n_samples)) for s, e in segments if min(e, n_samples) - s >= burst_len]
    if not segs:
        return []
    lens = np.array([e - s - burst_len + 1 for s, e in segs], dtype=float)  # number of valid starts
    prob = lens / lens.sum()
    taken = np.zeros(n_samples, dtype=bool)
    bursts = []
    for _ in range(max_tries):
        if len(bursts) == n_bursts:
            break
        k = rng.choice(len(segs), p=prob)
        start = segs[k][0] + int(rng.integers(0, lens[k]))
        if taken[start:start + burst_len].any():
            continue
        taken[start:start + burst_len] = True
        bursts.append((start, start + burst_len))
    return sorted(bursts)


def rec_seed(seed, exp, user, *extra):
    return [seed, exp, user, *[int(round(e * 1000)) if isinstance(e, float) else int(e) for e in extra]]


# ===========================================================================
# Worker
# ===========================================================================
_G = {}  # per-process globals (raw data cache)


def _init(raw_dir, out_dir, seed, sigma, test_users, overwrite):
    paths, labels, recs = load_raw(raw_dir)
    _G.update(raw_dir=os.path.abspath(raw_dir), out_dir=out_dir, seed=seed, sigma=sigma,
              labels=labels, recs=recs, test_users=set(test_users), overwrite=overwrite, cache={})


def _get(path):
    if path not in _G["cache"]:
        _G["cache"][path] = np.loadtxt(path)
    return _G["cache"][path]


def run_config(job):
    sensor, axes, p = job
    cid = config_id(sensor, axes, p)
    cdir = os.path.join(_G["out_dir"], cid)
    rdir = os.path.join(cdir, "RawData")
    done_flag = os.path.join(cdir, "config.json")
    if os.path.exists(done_flag) and not _G["overwrite"]:
        return cid, "skipped"
    os.makedirs(rdir, exist_ok=True)

    seed, sigma, labels = _G["seed"], _G["sigma"][sensor], _G["labels"]
    cols = [AXIS_IDX[a] for a in axes]
    other = [s for s in SENSORS if s != sensor]
    burst_rows = []
    n_total = n_burst = 0                       # test-recording samples / samples inside a burst

    for (exp, user), files in sorted(_G["recs"].items()):
        # training subjects: completely clean (symlinks to the originals)
        if user not in _G["test_users"]:
            for s in SENSORS:
                _symlink(files[s], os.path.join(rdir, os.path.basename(files[s])))
            continue
        # untouched sensor(s): symlink
        for s in other:
            _symlink(files[s], os.path.join(rdir, os.path.basename(files[s])))

        x = _get(files[sensor]).copy()
        n = len(x)
        lab = labels[(labels[:, 0] == exp) & (labels[:, 1] == user)]
        segments = [(st - 1, en) for st, en in lab[:, 3:5]]          # -> 0-based, end exclusive

        rng_place = np.random.default_rng(rec_seed(seed, exp, user, p["burst_len"], p["n_bursts"]))
        bursts = place_bursts(segments, n, p["burst_len"], p["n_bursts"], rng_place)
        idx = np.concatenate([np.arange(s, e) for s, e in bursts]) if bursts else np.array([], int)

        for c in cols:
            # common random numbers: same (V, W) for every alpha/beta/scale
            rng_noise = np.random.default_rng(
                rec_seed(seed, exp, user, p["burst_len"], p["n_bursts"], 100 + 10 * list(SENSORS).index(sensor) + c))
            V = rng_noise.uniform(-np.pi / 2, np.pi / 2, len(idx))
            W = rng_noise.exponential(1.0, len(idx))
            eta = p["scale"] * sigma[c] * cms_transform(V, W, p["alpha"], p["beta"])
            if p.get("clip") is not None:
                eta = np.clip(eta, -p["clip"] * sigma[c], p["clip"] * sigma[c])
            x[idx, c] += eta
        n_total += n
        n_burst += len(idx)

        out_path = os.path.join(rdir, os.path.basename(files[sensor]))
        if os.path.islink(out_path):
            os.remove(out_path)
        np.savetxt(out_path, x, fmt=FLOAT_FMT)
        burst_rows += [(os.path.basename(files[sensor]), exp, user, s, e) for s, e in bursts]

    _symlink(os.path.join(_G["raw_dir"], "labels.txt"), os.path.join(rdir, "labels.txt"))
    pd.DataFrame(burst_rows, columns=["file", "exp", "user", "start", "end"]).to_csv(
        os.path.join(cdir, "bursts.csv"), index=False)
    meta = dict(config_id=cid, sensor=sensor, axes=list(axes),
                channels=[f"{sensor}_{a}" for a in axes], seed=seed,
                perturbed_users=sorted(_G["test_users"]), sigma_fit_on="train subjects",
                sigma={f"{sensor}_{a}": float(sigma[AXIS_IDX[a]]) for a in axes}, **p,
                n_bursts_placed=len(burst_rows), frac_samples_perturbed=n_burst / max(n_total, 1),
                parameterisation="Nolan S1 (scipy levy_stable default)")
    with open(done_flag, "w") as f:                                   # written last = completion marker
        json.dump(meta, f, indent=2)
    return cid, "done"


def _symlink(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst))), dst)


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="dataset/RawData")
    ap.add_argument("--out-dir", default="perturbed_data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-subjects", default="dataset/Train/subject_id_train.txt")
    ap.add_argument("--test-subjects", default="dataset/Test/subject_id_test.txt")
    ap.add_argument("--max-order", type=int, default=2, help="max channels perturbed together (same sensor)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--filter", default=None, help="regex on config_id, e.g. '^acc_X__' or 'a1.5'")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N configs (testing)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    grid = build_grid(args.max_order)
    if args.filter:
        grid = [g for g in grid if re.search(args.filter, config_id(*g))]
    if args.limit:
        grid = grid[:args.limit]

    _, _, recs = load_raw(args.raw_dir)
    train_users, test_users = load_subjects(args.train_subjects), load_subjects(args.test_subjects)
    assert not set(train_users) & set(test_users), "train/test subjects overlap"
    per_cfg_mb = sum(os.path.getsize(r["acc"]) for (e, u), r in recs.items() if u in test_users) / 1e6 * 0.75
    print(f"{len(grid)} configs ({len(channel_sets(args.max_order))} channel sets x "
          f"{int(np.prod([len(v) for v in GRID.values()]))} parameter points); "
          f"~{per_cfg_mb:.0f} MB each, ~{len(grid) * per_cfg_mb / 1e3:.1f} GB total", flush=True)
    if args.dry_run:
        for g in grid:
            print(" ", config_id(*g))
        return

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"perturbing test subjects {test_users}; sigma from {len(train_users)} train subjects", flush=True)
    sigma = global_channel_std(recs, set(train_users))
    print({k: np.round(v, 4).tolist() for k, v in sigma.items()}, flush=True)

    # group by sensor so each worker's file cache stays useful
    t0 = time.time()
    init_args = (args.raw_dir, args.out_dir, args.seed, sigma, test_users, args.overwrite)
    if args.jobs > 1:
        with Pool(args.jobs, initializer=_init, initargs=init_args) as pool:
            for i, (cid, status) in enumerate(pool.imap_unordered(run_config, grid), 1):
                print(f"[{i}/{len(grid)}] {status:7s} {cid}  ({time.time() - t0:.0f}s)", flush=True)
    else:
        _init(*init_args)
        for i, job in enumerate(grid, 1):
            cid, status = run_config(job)
            print(f"[{i}/{len(grid)}] {status:7s} {cid}  ({time.time() - t0:.0f}s)", flush=True)

    # manifest of everything present in out_dir
    rows = []
    for f in sorted(glob(os.path.join(args.out_dir, "*", "config.json"))):
        with open(f) as fh:
            m = json.load(fh)
        m["channels"] = "+".join(m["channels"]); m["axes"] = "".join(m["axes"]); m.pop("sigma"); m.pop("perturbed_users", None)
        rows.append(m)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "manifest.csv"), index=False)
    print(f"manifest: {len(rows)} configs -> {os.path.join(args.out_dir, 'manifest.csv')}")


if __name__ == "__main__":
    sys.exit(main())
