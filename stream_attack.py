"""
stream_attack.py -- the attack as ONE coherent modification of the sensor stream (not independent windows).

run_attacks.py attacks every 2.56 s window independently, although consecutive windows overlap by 50 %:
a burst written into the real signal shows up in up to three windows, and a window can contain parts of
two bursts. Here the attacker writes bursts into the continuous recording instead:

    * the test recordings are cut into consecutive BLOCKS of 128 samples, aligned with every other window
      ("home" windows, positions 0, 2, 4, ... of each run of consecutive windows);
    * ONE burst per block, inside the block (same limits as ThreatModel: L, A, C, alpha, gamma)
      -> budget "one burst per 2.56 s of signal";
    * every window is classified: home windows see their block's burst (plus nothing else), the windows in
      between ("straddling") see the second half of one block and the first half of the next, so possibly
      parts of two bursts;
    * Q queries per block. A query = classifying the windows that overlap the block.

Methods (all on the same random draw = random-1):
    random-1          one random burst per block (random corruption of the stream)
    random-Q          per block, best of Q random bursts (objective below)
    search-Q          per block, the local search of run_attacks.py (modes: full, placement+dist)
    window-transfer   bursts found by the PER-WINDOW attack (run_attacks.attack, search/full) on each home
                      window alone, then written into the stream -- what the per-window results would
                      look like in a real stream
Stream objective for a block: sum over the clean-correct windows overlapping it of max(margin, 0)
(margin = p_true - max other p; 0 once flipped). Blocks are optimised in two phases (even / odd block
index within a run): blocks of one phase never share a window, so they can be optimised in parallel.

Outputs (per arch / seed / fold) in <out-dir>/stream__<arch>__<tag>__s<seed>[__f<fold>]/:
    summary.csv        clean_acc, adv_acc, asr (all windows), asr_home, asr_straddle per method
    bursts.csv.gz      per window and method: success etc. (same columns bootstrap_results.py reads)
    schedule.csv.gz    per block and method: the burst actually written into the recording
                       (channels, alpha, gamma, start/end sample in the raw file)

    python stream_attack.py --arch cnn --seed 0 --models-dir models/seed0 --out-dir results/runs/seed0
"""
import argparse
import os
import time
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from models import Pipeline
from raw_windows import ACTIVITY_NAMES, STEP, WINDOW, fold_split, load_dataset, sigma_for, split
from run_attacks import BASELINE_K, attack, keys_for, margins
from threat_model import ThreatModel, burst_noise, describe, mutate, put, random_candidates, resample, take


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


# ===========================================================================
# Stream geometry
# ===========================================================================
def stream_geometry(exp, start):
    """Windows (sorted as in the dataset) -> blocks and window/block relations.

    Returns dict with
        home      (n_blocks,) index of each block's home window
        phase     (n_blocks,) 0/1 -- blocks of one phase never share a window
        rel_w, rel_b, rel_d   one row per (window, overlapping block): block start - window start
        role      (n_windows,) 'home' | 'straddle'
    """
    n = len(start)
    run_pos = np.zeros(n, int)
    for i in range(1, n):
        if exp[i] == exp[i - 1] and start[i] - start[i - 1] == STEP:
            run_pos[i] = run_pos[i - 1] + 1
    is_home = run_pos % 2 == 0
    home = np.flatnonzero(is_home)
    block_of = -np.ones(n, int)
    block_of[home] = np.arange(len(home))
    phase = (run_pos[home] // 2) % 2
    rel_w, rel_b, rel_d = [], [], []
    for i in range(n):
        if is_home[i]:
            rel_w.append(i); rel_b.append(block_of[i]); rel_d.append(0)
        else:
            rel_w.append(i); rel_b.append(block_of[i - 1]); rel_d.append(-STEP)       # previous block
            if i + 1 < n and run_pos[i + 1] == run_pos[i] + 1:                         # next block, if any
                rel_w.append(i); rel_b.append(block_of[i + 1]); rel_d.append(STEP)
    return dict(home=home, phase=phase, rel_w=np.array(rel_w), rel_b=np.array(rel_b), rel_d=np.array(rel_d),
                role=np.where(is_home, "home", "straddle"))


def perturb_windows(tm, X, cand, sigma, geo, windows):
    """Raw windows `windows` (indices) with every overlapping block's burst added at its stream position."""
    windows = np.asarray(windows)
    local = -np.ones(len(X), int)
    local[windows] = np.arange(len(windows))
    r = np.flatnonzero(local[geo["rel_w"]] >= 0)
    Xp = np.array(X[windows], dtype=np.float32, copy=True)
    if not len(r):
        return Xp
    b = geo["rel_b"][r]
    sub = take(cand, b)
    eta, sens = burst_noise(tm, sub, sigma)                                         # (R, 3, L)
    t = sub["start"][:, None] + geo["rel_d"][r][:, None] + np.arange(tm.burst_len)  # (R, L) time in window
    valid = (t >= 0) & (t < WINDOW)
    eta = eta * valid[:, None, :]
    rows = local[geo["rel_w"][r]][:, None, None]
    chans = (sens[:, None] * 3 + np.arange(3))[:, :, None]
    np.add.at(Xp, (np.broadcast_to(rows, eta.shape), np.broadcast_to(chans, eta.shape),
                   np.broadcast_to(np.clip(t, 0, WINDOW - 1)[:, None, :], eta.shape)), eta.astype(np.float32))
    return Xp


def block_loss(pipe, tm, X, y, cc, cand, sigma, geo, blocks):
    """Stream objective for each block in `blocks`: sum of max(margin, 0) over clean-correct windows touched."""
    blocks = np.asarray(blocks)
    in_set = np.zeros(len(geo["home"]), bool); in_set[blocks] = True
    r = np.flatnonzero(in_set[geo["rel_b"]])
    win = np.unique(geo["rel_w"][r])
    m = np.zeros(len(X))
    if len(win):
        m[win] = margins(pipe, perturb_windows(tm, X, cand, sigma, geo, win), y[win])
    contrib = np.where(cc[geo["rel_w"][r]], np.maximum(m[geo["rel_w"][r]], 0), 0)
    loss = np.zeros(len(geo["home"]))
    np.add.at(loss, geo["rel_b"][r], contrib)
    return loss[blocks]


def stream_search(pipe, tm, X, y, cc, sigma, geo, base, method, mode, rng):
    keys = keys_for(mode)
    cand = {k: v.copy() for k, v in base.items()}
    n_explore = max(1, int(round(0.2 * tm.queries)))
    for ph in (0, 1):
        blocks = np.flatnonzero(geo["phase"] == ph)
        loss = block_loss(pipe, tm, X, y, cc, cand, sigma, geo, blocks)
        for q in range(2, tm.queries + 1):
            act = blocks[loss > 0]
            if not len(act):
                break
            cur = take(cand, act)
            prop = resample(tm, cur, keys, rng) if (method == "random" or q <= n_explore) else mutate(tm, cur, keys, rng)
            trial = {k: v.copy() for k, v in cand.items()}
            put(trial, act, prop)
            new = block_loss(pipe, tm, X, y, cc, trial, sigma, geo, act)
            better = new < loss[np.searchsorted(blocks, act)]
            put(cand, act[better], take(prop, better))
            loss[np.searchsorted(blocks, act[better])] = new[better]
    return cand


# ===========================================================================
# Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--models-dir", default="models/seed0")
    ap.add_argument("--out-dir", default="results/runs/seed0")
    ap.add_argument("--queries", type=int, default=None)
    ap.add_argument("--max-windows", type=int, default=None, help="first N test windows only (quick tests)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))

    tm = ThreatModel() if args.queries is None else replace(ThreatModel(), queries=args.queries)
    run_id = f"stream__{args.arch}__{tm.tag()}__s{args.seed}" + (f"__f{args.fold}" if args.fold >= 0 else "")
    out = os.path.join(args.out_dir, run_id)
    if os.path.exists(os.path.join(out, "summary.csv")) and not args.overwrite:
        print(f"skip {run_id} (done)")
        return

    d = load_dataset()
    fit_u, val_u, test_u = fold_split(d, args.fold)
    sigma = d["sigma"] if args.fold < 0 else sigma_for(d, fit_u + val_u)
    te = np.flatnonzero(split(d, test_u))
    if args.max_windows:
        te = te[:args.max_windows]
    X, y = d["X"][te], d["y"][te]
    exp, start, user = d["exp"][te], d["start"][te], d["user"][te]
    geo = stream_geometry(exp, start)
    nb = len(geo["home"])
    print(f"== {run_id}: {len(te)} windows, {nb} blocks ({(geo['role'] == 'straddle').sum()} straddling windows)",
          flush=True)

    pipe = Pipeline.load(os.path.join(args.models_dir, f"{args.arch}_k{BASELINE_K}.pt"))
    clean_pred = pipe.predict(X)
    cc = clean_pred == y
    base = random_candidates(tm, nb, np.random.default_rng(_seed(args.seed, "stream-base", tm.tag(), args.fold)))

    cands = {("random-1", "-"): base}
    for method, mode in [("random", "full"), ("search", "full"), ("search", "placement+dist")]:
        t0 = time.time()
        rng = np.random.default_rng(_seed(args.seed, "stream", method, mode, args.fold))
        cands[(f"{method}-Q", mode)] = stream_search(pipe, tm, X, y, cc, sigma, geo, base, method, mode, rng)
        print(f"   {method}-Q/{mode}: {time.time() - t0:.0f}s", flush=True)
    # per-window attack on the home windows alone, then written into the stream
    h = geo["home"]
    hcc = np.flatnonzero(cc[h])
    t0 = time.time()
    best, *_ = attack(pipe, X[h[hcc]], y[h[hcc]], sigma, tm, "search", "full", take(base, hcc),
                      np.random.default_rng(_seed(args.seed, "stream-window", args.fold)))
    wt = {k: v.copy() for k, v in base.items()}
    put(wt, hcc, best)
    cands[("window-transfer", "full")] = wt
    print(f"   window-transfer: {time.time() - t0:.0f}s", flush=True)

    rows, wins, sched = [], [], []
    meta = dict(exp="stream", arch=args.arch, seed=args.seed, fold=args.fold, run_id=run_id,
                pipeline=pipe.name, **tm.as_dict())
    for (method, mode), cand in cands.items():
        adv_pred = pipe.predict(perturb_windows(tm, X, cand, sigma, geo, np.arange(len(X))))
        succ = cc & (adv_pred != y)
        row = dict(meta, method=method, mode=mode, n_eval=len(y), clean_acc=cc.mean(),
                   adv_acc=float((adv_pred == y).mean()), asr=succ.sum() / max(cc.sum(), 1))
        for role in ("home", "straddle"):
            m = geo["role"] == role
            row[f"asr_{role}"] = succ[m].sum() / max(cc[m].sum(), 1)
        if method == "window-transfer":      # the same bursts, each home window evaluated in isolation
            from threat_model import apply_bursts
            iso = pipe.predict(apply_bursts(tm, X[h], cand, sigma))
            row["asr_home_isolated"] = (cc[h] & (iso != y[h])).sum() / max(cc[h].sum(), 1)
        rows.append(row)
        print(f"   {method:16s} {mode:15s} adv_acc {row['adv_acc']:.3f}  ASR {row['asr']:.3f}  "
              f"(home {row['asr_home']:.3f}, straddle {row['asr_straddle']:.3f}"
              + (f", home isolated {row['asr_home_isolated']:.3f})" if "asr_home_isolated" in row else ")"),
              flush=True)
        wins.append(pd.DataFrame(dict(user=user, rec_exp=exp, window_start=start, role=geo["role"],
                                      activity=np.array(ACTIVITY_NAMES)[y], clean_pred=np.array(ACTIVITY_NAMES)[clean_pred],
                                      adv_pred=np.array(ACTIVITY_NAMES)[adv_pred], attacked=cc, success=succ,
                                      **{k: v for k, v in meta.items() if k in ("exp", "arch", "seed", "fold",
                                                                                "run_id", "pipeline")},
                                      method=method, mode=mode)))
        desc = describe(tm, cand)
        s0 = start[h] + cand["start"]
        sched.append(pd.DataFrame(dict(user=user[h], rec_exp=exp[h], block_start=start[h], **desc,
                                       start_in_recording=s0, end_in_recording=s0 + tm.burst_len,
                                       method=method, mode=mode)))
    os.makedirs(out, exist_ok=True)
    pd.concat(wins).to_csv(os.path.join(out, "bursts.csv.gz"), index=False)
    pd.concat(sched).to_csv(os.path.join(out, "schedule.csv.gz"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
