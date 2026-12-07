"""
run_attacks.py -- random vs. attacker-selected bursts under the threat model, plus the median-filter defense.

Attacker (score-based black box): may query the deployed Pipeline (raw window in, class probabilities out)
at most Q times per window and minimises the margin  p_true - max_{j != true} p_j  (success when < 0).
Only windows the pipeline classifies correctly on clean input are attacked.

Methods (both use the same Q queries; query 1 is always the same random draw = random corruption):
    random : random search -- every query is a fresh uniform draw of the controllable coordinates
    search : 20 % random exploration, then local search (mutate one coordinate of the best burst so far,
             keep it if the margin drops) -- cheap, gradient-free, uses the query feedback
Control modes (what the attacker may choose; everything else stays at the random draw):
    placement       : channels + burst start
    dist            : alpha + gamma
    placement+dist  : both
    full            : both + the noise realisation itself

Experiments (13 per architecture x 3 architectures = 39 runs per seed; one SLURM array task each):
    main       default threat model; random/full + search in every control mode
    alpha      one alpha at a time (Gaussian vs alpha-stable at equal amplitude bound)
    amp / burst_len / channels   one-factor sweeps of A, L, C around the default
    defense    median-filter defense: test-time only (same model) and retrained, attacked by
               random corruption, by bursts transferred from the undefended model, and adaptively

Outputs per run: results/runs/<run_id>/{summary.csv, curves.csv, bursts.csv.gz}; combine them with
summarize_results.py.

    python run_attacks.py --list                       # show all runs
    python run_attacks.py --seed 1 --models-dir models/seed1 --out-dir results/runs/seed1 --task-id 0 --n-tasks 39
    python run_attacks.py --only main --arch cnn --queries 20 --n-eval 300     # quick test
"""
import argparse
import json
import os
import time
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from models import Pipeline
from raw_windows import ACTIVITY_NAMES, fold_split, load_dataset, sigma_for, split
from threat_model import (CONTROL_GROUPS, ThreatModel, apply_bursts, describe, mutate, put,
                          random_candidates, resample, take)

MODES = {"placement": ("placement",), "dist": ("dist",), "placement+dist": ("placement", "dist"),
         "full": ("placement", "dist", "noise")}
BASELINE_K = 3                                 # UCI preprocessing = undefended deployed system
DEFENSES = [  # (label, model trained with k, test-time k)
    ("no-median (retrained k1)", 1, 1),
    ("baseline (k3)", 3, 3),
    ("test-time k5", 3, 5), ("test-time k7", 3, 7), ("test-time k9", 3, 9),
    ("retrained k5", 5, 5), ("retrained k9", 9, 9),
]


def keys_for(mode):
    return tuple(k for g in MODES[mode] for k in CONTROL_GROUPS[g])


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


# ===========================================================================
# Attack
# ===========================================================================
def margins(pipe, X, y):
    p = pipe.proba(X)
    r = np.arange(len(y))
    pt = p[r, y].copy()
    p[r, y] = -np.inf
    return pt - p.max(1)


def attack(pipe, X, y, sigma, tm, method, mode, base, rng):
    """Returns best candidate, its margin, first successful query (inf = never), queries used."""
    keys = keys_for(mode)
    n, Q = len(X), tm.queries
    best = {k: v.copy() for k, v in base.items()}
    m = margins(pipe, apply_bursts(tm, X, best, sigma), y)
    first = np.where(m < 0, 1.0, np.inf)
    used = np.ones(n, int)
    n_explore = max(1, int(round(0.2 * Q)))
    for q in range(2, Q + 1):
        act = np.flatnonzero(np.isinf(first))
        if not len(act):
            break
        cur = take(best, act)
        prop = resample(tm, cur, keys, rng) if (method == "random" or q <= n_explore) else mutate(tm, cur, keys, rng)
        mq = margins(pipe, apply_bursts(tm, X[act], prop, sigma), y[act])
        used[act] = q
        better = mq < m[act]
        put(best, act[better], take(prop, better))
        m[act[better]] = mq[better]
        first[act[mq < 0]] = q
    return best, m, first, used


def evaluate(pipe, X, y, sigma, tm, cand):
    return pipe.predict(apply_bursts(tm, X, cand, sigma))


# ===========================================================================
# Bookkeeping
# ===========================================================================
def record(rows, curves, bursts, meta, pipe, tm, X, y, info, clean_pred, adv_pred, cand,
           first=None, used=None, margin=None):
    cc = clean_pred == y
    succ = cc & (adv_pred != y)
    row = dict(meta, pipeline=pipe.name, train_k=pipe.train_median_k, test_k=pipe.median_k, **tm.as_dict(),
               n_eval=len(y), clean_acc=float(cc.mean()), adv_acc=float((adv_pred == y).mean()),
               asr=float(succ.sum() / max(cc.sum(), 1)),
               mean_queries_success=float(used[succ[cc]].mean()) if used is not None and succ.any() else np.nan)
    rows.append(row)
    if first is not None:
        qs = np.arange(1, tm.queries + 1)
        asr_q = (first[None, :] <= qs[:, None]).mean(1)
        curves.append(pd.DataFrame(dict(meta, pipeline=pipe.name, q=qs, asr=asr_q)))
    desc = describe(tm, cand)
    df = pd.DataFrame(dict(user=info["user"], rec_exp=info["exp"], window_start=info["start"],
                           activity=np.array(ACTIVITY_NAMES)[y], clean_pred=np.array(ACTIVITY_NAMES)[clean_pred],
                           adv_pred=np.array(ACTIVITY_NAMES)[adv_pred], attacked=cc, success=succ, **desc))
    df["start_in_recording"] = df.window_start + df.burst_start     # 0-based sample index in RawData file
                                                                    # acc/gyro_exp<rec_exp>_user<user>.txt
    df["end_in_recording"] = df.start_in_recording + tm.burst_len   # exclusive
    if used is not None:
        q_full = np.zeros(len(y), int); q_full[cc] = used
        m_full = np.full(len(y), np.nan); m_full[cc] = margin
        df["queries"], df["margin"] = q_full, m_full
    for k, v in meta.items():
        df[k] = v
    df["pipeline"] = pipe.name
    bursts.append(df)
    print(f"    {pipe.name:28s} {meta['method']:9s} {meta['mode']:15s} clean {row['clean_acc']:.3f}  "
          f"adv {row['adv_acc']:.3f}  ASR {row['asr']:.3f}", flush=True)
    return row


def run_attacks_on(pipe, X, y, sigma, tm, base, attacks, seed, rows, curves, bursts, info, meta):
    """Attack every clean-correct window with each (method, mode); returns {(method, mode): full candidate}."""
    clean_pred = pipe.predict(X)
    cc = np.flatnonzero(clean_pred == y)
    out = {}
    for method, mode in attacks:
        t0 = time.time()
        rng = np.random.default_rng(_seed(seed, method, mode, pipe.name, tm.tag()))
        best, m, first, used = attack(pipe, X[cc], y[cc], sigma, tm, method, mode, take(base, cc), rng)
        cand = {k: v.copy() for k, v in base.items()}
        put(cand, cc, best)
        adv_pred = clean_pred.copy()
        adv_pred[cc] = evaluate(pipe, X[cc], y[cc], sigma, tm, best)
        record(rows, curves, bursts, dict(meta, method=method, mode=mode, seconds=round(time.time() - t0, 1)),
               pipe, tm, X, y, info, clean_pred, adv_pred, cand, first, used, m)
        out[(method, mode)] = cand
    return out


# ===========================================================================
# Experiments
# ===========================================================================
def experiment_list():
    runs = []
    for arch in ("cnn", "gru", "feat"):
        runs.append(dict(exp="main", arch=arch, tm={},
                         attacks=[("random", "full"), ("search", "placement"), ("search", "dist"),
                                  ("search", "placement+dist"), ("search", "full")]))
        for a in ThreatModel().alphas:
            runs.append(dict(exp="alpha", arch=arch, tm=dict(alphas=(a,)),
                             attacks=[("random", "full"), ("search", "full")]))
        for A in (1.0, 2.0, 6.0):
            runs.append(dict(exp="amp", arch=arch, tm=dict(amp=A), attacks=[("random", "full"), ("search", "full")]))
        for L in (12, 50):
            runs.append(dict(exp="burst_len", arch=arch, tm=dict(burst_len=L),
                             attacks=[("random", "full"), ("search", "full")]))
        for C in (1, 3):
            runs.append(dict(exp="channels", arch=arch, tm=dict(max_channels=C),
                             attacks=[("random", "full"), ("search", "full")]))
        runs.append(dict(exp="defense", arch=arch, tm={}, attacks=[("random", "full"), ("search", "full")]))
    return runs


def run_one(spec, d, X, y, info, args):
    tm = replace(ThreatModel(), **spec["tm"])
    if args.queries:
        tm = replace(tm, queries=args.queries)
    run_id = f"{spec['exp']}__{spec['arch']}__{tm.tag()}__s{args.seed}" + (f"__f{args.fold}" if args.fold >= 0 else "")
    out_dir = os.path.join(args.out_dir, run_id)
    if os.path.exists(os.path.join(out_dir, "summary.csv")) and not args.overwrite:
        print(f"skip {run_id} (done)", flush=True)
        return
    print(f"== {run_id}", flush=True)
    sigma = args.sigma
    # the random-corruption draw: identical for every method / pipeline of this run (paired comparisons)
    base_seed = _seed(args.seed, "base", tm.tag()) if args.fold < 0 else _seed(args.seed, "base", tm.tag(), args.fold)
    base = random_candidates(tm, len(y), np.random.default_rng(base_seed))
    rows, curves, bursts = [], [], []
    meta = dict(exp=spec["exp"], arch=spec["arch"], seed=args.seed, fold=args.fold, run_id=run_id)
    load = lambda k: Pipeline.load(os.path.join(args.models_dir, f"{spec['arch']}_k{k}.pt"))

    if spec["exp"] != "defense":
        run_attacks_on(load(BASELINE_K), X, y, sigma, tm, base, spec["attacks"], args.seed,
                       rows, curves, bursts, info, meta)
    else:
        # bursts the attacker found against the UNDEFENDED system (for the transfer / non-adaptive setting)
        p0 = load(BASELINE_K)
        found = run_attacks_on(p0, X, y, sigma, tm, base, [("search", "full")], args.seed,
                               [], [], [], info, meta)[("search", "full")]
        for label, train_k, test_k in DEFENSES:
            pipe = load(train_k).with_median(test_k)
            m = dict(meta, defense=label)
            clean_pred = pipe.predict(X)
            record(rows, curves, bursts, dict(m, method="random", mode="none (1 draw)", seconds=0), pipe, tm,
                   X, y, info, clean_pred, np.where(clean_pred == y, evaluate(pipe, X, y, sigma, tm, base), clean_pred),
                   base)
            record(rows, curves, bursts, dict(m, method="transfer", mode="full", seconds=0), pipe, tm,
                   X, y, info, clean_pred, np.where(clean_pred == y, evaluate(pipe, X, y, sigma, tm, found), clean_pred),
                   found)
            run_attacks_on(pipe, X, y, sigma, tm, base, [("search", "full")], args.seed,
                           rows, curves, bursts, info, m)

    os.makedirs(out_dir, exist_ok=True)
    pd.concat(bursts).to_csv(os.path.join(out_dir, "bursts.csv.gz"), index=False)
    if curves:
        pd.concat(curves).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
    with open(os.path.join(out_dir, "spec.json"), "w") as f:
        json.dump(dict(spec, threat_model=tm.as_dict(), seed=args.seed, fold=args.fold,
                       test_users=args.test_users, sigma=args.sigma.tolist(), n_eval=len(y)), f, indent=2, default=str)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)   # written last = done marker


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out-dir", default="results/runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = official split, 0..4 = subject CV fold "
                    "(models must come from train_classifiers.py --fold with the same value)")
    ap.add_argument("--n-eval", type=int, default=None, help="random subset of test windows (default: all)")
    ap.add_argument("--queries", type=int, default=None, help="override Q for every run (quick tests)")
    ap.add_argument("--only", default=None, help="comma-separated experiments to run (main,alpha,amp,...)")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))

    runs = [r for r in experiment_list()
            if (args.only is None or r["exp"] in args.only.split(",")) and (args.arch is None or r["arch"] == args.arch)]
    if args.list:
        for i, r in enumerate(runs):
            print(i, r["exp"], r["arch"], r["tm"], r["attacks"])
        return
    runs = runs[args.task_id::args.n_tasks]

    d = load_dataset()
    fit_users, val_users, test_users = fold_split(d, args.fold)
    args.test_users = test_users
    # attacker's noise reference: training subjects of this split (official split: identical to d["sigma"])
    args.sigma = d["sigma"] if args.fold < 0 else sigma_for(d, fit_users + val_users)
    te = np.flatnonzero(split(d, test_users))
    if args.n_eval and args.n_eval < len(te):
        te = np.sort(np.random.default_rng(_seed(args.seed, "eval")).choice(te, args.n_eval, replace=False))
    X, y = d["X"][te], d["y"][te]
    info = {k: d[k][te] for k in ("user", "exp", "start")}
    print(f"task {args.task_id}/{args.n_tasks}: {len(runs)} runs on {len(te)} test windows", flush=True)
    for spec in runs:
        t0 = time.time()
        run_one(spec, d, X, y, info, args)
        print(f"   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
