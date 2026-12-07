"""
summarize_results.py -- combine results/runs/*/ into tables and figures.

    python summarize_results.py
writes
    results/summary.csv                  one row per (run, pipeline, method, mode)
    results/curves.csv                   attack success rate vs. number of queries
    results/fig_queries_<arch>.png       ASR vs. queries, main experiment (random vs. search modes)
    results/fig_sweeps.png               ASR of random vs. search across alpha, A, L, C
and prints the main tables.
"""
import argparse
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = "results/runs"
OUT = "results"


def main():
    global RUNS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    RUNS, OUT = a.runs, a.out
    os.makedirs(OUT, exist_ok=True)
    s = [pd.read_csv(f) for f in sorted(glob(os.path.join(RUNS, "*", "summary.csv")))]
    if not s:
        print(f"no runs in {RUNS}")
        return
    s = pd.concat(s, ignore_index=True)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    c = [pd.read_csv(f) for f in sorted(glob(os.path.join(RUNS, "*", "curves.csv")))]
    c = pd.concat(c, ignore_index=True) if c else pd.DataFrame()
    c.to_csv(os.path.join(OUT, "curves.csv"), index=False)
    pd.set_option("display.width", 200)
    cols = ["arch", "method", "mode", "clean_acc", "adv_acc", "asr", "mean_queries_success"]

    main_ = s[s.exp == "main"]
    if len(main_):
        print("\n=== main: default threat model, undefended pipeline (k3) ===")
        print(main_[cols].round(3).to_string(index=False))
        for arch, g in c[c.exp == "main"].groupby("arch"):
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for (method, mode), h in g.groupby(["method", "mode"]):
                ax.plot(h.q, h.asr, label=f"{method} / {mode}")
            ax.set(xlabel="queries per window", ylabel="attack success rate", title=f"{arch}: random vs. selected")
            ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"fig_queries_{arch}.png"), dpi=150); plt.close(fig)

    sweeps = {"alpha": "alphas", "amp": "amp", "burst_len": "burst_len", "channels": "max_channels"}
    default = s[(s.exp == "main") & (s["mode"] == "full")]
    sw = []
    for exp, col in sweeps.items():
        g = pd.concat([s[s.exp == exp], default if exp != "alpha" else s.iloc[0:0]])
        g = g.assign(factor=exp, value=g[col].astype(str))
        sw.append(g)
    sw = pd.concat(sw)
    if len(sw):
        rnd1 = c[c.q == 1].groupby("run_id").asr.first() if len(c) else None
        piv = sw.pivot_table(index=["factor", "value", "arch"], columns="method", values="asr")
        piv.columns = [f"{m}-Q" for m in piv.columns]
        if rnd1 is not None:
            piv.insert(0, "random-1", sw[sw.method == "random"].set_index(["factor", "value", "arch"])
                       .run_id.map(rnd1).groupby(level=[0, 1, 2]).first())
        print("\n=== sweeps: ASR  (random-1 = one random burst = random corruption; random-Q = best of Q random "
              "bursts; search-Q = attacker-selected with Q queries) ===")
        print(piv.round(3).to_string())
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
        for ax, (factor, g) in zip(axes, sw.groupby("factor")):
            for (arch, method), h in g.groupby(["arch", "method"]):
                h = h.sort_values("value")
                ax.plot(h.value, h.asr, marker="o", label=f"{arch} {method}-Q")
            if rnd1 is not None:
                for arch, h in g[g.method == "random"].groupby("arch"):
                    h = h.sort_values("value")
                    ax.plot(h.value, h.run_id.map(rnd1), ls=":", marker="x", label=f"{arch} random-1")
            ax.set(title=factor, xlabel=sweeps[factor], ylabel="ASR"); ax.grid(alpha=.3)
        axes[0].legend(fontsize=6); fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_sweeps.png"), dpi=150); plt.close(fig)

    dfn = s[s.exp == "defense"]
    if len(dfn):
        print("\n=== defense: median filtering ===")
        print(dfn.pivot_table(index=["arch", "defense", "clean_acc"], columns="method", values="adv_acc",
                              sort=False).round(3).to_string())
    print(f"\n-> {OUT}/summary.csv, {OUT}/curves.csv, figures in {OUT}/")


if __name__ == "__main__":
    main()
