"""
plot_asr.py -- combine output/perturbed_eval/parts/*.csv (evaluate_perturbed.py) and draw ASR heatmaps
(alpha x beta) for every model.

    python plot_asr.py [--group hit|all|spill]

Writes to output/perturbed_eval/:
    asr_per_config.csv            one row per config x model, mean over seeds 0..2 (+ sd)
    asr_summary_by_model.csv      per model x sensor x n_axes, mean over alpha, beta and channel sets
    figures/overview_<group>.png/.pdf  every model; columns = accelerometer / gyroscope x single axis / two axes
                                  (two-axis = both axes perturbed at once; averaged over the channel sets)
    figures/<family>_<arch>_<group>.png  one model; one panel per channel set, single axes and axis pairs
                                  separated
ASR = misclassified under perturbation / correct on clean input; group 'hit' = windows overlapping a burst.
"""
import argparse
import glob
import shutil
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = "output/perturbed_eval"
TEXT_FIG = "texts/figures"
# sequential blue ramp (dataviz reference palette, steps 100..700)
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
         "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("asr_blues", BLUES)
INK, INK2 = "#1f1f1f", "#5c5c5c"
MODELS = [("tabular (561 features)", a) for a in ["svm_linear", "svm_rbf", "logreg", "xgb", "rf", "mlp"]] + \
         [("NN (raw windows)", a) for a in ["cnn", "gru"]]   # "feat" (raw-window MLP) left out of the write-up
NICE = {"svm_linear": "Linear SVM", "svm_rbf": "RBF SVM", "logreg": "Logistic regression", "xgb": "XGBoost",
        "rf": "Random forest", "mlp": "Feature MLP", "cnn": "1D CNN", "gru": "GRU", "feat": "Raw-data MLP"}
GROUP_TXT = {"hit": "windows overlapping a burst", "spill": "windows ≤5 s after a burst (no overlap)",
             "all": "all test windows"}
SENSOR_TXT = {"acc": "Accelerometer", "gyro": "Gyroscope"}
SINGLE, PAIRS = ["X", "Y", "Z"], ["XY", "XZ", "YZ"]


def load():
    parts = sorted(glob.glob(os.path.join(OUT, "parts", "*.csv")))
    d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    return d


def per_config(d):
    keys = ["config_id", "sensor", "axes", "n_axes", "alpha", "beta", "family", "arch"]
    agg = {}
    for g in ["hit", "spill", "all"]:
        agg[f"asr_{g}"] = (f"asr_{g}", "mean")
        agg[f"asr_{g}_sd"] = (f"asr_{g}", "std")
        agg[f"n_{g}"] = (f"n_{g}", "first")
    agg["clean_acc"] = ("clean_acc", "mean")
    agg["n_seeds"] = ("seed", "nunique")
    return d.groupby(keys).agg(**agg).reset_index()


def grid(sub, col):
    t = sub.pivot_table(index="alpha", columns="beta", values=col, aggfunc="mean")
    return t.sort_index(ascending=False)


def draw(ax, t, show_x=True, show_y=True, fs=6.5):
    im = ax.imshow(t.to_numpy(), cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=fs,
                        color="white" if v > 0.55 else INK)
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels([f"{b:g}" for b in t.columns] if show_x else [], fontsize=7, color=INK2)
    ax.set_yticks(range(t.shape[0]))
    ax.set_yticklabels([f"{a:g}" for a in t.index] if show_y else [], fontsize=7, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(-.5, t.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, t.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    return im


def colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, .25, .5, .75, 1])
    cb.set_ticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
    cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.outline.set_visible(False)
    cb.set_label("ASR (cell values in %)", fontsize=7.5, color=INK2)


def model_figure(pc, family, arch, group, path):
    sub = pc[(pc.family == family) & (pc.arch == arch)]
    fig = plt.figure(figsize=(13.5, 6.4))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 0.22, 1, 1, 1], hspace=0.38, wspace=0.12,
                          left=0.07, right=0.99, top=0.80, bottom=0.17)
    im = None
    for r, sensor in enumerate(["acc", "gyro"]):
        for c, axes in enumerate(SINGLE + PAIRS):
            ax = fig.add_subplot(gs[r, c if c < 3 else c + 1])
            t = grid(sub[(sub["sensor"] == sensor) & (sub["axes"] == axes)], f"asr_{group}")
            im = draw(ax, t, show_x=(r == 1), show_y=(c in (0, 3)))
            short = {"acc": "Acc.", "gyro": "Gyro."}[sensor]
            label = f"{short} {axes}" if len(axes) == 1 else f"{short} {axes[0]} + {axes[1]}"
            ax.set_title(label, fontsize=8.5, color=INK, pad=4)
            if c in (0, 3):
                ax.set_ylabel("α (tail heaviness)", fontsize=7.5, color=INK2)
            if r == 1:
                ax.set_xlabel("β (skewness)", fontsize=7.5, color=INK2)
    clean = sub["clean_acc"].iloc[0]
    fig.text(0.07, 0.955, f"{NICE[arch]} — {family}: attack success rate on {GROUP_TXT[group]}",
             fontsize=12, color=INK, weight="semibold")
    fig.text(0.07, 0.915, f"Trained on clean data (official UCI split), mean of 3 seeds. Clean test accuracy "
             f"{100 * clean:.1f} %. ASR = share of clean-correct windows misclassified after the bursts. "
             f"Noise: S0 α-stable, scale 1 (raw units), 25-sample bursts.", fontsize=8, color=INK2)
    fig.text(0.255, 0.855, "ONE AXIS perturbed", ha="center", fontsize=9, color=INK, weight="semibold")
    fig.text(0.765, 0.855, "TWO AXES of the same sensor perturbed together", ha="center", fontsize=9,
             color=INK, weight="semibold")
    colorbar(fig, im, [0.40, 0.05, 0.22, 0.022])
    fig.savefig(path, dpi=150, facecolor="white")
    fig.savefig(os.path.splitext(path)[0] + ".pdf", facecolor="white")
    plt.close(fig)


def overview_figure(pc, group, path):
    cols = [("acc", 1), ("acc", 2), ("gyro", 1), ("gyro", 2)]
    fig, axs = plt.subplots(len(MODELS), 4, figsize=(9.5, 2.05 * len(MODELS) + 1.2),
                            gridspec_kw=dict(hspace=0.45, wspace=0.1, left=0.2, right=0.98, top=0.915, bottom=0.07))
    im = None
    for r, (family, arch) in enumerate(MODELS):
        for c, (sensor, k) in enumerate(cols):
            sub = pc[(pc.family == family) & (pc.arch == arch) & (pc.sensor == sensor) & (pc.n_axes == k)]
            t = grid(sub, f"asr_{group}")
            im = draw(axs[r, c], t, show_x=(r == len(MODELS) - 1), show_y=(c == 0), fs=6)
            if r == 0:
                axs[r, c].set_title(f"{SENSOR_TXT[sensor]}\n" + ("ONE axis\n(mean of X, Y, Z)" if k == 1 else
                                    "TWO axes together\n(mean of X+Y, X+Z, Y+Z)"), fontsize=8, color=INK)
        clean = pc[(pc.family == family) & (pc.arch == arch)]["clean_acc"].iloc[0]
        axs[r, 0].set_ylabel(f"{NICE[arch]}\n{family}\nclean acc {100 * clean:.1f} %\n\nα", fontsize=7.5,
                             color=INK, rotation=0, ha="right", va="center", labelpad=8)
    for c in range(4):
        axs[-1, c].set_xlabel("β", fontsize=7.5, color=INK2)
    fig.text(0.2, 0.975, f"Attack success rate on {GROUP_TXT[group]}: α (rows) × β (columns)",
             fontsize=12, color=INK, weight="semibold")
    fig.text(0.2, 0.955, "Mean of 3 seeds; cells in %. One-axis and two-axis bursts are shown separately.",
             fontsize=8, color=INK2)
    colorbar(fig, im, [0.45, 0.028, 0.3, 0.007])
    fig.savefig(path, dpi=150, facecolor="white")
    pdf = os.path.splitext(path)[0] + ".pdf"
    fig.savefig(pdf, facecolor="white")
    # the write-up (texts/) can only read files below its own folder: keep a copy there
    shutil.copy(pdf, os.path.join(TEXT_FIG, os.path.basename(pdf)))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", default=["hit", "all"], choices=["hit", "spill", "all"])
    args = ap.parse_args()
    d = load()
    n_cfg = d.config_id.nunique()
    print(f"{len(d)} rows, {n_cfg} configs, models {d.groupby(['family', 'arch']).ngroups}, "
          f"seeds {sorted(d.seed.unique())}")
    pc = per_config(d)
    pc.to_csv(os.path.join(OUT, "asr_per_config.csv"), index=False)
    s = pc.groupby(["family", "arch", "sensor", "n_axes"])[["clean_acc", "asr_hit", "asr_spill", "asr_all"]].mean()
    s.reset_index().to_csv(os.path.join(OUT, "asr_summary_by_model.csv"), index=False)
    fdir = os.path.join(OUT, "figures")
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(TEXT_FIG, exist_ok=True)
    for g in args.group:
        overview_figure(pc, g, os.path.join(fdir, f"overview_{g}.png"))
        for family, arch in MODELS:
            fam = "tabular" if family.startswith("tabular") else "nn"
            model_figure(pc, family, arch, g, os.path.join(fdir, f"{fam}_{arch}_{g}.png"))
    print(f"-> {OUT}/asr_per_config.csv, asr_summary_by_model.csv, figures/")


if __name__ == "__main__":
    main()
