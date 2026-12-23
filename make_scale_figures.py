"""
make_scale_figures.py -- shows that the noise scale (gamma = 1 in raw units, same for both sensors, no std
scaling, no clipping) was badly chosen: bursts are far outside the clean signal, often beyond the
sensor's physical range, and much more so for the accelerometer (g) than for the gyroscope (rad/s).

    python make_scale_figures.py

Noise numbers: the noise actually added in the 10 perturbation draws, regenerated from the seeds with the functions
of perturb_data.py and checked against the stored draw 0 (channel X, beta = 1; the noise distribution is
identical for every channel and both sensors). ASR numbers: output/replicates/full (replicates.py), mean over the
10 draws with its 95% confidence interval.

Writes (read by texts/scale_tables.typ)
    texts/clean_scale.csv      per sensor: clean SD, SD above 10 Hz, observed range, noise / clean ratios
    texts/noise_scale.csv      per alpha: |eta| median / 99th percentile / max, % of burst samples beyond the
                               sensor range, accelerometer and gyroscope
    texts/asr_by_sensor.csv    per model: ASR on windows hit by a burst, accelerometer vs gyroscope configs
    texts/figures/burst_example.pdf/.png   one burst in a test recording, clean vs perturbed, both sensors
    texts/figures/asr_by_sensor.pdf/.png   ASR (hit windows) against alpha, accelerometer vs gyroscope, per model
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

import perturb_data as pdt
import replicates as rp

RAW = "dataset/RawData"
PERT = "perturbed_data/caio"
OUT = "texts"
FIG = os.path.join(OUT, "figures")
FS = 50
ALPHAS = [2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5]
SENSORS = {"acc": dict(name="Accelerometer", unit="g"), "gyro": dict(name="Gyroscope", unit="rad/s")}
MODELS = [("tabular (561 features)", a) for a in ["svm_rbf", "logreg", "mlp", "svm_linear", "rf", "xgb"]] + \
         [("NN (raw windows)", a) for a in ["cnn", "gru"]]   # "feat" (raw-window MLP) left out of the write-up
NICE = {"svm_linear": "Linear SVM", "svm_rbf": "RBF SVM", "logreg": "Logistic regression", "xgb": "XGBoost",
        "rf": "Random forest", "mlp": "Feature MLP", "cnn": "1D CNN", "gru": "GRU",
        "feat": "Raw-data MLP"}
# validated default palette (dataviz skill), slots 1-2 + text inks
COL = {"acc": "#257de0", "gyro": "#f47230"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


def cid(sensor, alpha, beta=1):
    return f"{sensor}_X__a{alpha:g}_b{beta:g}_s1_L25_n20"


def sensor_range(sensor):
    """Saturation level seen in the clean recordings (the phone's full scale), rounded."""
    m = max(np.abs(np.loadtxt(f)).max() for f in glob.glob(f"{RAW}/{sensor}_*.txt"))
    return float(np.round(m))


def clean_scale():
    b, a = butter(4, 10 / (FS / 2), "high")
    rows = []
    for s in SENSORS:
        X = [np.loadtxt(f) for f in sorted(glob.glob(f"{RAW}/{s}_*.txt"))]
        sd = np.concatenate(X).std(0).mean()
        hf = np.concatenate([filtfilt(b, a, x, axis=0) for x in X]).std(0).mean()
        rows.append(dict(sensor=SENSORS[s]["name"], key=s, unit=SENSORS[s]["unit"], clean_sd=sd, hf_sd=hf,
                         range=sensor_range(s)))
    return pd.DataFrame(rows)


def burst_noise(sensor, alpha):
    """|eta| and |perturbed value| at every burst sample of channel X (beta = 1)."""
    d = os.path.join(PERT, cid(sensor, alpha))
    br = pd.read_csv(os.path.join(d, "bursts.csv"))
    eta, val = [], []
    for fn, g in br.groupby("file"):
        c = np.loadtxt(os.path.join(RAW, fn))[:, 0]
        p = np.loadtxt(os.path.join(d, "RawData", fn))[:, 0]
        idx = np.concatenate([np.arange(s, e) for s, e in zip(g["start"], g["end"])])
        eta.append(np.abs(p[idx] - c[idx]))
        val.append(np.abs(p[idx]))
    return np.concatenate(eta), np.concatenate(val)


def draw_noise(sensor, alphas, seed):
    """alpha -> (|eta|, |perturbed value|) at the burst samples of channel X, beta = 1, for one draw."""
    _, labels, recs = pdt.load_raw(RAW)
    users = pdt.load_subjects("dataset/Test/subject_id_test.txt")
    L, n = pdt.GRID["burst_len"][0], pdt.GRID["n_bursts"][0]
    out = {al: ([], []) for al in alphas}
    for (exp, user), files in sorted(recs.items()):
        if user not in users:
            continue
        if files[sensor] not in _CLEAN:
            _CLEAN[files[sensor]] = np.loadtxt(files[sensor])[:, 0]
        x = _CLEAN[files[sensor]]
        lab = labels[(labels[:, 0] == exp) & (labels[:, 1] == user)]
        bursts = pdt.place_bursts([(st - 1, en) for st, en in lab[:, 3:5]], len(x), L, n,
                                  np.random.default_rng(pdt.rec_seed(seed, exp, user, L, n)))
        idx = np.concatenate([np.arange(s, e) for s, e in bursts])
        rng = np.random.default_rng(pdt.rec_seed(seed, exp, user, L, n, 100 + 10 * list(SENSORS).index(sensor)))
        V, W = rng.uniform(-np.pi / 2, np.pi / 2, len(idx)), rng.exponential(1.0, len(idx))
        for al in alphas:
            eta = pdt.stable_s0(V, W, al, 1.0)
            out[al][0].append(np.abs(eta))
            out[al][1].append(np.abs(x[idx] + eta))
    return {al: (np.concatenate(e), np.concatenate(v)) for al, (e, v) in out.items()}


_CLEAN = {}


def sig(x, n=3):
    """Compact significant-figure string; Typst renders it as is."""
    if x >= 1e4:
        e = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e:.1f}·10^{e}"
    return f"{x:.{n}g}" if x < 100 else f"{x:,.0f}"


def noise_scale(cs):
    rng = dict(zip(cs["key"], cs["range"]))
    draws = {s: [draw_noise(s, ALPHAS, r) for r in range(rp.N_DRAWS)] for s in SENSORS}
    for s in SENSORS:                                             # draw 0 = the stored data
        for al in (2.0, 1.0):
            assert np.allclose(np.sort(draws[s][0][al][1]), np.sort(burst_noise(s, al)[1]), rtol=1e-6)
    rows = []
    for al in ALPHAS:
        r = dict(alpha=f"{al:g}")
        etas = []
        for s in SENSORS:
            etas += [d[al][0] for d in draws[s]]
            c = rp.ci(pd.DataFrame([[100 * np.mean(d[al][1] > rng[s]) for d in draws[s]]])).iloc[0]
            r[f"beyond_{s}_pct"], r[f"beyond_{s}_ci"] = f"{c['mean']:.1f}", f"{c['half']:.1f}"
        e = np.concatenate(etas)
        r.update(eta_median=f"{np.median(e):.2f}", eta_p99=sig(np.percentile(e, 99)), eta_max=sig(e.max()))
        rows.append(r)
    return pd.DataFrame(rows)


def write_clean(cs):
    out = cs.copy()
    # median |eta| is ~1 raw unit at every alpha (0.95-1.15): ratios use 1
    out["noise_over_sd"] = (1 / out["clean_sd"]).map(lambda v: f"{v:.1f}")
    out["noise_over_hf"] = (1 / out["hf_sd"]).map(lambda v: f"{v:.0f}")
    out["clean_sd"] = out["clean_sd"].map(lambda v: f"{v:.2f}")
    out["hf_sd"] = out["hf_sd"].map(lambda v: f"{v:.3f}")
    out["range"] = out["range"].map(lambda v: f"±{v:g}")
    out.drop(columns="key").to_csv(os.path.join(OUT, "clean_scale.csv"), index=False)


def asr_by_sensor():
    d = rp.load()
    t = rp.mean_ci(d, ["family", "arch", "sensor"])
    rows = []
    for fam, a in MODELS:
        acc, gyro = t.loc[(fam, a, "acc")], t.loc[(fam, a, "gyro")]
        rows.append(dict(family="Tabular (561 features)" if fam.startswith("tabular") else "Neural (raw windows)",
                         model=NICE[a], acc_pct=f"{acc['mean']:.1f}", acc_ci=f"{acc['half']:.1f}",
                         gyro_pct=f"{gyro['mean']:.1f}", gyro_ci=f"{gyro['half']:.1f}",
                         ratio=f"{acc['mean'] / gyro['mean']:.1f}"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "asr_by_sensor.csv"), index=False)
    return d


def save(fig, name):
    """Vector PDF (used by the write-up) + a PNG preview."""
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300)


def style(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(INK2)
        ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def burst_example(cs, alphas=(2.0, 1.0)):
    """One burst (the first one placed in a walking segment), clean vs perturbed, channel X.
    Burst placement depends only on the recording, so both sensors are hit at the same samples."""
    rng = dict(zip(cs["key"], cs["range"]))
    br = pd.read_csv(os.path.join(PERT, cid("acc", 2.0), "bursts.csv"))
    lab = np.loadtxt(os.path.join(RAW, "labels.txt"), dtype=int)
    walk = lab[lab[:, 2] == 1]
    pick = None
    for _, b in br.iterrows():
        seg = walk[(walk[:, 0] == b["exp"]) & (walk[:, 1] == b["user"])]
        if ((seg[:, 3] - 1 <= b["start"] - 100) & (seg[:, 4] >= b["end"] + 100)).any():
            pick = b
            break
    lo, hi = int(pick["start"]) - 75, int(pick["end"]) + 75
    t = (np.arange(lo, hi) - pick["start"]) / FS
    fig, axes = plt.subplots(2, len(alphas), figsize=(6.3, 3.6), sharex=True)
    for i, s in enumerate(SENSORS):
        fn = pick["file"].replace("acc_", f"{s}_")
        clean = np.loadtxt(os.path.join(RAW, fn))[lo:hi, 0]
        lim = 3 * rng[s] if s == "acc" else 1.6 * rng[s]
        for j, al in enumerate(alphas):
            ax = axes[i, j]
            style(ax)
            pert = np.loadtxt(os.path.join(PERT, cid(s, al), "RawData", fn))[lo:hi, 0]
            ax.axhspan(-rng[s], rng[s], color="#f2f2f2", zorder=0, linewidth=0)
            for y in (-rng[s], rng[s]):
                ax.axhline(y, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
            ax.plot(t, np.clip(pert, -lim, lim), color=COL[s], linewidth=1.0, zorder=2)
            ax.plot(t, clean, color=INK, linewidth=1.0, zorder=3)
            off = np.abs(pert) > lim
            if off.any():
                ax.scatter(t[off], np.sign(pert[off]) * lim, marker="^", s=12, color=COL[s], zorder=4,
                           clip_on=False)
                ax.scatter([], [])  # keep color cycle untouched
            ax.set_ylim(-lim * 1.05, lim * 1.05)
            if i == 0:
                ax.set_title(f"α = {al:g}" + (" (Gaussian)" if al == 2 else ""), fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(f"{SENSORS[s]['name']} X ({SENSORS[s]['unit']})", fontsize=7.5, color=INK)
            if i == 1:
                ax.set_xlabel("time from burst start (s)", fontsize=7.5, color=INK)
            ax.text(t[-1], rng[s], f"sensor limit ±{rng[s]:g}", fontsize=6.5, color=INK2, ha="right", va="bottom")
    h = [plt.Line2D([], [], color=INK, lw=1, label="clean"),
         plt.Line2D([], [], color=COL["acc"], lw=1, label="perturbed (accelerometer)"),
         plt.Line2D([], [], color=COL["gyro"], lw=1, label="perturbed (gyroscope)"),
         plt.Line2D([], [], color=INK2, marker="^", lw=0, markersize=4, label="beyond plot (clipped)")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "burst_example")
    plt.close(fig)


def asr_figure(d):
    t = rp.mean_ci(d, ["family", "arch", "sensor", "alpha"])
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.9), sharex=True, sharey=True)
    for ax, (fam, a) in zip(axes.flat, MODELS):
        style(ax)
        for s in SENSORS:
            y = t.loc[(fam, a, s)].reindex(sorted(ALPHAS))
            ax.fill_between(y.index, y["lo"], y["hi"], color=COL[s], alpha=0.22, linewidth=0)
            ax.plot(y.index, y["mean"], color=COL[s], linewidth=2, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(NICE[a], fontsize=8, color=INK)
        ax.set_ylim(0, 100)
        ax.set_xticks([0.5, 1, 1.5, 2])
        ax.set_xlim(2.08, 0.42)  # left -> right = heavier tails (explicit: invert_xaxis toggles shared axes)
    first = axes.flat[0]
    yl = t.loc[(MODELS[0][0], MODELS[0][1])]
    first.text(1.95, yl.loc[("acc", 2.0), "mean"] + 6, "accelerometer", color=INK, fontsize=6.5, ha="left")
    first.text(1.95, yl.loc[("gyro", 2.0), "mean"] - 12, "gyroscope", color=INK, fontsize=6.5, ha="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("ASR, hit windows (%)", fontsize=7.5, color=INK)
    for ax in axes[-1, :]:
        ax.set_xlabel("α (heavier tails →)", fontsize=7.5, color=INK)
    h = [plt.Line2D([], [], color=COL[s], lw=2, marker="o", markersize=3.5, label=SENSORS[s]["name"])
         for s in SENSORS]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "asr_by_sensor")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    cs = clean_scale()
    write_clean(cs)
    noise_scale(cs).to_csv(os.path.join(OUT, "noise_scale.csv"), index=False)
    d = asr_by_sensor()
    burst_example(cs)
    asr_figure(d)
    print(f"-> {OUT}/clean_scale.csv, noise_scale.csv, asr_by_sensor.csv, "
          f"{FIG}/burst_example.pdf, asr_by_sensor.pdf (+ .png)")


if __name__ == "__main__":
    main()
