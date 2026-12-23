"""
make_fidelity_figures.py -- how closely do our 561 features match the authors' X_train/X_test,
before (pipeline of 2026-12-01, backed up in output/old_pipeline_2026-12-01/) and after the
Dec-2026 fixes (output/)?

The authors min-max scale every feature over train+test, i.e. their value is an affine function of
the raw feature. A correctly computed feature therefore has Pearson R^2 = 1 with theirs, which is the
fidelity measure used throughout (Spearman hides scale-dependent errors).

    python make_fidelity_figures.py        # -> output/figures_fidelity/*.png + fidelity_r2.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from har_utils import invert_minmax, load_scaler

OLD_DIR, NEW_DIR = "output/old_pipeline_2026-12-01", "output"
OUT = "output/figures_fidelity"
GOOD = 0.95                                   # "reproduced" threshold on R^2

C_OLD, C_NEW, C_BAD = "#8c8c8c", "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- data + alignment
def load_authors():
    X = np.r_[np.loadtxt("dataset/Train/X_train.txt"), np.loadtxt("dataset/Test/X_test.txt")]
    y = np.r_[np.loadtxt("dataset/Train/y_train.txt"), np.loadtxt("dataset/Test/y_test.txt")].astype(int)
    s = np.r_[np.loadtxt("dataset/Train/subject_id_train.txt"),
              np.loadtxt("dataset/Test/subject_id_test.txt")].astype(int)
    key = pd.DataFrame({"user_Id": s, "activity_Id": y})
    key["k"] = key.groupby(["user_Id", "activity_Id"]).cumcount()
    return X, y, s, key


def load_ours(d, key):
    """Raw (unscaled) features, rows aligned to the authors' rows via (user, activity, k-th window)."""
    D = invert_minmax(pd.read_parquet(f"{d}/har_features_scaled.parquet"), load_scaler(f"{d}/scaler_minmax.csv"))
    D = D.copy()
    D["k"] = D.groupby(["user_Id", "activity_Id"]).cumcount()
    m = key.merge(D, on=["user_Id", "activity_Id", "k"], how="left", validate="one_to_one")
    A = m.iloc[:, 3:3 + 561].to_numpy(float)
    assert not np.isnan(A).any(), "some windows did not align"
    return A


def r2_cols(A, B):
    z = lambda X: (X - X.mean(0)) / X.std(0)
    with np.errstate(all="ignore"):
        return ((z(A) * z(B)).mean(0)) ** 2


def stat_of(name):
    stat = name.split("-")[1] if "-" in name else name
    return {"ropy": "entropy", "BandsEnergyOld": "bandsEnergy", "AngleWRTGravity": "angle"}.get(stat, stat)


# ---------------------------------------------------------------- tiny softmax classifier (no sklearn here)
def softmax_fit_predict(Xtr, ytr, Xte, lam=1e-3):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    cl = np.unique(ytr); Y = (ytr[:, None] == cl).astype(float); Xb = np.c_[Xtr, np.ones(len(Xtr))]; K = len(cl)

    def f(w):
        W = w.reshape(Xb.shape[1], K); Z = Xb @ W; L = logsumexp(Z, 1, keepdims=True); P = np.exp(Z - L)
        reg = np.r_[W[:-1], np.zeros((1, K))]
        return -(Y * (Z - L)).sum() / len(Xb) + lam * (reg ** 2).sum(), (Xb.T @ (P - Y) / len(Xb) + 2 * lam * reg).ravel()
    W = minimize(f, np.zeros(Xb.shape[1] * K), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return cl[(np.c_[Xte, np.ones(len(Xte))] @ W.reshape(Xb.shape[1], K)).argmax(1)]


def map_to_authors(A, B, fit_rows):
    """Per-feature affine map ours -> authors' scale, fitted on training-subject rows only."""
    out = np.empty_like(A)
    for j in range(A.shape[1]):
        c = np.polyfit(A[fit_rows, j], B[fit_rows, j], 1)
        out[:, j] = np.polyval(c, A[:, j])
    return out


# ---------------------------------------------------------------- figures
def fig_sorted(r):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(1, len(r) + 1)
    for col, c, lab in (("R2_old", C_OLD, "before"), ("R2_new", C_NEW, "after")):
        v = np.sort(r[col].values)[::-1]
        ax.plot(x, v, color=c, lw=2)
        n = (v >= GOOD).sum()
        ax.annotate(f"{lab}: {n} features ≥ {GOOD}", xy=(n, GOOD), xytext=(n - 15, 0.6 if lab == "after" else 0.4),
                    ha="right", color=INK, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=c, lw=1))
        ax.plot([n], [GOOD], "o", ms=8, color=c, mec="white", mew=2, zorder=3)
    ax.axhline(GOOD, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(0, 562); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Features, ranked by agreement"); ax.set_ylabel("R² with authors' feature")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Agreement with the authors' 561 features, before vs. after the fixes", loc="left", fontsize=11)
    ax.legend(handles=[plt.Line2D([], [], color=C_OLD, lw=2, label="before (1 Dec pipeline)"),
                       plt.Line2D([], [], color=C_NEW, lw=2, label="after (current pipeline)")],
              frameon=False, loc="lower left")
    fig.savefig(f"{OUT}/1_r2_ranked.png"); fig.savefig(f"{OUT}/1_r2_ranked.pdf"); plt.close(fig)


def fig_by_stat(r):
    """Share of each statistic's features that are reproduced (R^2 >= GOOD), before -> after."""
    g = r.groupby("stat").agg(old=("R2_old", lambda v: (v >= GOOD).mean()),
                              new=("R2_new", lambda v: (v >= GOOD).mean()),
                              n=("R2_new", "size"), k_old=("R2_old", lambda v: (v >= GOOD).sum()),
                              k_new=("R2_new", lambda v: (v >= GOOD).sum()))
    g = g.sort_values(["new", "old"])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = np.arange(len(g))
    ax.hlines(y, g.old, g.new, color="#c8c8c8", lw=2, zorder=1)
    ax.scatter(g.old, y, s=55, color=C_OLD, edgecolor="white", lw=1.5, zorder=2, label="before")
    ax.scatter(g.new, y, s=55, color=C_NEW, edgecolor="white", lw=1.5, zorder=3, label="after")
    ax.set_yticks(y, [f"{s}  (n={n})" for s, n in zip(g.index, g.n)])
    for yi, (ko, kn, n) in enumerate(zip(g.k_old, g.k_new, g.n)):
        txt = f"{ko} → {kn} of {n}" if kn != ko else f"{kn} of {n}"
        ax.text(1.03, yi, txt, va="center", fontsize=8, color=INK if kn != ko else INK2)
    ax.set_xlim(-0.02, 1.2); ax.set_xticks(np.arange(0, 1.01, 0.25), ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(f"Share of the statistic's features reproduced (R² ≥ {GOOD})")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.06), ncol=2)
    ax.set_title("Reproduced features by statistic", loc="left", fontsize=11, pad=22)
    fig.savefig(f"{OUT}/2_reproduced_by_statistic.png"); fig.savefig(f"{OUT}/2_reproduced_by_statistic.pdf"); plt.close(fig)


EXAMPLES = [  # (1-based feature index, short title, fixed?)
    (63, "tGravityAcc entropy X\n(MATLAB uint8 entropy)", True),
    (121, "tBodyGyro mean X\n(2nd-order gyro high-pass)", True),
    (430, "fBodyGyro MAD X\n(mean absolute deviation)", True),
    (288, "fBodyAcc entropy X\n(entropy of 2|X|/N)", True),
    (357, "fBodyAccJerk min X\n(still unresolved)", False),
]


def fig_examples(A_old, A_new, B, r, n=3000, seed=0):
    idx = np.random.default_rng(seed).choice(len(B), n, replace=False)
    fig, axes = plt.subplots(2, len(EXAMPLES), figsize=(13, 5.6))
    for c, (fi, title, fixed) in enumerate(EXAMPLES):
        for row, (A, lab, col) in enumerate(((A_old, "before", C_OLD), (A_new, "after", C_NEW if fixed else C_BAD))):
            ax = axes[row, c]
            a, b = A[idx, fi - 1], B[idx, fi - 1]
            ax.scatter(a, b, s=3, alpha=0.35, color=col, lw=0, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            rr = r.loc[fi - 1, "R2_old" if row == 0 else "R2_new"]
            ax.text(0.04, 0.95, f"R² = {rr:.3f}", transform=ax.transAxes, va="top", fontsize=9, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            if row == 0:
                ax.set_title(title, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f"{lab}\n\nauthors' value", fontsize=9)
            if row == 1:
                ax.set_xlabel("our value", fontsize=9)
    fig.suptitle("Our feature (x) vs. the authors' (y), 3,000 random windows; a straight line = reproduced",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/3_examples_scatter.png"); fig.savefig(f"{OUT}/3_examples_scatter.pdf"); plt.close(fig)


def fig_classifier(res):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    labels = ["authors' X_test", "our features, before", "our features, after"]
    cols = ["#c8c8c8", C_OLD, C_NEW]
    for ax, key, title in ((axes[0], "acc", "Test accuracy (12 classes)"),
                           (axes[1], "agree", "Same prediction as on authors' X_test")):
        vals = [res[k][key] for k in ("authors", "old", "new")]
        y = np.arange(3)[::-1]
        ax.barh(y, vals, color=cols, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + 0.002, yi, f"{100 * v:.1f}%", va="center", fontsize=9, color=INK)
        lo = 0.9
        ax.set_xlim(lo, 1.012); ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks([0.9, 0.95, 1.0], ["90%", "95%", "100%"])
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_yticks(y, labels)
    axes[1].text(0.9 + 0.003, 2, "n/a (reference)", va="center", fontsize=9, color=INK2)
    fig.suptitle("Classifier trained on authors' X_train, tested on the 9 test subjects (axis starts at 90%)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/4_classifier_check.png"); fig.savefig(f"{OUT}/4_classifier_check.pdf"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    B, y, s, key = load_authors()
    names = [n.strip() for n in pd.read_csv("dataset/features.txt", header=None)[0]]
    A_old, A_new = load_ours(OLD_DIR, key), load_ours(NEW_DIR, key)

    r = pd.DataFrame({"idx": np.arange(1, 562), "feature": names,
                      "R2_old": r2_cols(A_old, B), "R2_new": r2_cols(A_new, B)})
    r["stat"] = [stat_of(n) for n in names]
    r["reproduced"] = r.R2_new >= GOOD
    r.round(5).to_csv(f"{OUT}/fidelity_r2.csv", index=False)
    for t in (0.999, 0.99, GOOD):
        print(f"R2 >= {t}: before {(r.R2_old >= t).sum()}, after {(r.R2_new >= t).sum()}")

    n_train = len(np.loadtxt("dataset/Train/y_train.txt"))
    tr, te = np.arange(n_train), np.arange(n_train, len(B))
    pred_auth = softmax_fit_predict(B[tr], y[tr], B[te])
    res = {"authors": dict(acc=(pred_auth == y[te]).mean(), agree=np.nan)}
    for tag, A in (("old", A_old), ("new", A_new)):
        M = map_to_authors(A, B, tr)
        p = softmax_fit_predict(B[tr], y[tr], M[te])
        res[tag] = dict(acc=(p == y[te]).mean(), agree=(p == pred_auth).mean())
    print(pd.DataFrame(res).T.round(4))

    fig_sorted(r); fig_by_stat(r); fig_examples(A_old, A_new, B, r); fig_classifier(res)
    print(f"figures -> {OUT}/")


if __name__ == "__main__":
    main()
