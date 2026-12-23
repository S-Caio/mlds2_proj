"""
make_text_tables.py -- CSVs behind the Typst tables in texts/ (read with csv() in texts/*_table(s).typ).

    python make_text_tables.py

Writes
    texts/clean_test_accuracy.csv  clean accuracy / macro-F1 per model: official test split (mean +- SD over
                                   3 seeds) and 5-fold subject CV (mean +- SD over folds of the seed-mean).
                                   Source: output/tabular/results/clean_summary.csv (summarize_tabular.py).
    texts/dataset_split.csv        subjects and windows in the official split (fit / validation / test).
    texts/dataset_classes.csv      windows per activity, overall and in the official train / test subjects.
    texts/perturbation_grid.csv    the burst / noise settings that were actually generated and evaluated
                                   (perturbed_data/caio/manifest.csv for the fixed settings, output/replicates/full;
                                   β = 0 was run separately: output/replicates/beta0).
    texts/tabular_hyperparams.csv  grid searched per tabular model (train_tabular.grid) and the value chosen
                                   on the validation subjects, official split, seeds 0..2.
    texts/asr_summary.csv          attack success rate per model on hit windows: mean over 10 perturbation draws
                                   with its 95% confidence interval, and the SD over the 3 training seeds
                                   (output/replicates/full, see replicates.py).
"""
import json

import numpy as np
import pandas as pd

import replicates as rp
from train_tabular import TEST_SUBJECTS, TRAIN_SUBJECTS, fold_split, grid, load_subjects

SUMMARY = "output/tabular/results/clean_summary.csv"
FEATURES = "output/har_features_scaled.parquet"
MANIFEST = "perturbed_data/caio/manifest.csv"
ASR = "output/perturbed_eval/asr_per_config.csv"
TAB_RESULTS = "output/tabular/results/clean_accuracy_tabular.csv"
OUT = "texts"
TEST_USERS = sorted(load_subjects(TEST_SUBJECTS))
HIDDEN = {"feat"}   # raw-window MLP: trained and evaluated, but left out of the write-up

FAMILY = {"561 features": "Tabular (561 features)", "raw-window NN": "Neural (raw windows)"}
MODEL = {"logreg": "Logistic regression", "rf": "Random forest", "svm_linear": "Linear SVM",
         "svm_rbf": "RBF SVM", "xgb": "XGBoost", "mlp": "Feature MLP",
         "cnn": "1D CNN", "feat": "Raw-data MLP", "gru": "GRU"}
ACTIVITY = ["Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Lying",
            "Stand → sit", "Sit → stand", "Sit → lie", "Lie → sit", "Stand → lie", "Lie → stand"]


def pct(x):
    return (100 * x).round(2).map(lambda v: f"{v:.2f}")


def results():
    s = pd.read_csv(SUMMARY)
    s = s[~s["arch"].isin(HIDDEN)]
    out = pd.DataFrame({
        "family": s["family"].map(FAMILY), "model": s["arch"].map(MODEL), "arch": s["arch"],
        "test_acc_pct": pct(s["official_acc"]), "test_acc_sd_pct": pct(s["official_acc_sd"]),
        "test_macro_f1_pct": pct(s["official_f1"]), "test_macro_f1_sd_pct": pct(s["official_f1_sd"]),
        "n_seeds": s["n_seeds"],
        "cv_acc_pct": pct(s["cv_acc"]), "cv_acc_sd_pct": pct(s["cv_acc_sd"]),
        "cv_macro_f1_pct": pct(s["cv_f1"]), "cv_macro_f1_sd_pct": pct(s["cv_f1_sd"]),
        "n_folds": s["n_folds"],
    })
    assert out[["family", "model"]].notna().all().all(), "unknown family/arch: extend FAMILY/MODEL"
    out.to_csv(f"{OUT}/clean_test_accuracy.csv", index=False)


def dataset():
    df = pd.read_parquet(FEATURES, columns=["activity_Id", "user_Id"])
    train, test = load_subjects(TRAIN_SUBJECTS), load_subjects(TEST_SUBJECTS)
    fit, val, _ = fold_split(-1)
    n = lambda users: int(df["user_Id"].isin(users).sum())
    ids = lambda users: ", ".join(map(str, users))
    pd.DataFrame([
        dict(part="Train", role="", subjects=len(train), windows=n(train), ids=""),
        dict(part="Train", role="fit", subjects=len(fit), windows=n(fit), ids=""),
        dict(part="Train", role="validation", subjects=len(val), windows=n(val), ids=ids(val)),
        dict(part="Test", role="", subjects=len(test), windows=n(test), ids=ids(test)),
        dict(part="Total", role="", subjects=df["user_Id"].nunique(), windows=len(df), ids=""),
    ]).to_csv(f"{OUT}/dataset_split.csv", index=False)

    rows = []
    for a in range(1, 13):
        y = df["activity_Id"] == a
        rows.append(dict(group="Basic activity" if a <= 6 else "Postural transition", activity=ACTIVITY[a - 1],
                         windows=int(y.sum()), share_pct=f"{100 * y.mean():.1f}",
                         train=int((y & df["user_Id"].isin(train)).sum()),
                         test=int((y & df["user_Id"].isin(test)).sum())))
    pd.DataFrame(rows).to_csv(f"{OUT}/dataset_classes.csv", index=False)


def fmt_vals(vals):
    return ", ".join(f"{v:g}".replace("-", "−") for v in sorted(vals))   # typographic minus


def hit_text():
    """Test windows overlapping a burst: varies between draws (new burst positions), not between the configs of a
    draw; feature windows start one sample earlier than the NN windows (evaluate_perturbed.py)."""
    c = rp.counts()
    n = c.groupby(["family", "arch", "model_seed", "config_id", "replicate"])["n"].sum()
    assert (n.groupby(["family", "replicate"]).nunique() == 1).all(), "hit count varies within a draw"
    n = n.groupby(["family", "replicate"]).first()
    n_all = len(pd.read_parquet(FEATURES, columns=["user_Id"]).query("user_Id in @TEST_USERS"))
    fam_name = {"tabular (561 features)": "561-feature models", "NN (raw windows)": "raw-window networks"}
    parts = [f"{n[f].min():,}–{n[f].max():,} of {n_all:,} ({100 * n[f].min() / n_all:.1f}–"
             f"{100 * n[f].max() / n_all:.1f}%) for the {name}" for f, name in fam_name.items()]
    return ("depends on the burst positions, so it varies between draws: " + ", ".join(parts)
            + " (feature windows start one sample earlier); identical for every configuration of a draw")


def perturbation():
    m = pd.read_csv(MANIFEST)
    asr = pd.read_csv(ASR)
    one = lambda c: m[c].unique().item()                     # settings that were fixed over the grid
    singles = sorted(c for c in m["channels"].unique() if "+" not in c)
    pairs = sorted(c for c in m["channels"].unique() if "+" in c)
    n_rec = one("n_bursts_placed") // one("n_bursts")
    users = json.loads(open(f"perturbed_data/caio/{m['config_id'].iloc[0]}/config.json").read())["perturbed_users"]
    models = asr[~asr["arch"].isin(HIDDEN)].groupby("family")["arch"].unique()
    name = lambda a: MODEL[a]
    rows = [
        ("Noise", "Noise distribution", "α-stable, Nolan S0 parameterisation, location 0"),
        ("Noise", "Stability α", f"{fmt_vals(m['alpha'].unique())} (2 = Gaussian)"),
        ("Noise", "Skewness β", fmt_vals([*m["beta"].unique(), 0]) + " (no effect at α = 2)"),
        ("Noise", "Scale γ", f"{one('scale'):g} in raw sensor units (g, rad/s); no std scaling, no clipping"),
        ("Bursts", "Burst length", f"{one('burst_len')} samples ({one('burst_len') / 50:g} s)"),
        ("Bursts", "Bursts per recording", f"{one('n_bursts')}, non-overlapping, uniform within labelled segments"),
        ("Bursts", "Bursts per draw", f"{one('n_bursts_placed')} ({n_rec} test recordings)"),
        ("Bursts", "Perturbation draws", f"{rp.N_DRAWS}, each with new burst positions and new noise values; within a "
                                         "draw, all α and β share the same positions and random numbers (paired comparisons)"),
        ("Target", "Channels",
         f"{len(singles)} single axes (accelerometer or gyroscope X, Y, Z) and {len(pairs)} same-sensor "
         "pairs (XY, XZ, YZ)"),
        ("Target", "Noise per channel",
         "S0(α, β; γ, 0) for every channel, drawn i.i.d. per sample (white in time) and independently "
         "across channels (separate random streams); a pair shares only the burst timing"),
        ("Target", "Perturbed data", f"raw signals of the {len(users)} test subjects, before filtering "
                                     "and feature extraction"),
        ("Target", "Configurations", f"({m['alpha'].nunique() - 1} α × {m['beta'].nunique() + 1} β + Gaussian) × "
                                     f"{m['channels'].nunique()} channel sets = {rp.N_CONFIGS + rp.N_CONFIGS_BETA0}, each run on all "
                                     f"{rp.N_DRAWS} draws"),
        ("Evaluation", "Windows hit", hit_text()),
        ("Evaluation", "Models", "; ".join(f"{fam}: {', '.join(name(a) for a in archs)}"
                                           for fam, archs in models.items())
                                 + f" (clean-trained, official split, {asr['n_seeds'].max()} seeds)"),
    ]
    pd.DataFrame(rows, columns=["group", "setting", "value"]).to_csv(f"{OUT}/perturbation_grid.csv", index=False)


FIXED = {"svm_rbf": "RBF kernel, γ = scale", "svm_linear": "max. 20,000 iterations",
         "xgb": "≤ 2,000 trees, early stopping (50 rounds), subsample 0.8, column sample 0.5",
         "rf": "500 trees", "logreg": "multinomial, max. 5,000 iterations",
         "mlp": "ReLU, Adam, early stopping (20 epochs)"}
PARAM = {"C": "C", "max_depth": "max depth", "learning_rate": "learning rate", "max_features": "max features",
         "hidden": "hidden layers", "alpha": "L2 α"}


def fmt_param(v):
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(map(str, v)) + ")"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def hyperparams():
    res = pd.read_csv(TAB_RESULTS)
    res = res[res["fold"] == -1].sort_values("seed")
    rows = []
    for arch in MODEL:
        if arch not in FIXED:
            continue
        g = grid(arch)
        keys = list(g[0])
        searched = "; ".join(f"{PARAM[k]} ∈ {{{', '.join(fmt_param(v) for v in dict.fromkeys(p[k] for p in g))}}}"
                             for k in keys)
        chosen = [json.loads(p) for p in res.loc[res["arch"] == arch, "params"]]
        selected = " / ".join(", ".join(fmt_param(c[k]) for k in keys) for c in chosen)
        rows.append(dict(model=MODEL[arch], arch=arch, searched=searched, fixed=FIXED[arch], selected=selected))
    pd.DataFrame(rows).to_csv(f"{OUT}/tabular_hyperparams.csv", index=False)


def asr_summary():
    d = rp.load()
    d = d[~d["arch"].isin(HIDDEN)]
    t = rp.mean_ci(d, ["family", "arch"])
    # spread between trained models: SD over the training seeds of each seed's mean over draws and configs
    seed_sd = d.groupby(["family", "arch", "model_seed"])["asr"].mean().groupby(["family", "arch"]).std()
    fam = {"tabular (561 features)": "Tabular (561 features)", "NN (raw windows)": "Neural (raw windows)"}
    order = pd.read_csv(SUMMARY)["arch"].tolist()          # same model order as the clean results table
    rows = []
    for (f, a), r in sorted(t.iterrows(), key=lambda x: (x[0][0] != "tabular (561 features)", order.index(x[0][1]))):
        rows.append(dict(family=fam[f], model=MODEL[a], arch=a, asr_hit_pct=f"{r['mean']:.1f}",
                         ci_lo=f"{r['lo']:.1f}", ci_hi=f"{r['hi']:.1f}", draw_sd=f"{r['sd']:.1f}",
                         seed_sd=f"{seed_sd[(f, a)]:.1f}"))
    pd.DataFrame(rows).to_csv(f"{OUT}/asr_summary.csv", index=False)


if __name__ == "__main__":
    results()
    asr_summary()
    dataset()
    perturbation()
    hyperparams()
    print(f"-> {OUT}/clean_test_accuracy.csv, dataset_split.csv, dataset_classes.csv, perturbation_grid.csv, "
          "tabular_hyperparams.csv")
