"""
pipeline_diagnostics.py -- comparison of our feature pipeline against the authors' X_train
(Tests 1-7, formerly appended to process_data_fixed.py). Builds the clean features first.

    python pipeline_diagnostics.py
"""
#%%
import numpy as np
import pandas as pd
from scipy.stats import skew
import har_utils as pf
from process_data_fixed import build_features

res = build_features("dataset/RawData", users="all", return_intermediates=True)
Dataset, t_windows, time_sig_dic, raw_dic, Labels_Data_Frame = (
    res["Dataset"], res["t_windows"], res["time_sig_dic"], res["raw_dic"], res["Labels_Data_Frame"])

#%% ---------------- skewness bin-range candidates (was inline in the main script) ----------------
f_windows = {'f' + k[1:]: w.pipe(pf.fast_fourier_transform) for k, w in t_windows.items()}
keys = sorted(f_windows)
col = 'f_body_acc_jerk_mag'
for name, sl in {'bins 1:65': slice(1, 65), 'bins 0:64': slice(0, 64), 'bins 1:128': slice(1, 128)}.items():
    cand = np.array([skew(f_windows[k][col].values[sl]) for k in keys])

#%% ---------------- their data + window alignment ----------------
theirs = pd.read_csv("dataset/Train/X_train.txt", sep=r"\s+", header=None)
y_tr = pd.read_csv("dataset/Train/y_train.txt", header=None)[0].values
s_tr = pd.read_csv("dataset/Train/subject_id_train.txt", header=None)[0].values
names = [n.strip() for n in pd.read_csv("dataset/features.txt", sep=r"\s+", header=None)[0]]
Xt = theirs.iloc[:, :561].values

keys = sorted(t_windows)                       # same order as Dataset rows
a = Dataset[["user_Id", "activity_Id"]].astype(int).copy()
a["k"] = a.groupby(["user_Id", "activity_Id"]).cumcount()
a["ia"] = np.arange(len(a))
b = pd.DataFrame({"user_Id": s_tr, "activity_Id": y_tr})
b["k"] = b.groupby(["user_Id", "activity_Id"]).cumcount()
b["ib"] = np.arange(len(b))
m = a.merge(b, on=["user_Id", "activity_Id", "k"])
IA, IB = m.ia.values, m.ib.values
print(len(IA), "aligned windows")


def spearman_cols(A, B):
    A = pd.DataFrame(A).rank().values
    B = pd.DataFrame(B).rank().values
    A = (A - A.mean(0)) / A.std(0)
    B = (B - B.mean(0)) / B.std(0)
    return (A * B).mean(0)


def sweep(variants, build, cols, n=1500, seed=0):
    """variants: {label: CFG overrides}; build(t_window) -> 1D list aligned with `cols`
    (slice or list of 0-based feature columns). Returns DataFrame feature x variant of Spearman rho."""
    sel = np.random.default_rng(seed).choice(len(IA), min(n, len(IA)), replace=False)
    B = Xt[IB[sel]][:, cols]
    saved = dict(pf.CFG)
    out = {}
    try:
        for label, cfg in variants.items():
            pf.CFG.clear(); pf.CFG.update(saved); pf.CFG.update(cfg)
            A = np.array([build(t_windows[keys[IA[j]]]) for j in sel], dtype=float)
            out[label] = spearman_cols(A, B)
    finally:
        pf.CFG.clear(); pf.CFG.update(saved)
    return pd.DataFrame(out, index=[names[c] for c in np.arange(561)[cols]])


#%% ---------------- Test 1: is their tGravityAccMag a copy of tBodyAccMag? ----------------
print("their tGravityAccMag == their tBodyAccMag:",
      np.allclose(Xt[:, 213:226], Xt[:, 200:213], atol=1e-6))

#%% ---------------- Test 2: frequency-domain variants (Min, skewness, kurtosis, ...) ----------------
def build_freq(tw):
    fw = pf.fast_fourier_transform(tw)
    return pf.f_axial_features_generation(fw) + pf.f_mag_features_generation(fw)

FREQ = slice(265, 554)
variants = {f"demean={d}|bins={lo}:{hi}": dict(fft_demean=d, bins=(lo, hi))
            for d in (False, True) for lo, hi in ((0, 128), (0, 64), (1, 65), (1, 128))}
res = sweep(variants, build_freq, FREQ)
group = np.array([n.split("-")[1] for n in res.index])
print(res.groupby(group).median().T.round(2).to_string())     # variant x feature type

#%% ---------------- Test 3: entropy definition (time-domain) ----------------
ENT_COLS = [40 * g + 22 + k for g in range(5) for k in range(3)] + [200 + 13 * j + 8 for j in range(5)]

def build_ent(tw):
    ax, mg = tw.iloc[:, :15].values, tw.iloc[:, 15:].values
    return [pf.entropy_mag(ax[:, j]) for j in range(15)] + [pf.entropy_mag(mg[:, j]) for j in range(5)]

res_e = sweep({mode: dict(entropy=mode) for mode in ("log_energy", "shannon_raw", "shannon_norm", "shannon_abs")},
              build_ent, ENT_COLS)
print(res_e.round(2).to_string())

#%% ---------------- Test 4: window offset x jerk lag (means of body / jerk / gyro signals) ----------------
MEAN_COLS = [40 * g + k for g in range(5) for k in range(3)]
sub = np.arange(0, len(IA), 4)
B4 = Xt[IB[sub]][:, MEAN_COLS]
groups = ["BodyAcc", "GravityAcc", "BodyAccJerk", "BodyGyro", "BodyGyroJerk"]
for lag in (0, 1):
    pf.CFG["jerk_lag"] = lag
    tsd = pf.generate_time_signals(raw_dic)
    rows = {}
    for s in range(-6, 1):
        tw = pf.Windowing_type_1(tsd, Labels_Data_Frame, max_activity=12, shift=s)
        ks = sorted(tw)
        A = np.array([tw[ks[IA[j]]].iloc[:, :15].mean().values for j in sub])
        rows[f"shift={s:+d}"] = spearman_cols(A, B4).reshape(5, 3).mean(1)
    print(f"jerk_lag = {lag}")
    print(pd.DataFrame(rows, index=groups).round(3).to_string())
pf.CFG["jerk_lag"] = 0

#%% ---------------- Test 5: gyro bias removal (body-gyro mean, std, entropy) ----------------
GYRO_COLS = list(range(120, 123)) + list(range(123, 126)) + list(range(142, 145))
saved_gyro = (pf.CFG["gyro_hp_hz"], pf.CFG["gyro_center"])
for label, cfg in {"none": dict(gyro_hp_hz=None, gyro_center=False),
                   "hp 0.02": dict(gyro_hp_hz=0.02, gyro_center=False),
                   "hp 0.05": dict(gyro_hp_hz=0.05, gyro_center=False),
                   "hp 0.10": dict(gyro_hp_hz=0.10, gyro_center=False),
                   "hp 0.15": dict(gyro_hp_hz=0.15, gyro_center=False),
                   "center only": dict(gyro_hp_hz=None, gyro_center=True)}.items():
    pf.CFG.update(cfg)
    tsd = pf.generate_time_signals(raw_dic)
    tw = pf.Windowing_type_1(tsd, Labels_Data_Frame, max_activity=12)
    ks = sorted(tw)
    A = []
    for j in sub:
        g = tw[ks[IA[j]]].iloc[:, 9:12]                      # t_body_gyro_X/Y/Z
        A.append(np.r_[g.mean().values, g.std().values, [pf.entropy_mag(g.iloc[:, c]) for c in range(3)]])
    print(f"{label:12s}", spearman_cols(np.array(A), Xt[IB[sub]][:, GYRO_COLS]).round(2))
pf.CFG["gyro_hp_hz"], pf.CFG["gyro_center"] = saved_gyro


#%% ---------------- Test 6: Burg AR on the demeaned window? (AR coefficients, axial + magnitude) ----------------
def build_ar(tw):
    out = []
    for g in range(5):
        out += pf.t_arburg_axial(tw.iloc[:, 3 * g:3 * g + 3])
    for j in range(5):
        out += pf.t_arburg_mag(tw.iloc[:, 15 + j])
    return out

AR_COLS = [40 * g + 25 + k for g in range(5) for k in range(12)] + [200 + 13 * j + 9 + k for j in range(5) for k in range(4)]
res_ar = sweep({"ar_demean=False": dict(ar_demean=False), "ar_demean=True": dict(ar_demean=True)}, build_ar, AR_COLS)
labels = ["BodyAcc", "GravAcc", "AccJerk", "BodyGyro", "GyroJerk"]
tab = {c: pd.Series(list(res_ar[c].values[:60].reshape(5, 12).mean(1)) + list(res_ar[c].values[60:].reshape(5, 4).mean(1)),
                    index=[l + " (axial)" for l in labels] + [l + " (mag)" for l in labels]) for c in res_ar}
print(pd.DataFrame(tab).round(3).to_string())

#%% ---------------- Test 7: noise-filter variants x window shift (basic time stats + frequency features) ----------------
def build_basic(tw):
    out = []
    for g in range(5):
        d = tw.iloc[:, 3 * g:3 * g + 3]
        out += pf.mean_axial(d) + pf.std_axial(d) + pf.mad_axial(d) + pf.max_axial(d) + pf.min_axial(d)
    for j in range(5):
        c = tw.iloc[:, 15 + j]
        out += [pf.mean_mag(c), pf.std_mag(c), pf.mad_mag(c), pf.max_mag(c), pf.min_mag(c)]
    return out

BASIC_COLS = [40 * g + k for g in range(5) for k in range(15)] + [200 + 13 * j + k for j in range(5) for k in range(5)]
sub7 = np.arange(0, len(IA), 8)
B_basic, B_freq = Xt[IB[sub7]][:, BASIC_COLS], Xt[IB[sub7]][:, FREQ]
filters = {"baseline": {}, "no median": dict(median_k=1), "order 2": dict(noise_order=2),
           "order 4": dict(noise_order=4), "20->15 Hz": dict(noise_hz=15.0), "zero phase": dict(zero_phase=True)}
saved7 = dict(pf.CFG)
rows_b, rows_f = {}, {}
try:
    for fname, fcfg in filters.items():
        pf.CFG.clear(); pf.CFG.update(saved7); pf.CFG.update(fcfg)
        tsd = pf.generate_time_signals(raw_dic)
        for s in (-3, -2, -1, 0, 1):
            tw = pf.Windowing_type_1(tsd, Labels_Data_Frame, max_activity=12, shift=s)
            ks = sorted(tw)
            Ab = np.array([build_basic(tw[ks[IA[j]]]) for j in sub7], dtype=float)
            Af = np.array([build_freq(tw[ks[IA[j]]]) for j in sub7], dtype=float)
            rows_b[(fname, s)] = np.nanmedian(spearman_cols(Ab, B_basic))
            rows_f[(fname, s)] = np.nanmedian(spearman_cols(Af, B_freq))
finally:
    pf.CFG.clear(); pf.CFG.update(saved7)
print("median rho, basic time-domain stats");  print(pd.Series(rows_b).unstack().round(3).to_string())
print("median rho, frequency-domain features"); print(pd.Series(rows_f).unstack().round(3).to_string())