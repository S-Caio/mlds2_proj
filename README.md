# Impulsive-noise attacks on sensor-based activity recognition

This project asks a simple question: **how badly can short bursts of heavy-tailed noise, injected into a phone's motion sensors, fool a human-activity classifier?**

We use the UCI *Smartphone-Based Recognition of Human Activities and Postural Transitions* (HAPT) dataset. It contains raw accelerometer and gyroscope recordings (3 axes each, 50 Hz) from 30 people performing 12 activities. We:

1. inject noise bursts into the **raw** sensor signals (before any feature engineering), drawing the noise from **alpha-stable** distributions (Gaussian noise is the special case α = 2);
2. turn the raw signals into the 561 standard HAPT features;
3. train three compact classifiers (1D-CNN, GRU, and a HAR-style feature MLP) on clean raw windows and attack them with
   **bounded** bursts, comparing random corruption with **attacker-selected** bursts under a query budget,
   and evaluate a **median-filter defense**.

The threat model (what the attacker may change, by how much, with how many queries) is specified in
**[THREAT_MODEL.md](THREAT_MODEL.md)**. Steps 1–2 work on whole recordings and the 561 HAPT features;
step 3 works on raw windows in memory, which is what makes a query-based attacker affordable. See
[Attack experiments](#attack-experiments) for step 3.

> If you only want to **use** the data that already exists, skip to [Loading the data](#loading-the-data).

---

## Contents

- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [The pipeline, step by step](#the-pipeline-step-by-step)
- [How the noise is injected](#how-the-noise-is-injected)
- [Loading the data](#loading-the-data)
- [Attack experiments](#attack-experiments)
- [Important design decisions](#important-design-decisions)
- [Changing the experiment](#changing-the-experiment)
- [Running on the cluster (SLURM)](#running-on-the-cluster-slurm)
- [Troubleshooting](#troubleshooting)

---

## Quick start

All commands are run from the project folder (`mlds2_proj/`).

```bash
# 0. Environment (once)
conda env create -f environment.yml      # creates "ml_ds_proj"
conda activate ml_ds_proj

# 1. Clean features + the scaler            (~6 min)
sbatch run_process_data.sh

# 2. Perturbed copies of the raw data       (~2 min)
sbatch run_perturb_data.sh

# 3. Features for every perturbed copy      (~17 min, 18 parallel jobs)
mkdir -p logs/featurize_logs
sbatch run_featurize_perturbed.sh

# 4. Attack experiments (independent of steps 1-3)
mkdir -p logs/train_logs logs/attack_logs
jt=$(sbatch --parsable run_train_classifiers.sh)          # 3 seeds x {cnn, gru, feat} x median k in {1,3,5,9}
sbatch --dependency=afterok:$jt run_attacks.sh            # 198 array tasks (66 runs x 3 seeds); finished runs are skipped
python summarize_results.py                               # afterwards: means over seeds + figures
sbatch --dependency=afterok:$jt run_stream.sh             # stream-level attack, 3 seeds x 3 models
python bootstrap_results.py                               # 95% CIs + paired contrasts

# 5. Subject cross-validation (5 folds x 6 test subjects; trains its own models)
mkdir -p logs/cv_logs
sbatch run_cv.sh
python bootstrap_results.py --runs results/runs_cv --out results/cv
```

> No access to the `ml_ds_proj` env (it lives in one person's home)? The `run_*.sh` scripts fall back to the
> cluster's `Anaconda3` module, which already has everything the attack experiments need (incl. torch). Pick
> another env with `CONDA_ENV=myenv sbatch ...`.

Step 3 needs the output of step 1, and step 2 must have finished. To chain them automatically:

```bash
mkdir -p logs/perturb_logs logs/featurize_logs
j1=$(sbatch --parsable run_process_data.sh)
j2=$(sbatch --parsable run_perturb_data.sh)
sbatch --dependency=afterok:$j1:$j2 run_featurize_perturbed.sh
```

Every step skips work that is already done, so re-running is cheap and safe.

---

## Repository layout

```
mlds2_proj/
├── dataset/                        Original UCI HAPT data (do not modify)
│   ├── RawData/                    acc_expXX_userYY.txt, gyro_expXX_userYY.txt, labels.txt
│   ├── Train/  Test/               The authors' own features + official subject split
│   └── features.txt, activity_labels.txt, ...
│
├── har_utils.py                    Library: filtering, windowing, 561 features, scaler helpers
├── process_data_fixed.py           Raw data folder  ->  scaled features (Parquet)
├── perturb_data.py                 Raw data  ->  432 perturbed copies of the raw data
├── featurize_perturbed.py          Runs the feature pipeline on every perturbed copy
│
├── THREAT_MODEL.md                 The threat model, attackers and defense, in prose
├── raw_windows.py                  RawData -> raw 6 x 128 windows (+ train-subject sigma), cached in cache/
├── threat_model.py                 ThreatModel limits + bounded alpha-stable burst generator
├── models.py                       Preprocessing (median + low-pass) + 1D-CNN / GRU classifiers
├── train_classifiers.py            Trains both classifiers -> models/, results/clean_accuracy.csv
├── run_attacks.py                  Random vs. attacker-selected bursts, defense -> results/runs/
├── summarize_results.py            Tables + figures from results/runs/ (means over seeds)
├── bootstrap_results.py            Subject-level bootstrap CIs + paired contrasts over seeds
├── stream_attack.py                Attack as one coherent modification of the recording (overlapping windows)
├── env_setup.sh                    Environment activation shared by all run_*.sh scripts
│
├── run_process_data.sh             SLURM wrapper for process_data_fixed.py
├── run_perturb_data.sh             SLURM wrapper for perturb_data.py
├── run_featurize_perturbed.sh      SLURM array job for featurize_perturbed.py
├── run_train_classifiers.sh        SLURM array job for train_classifiers.py (one task per seed)
├── run_attacks.sh                  SLURM array job for run_attacks.py (66 runs x 3 seeds)
├── run_stream.sh                   SLURM array job for stream_attack.py (3 seeds x 3 models)
├── run_cv.sh                       SLURM array job: subject cross-validation, one task per fold
│
├── check_pipeline.py               Compares our features with the authors' (Spearman correlations, plots)
├── pipeline_diagnostics.py         Deeper tests that were used to tune the feature pipeline
├── train_model.py                  Scratch notebook-style exploration
├── migrate_features_to_parquet.py  One-off conversion script (already run; can be deleted)
│
├── output/                         Clean features + scaler (see below)
├── perturbed_data/                 One folder per perturbation config (see below)
├── logs/                           SLURM logs
└── environment.yml                 Conda environment ("ml_ds_proj")
```

---

## The pipeline, step by step

```
dataset/RawData ──► process_data_fixed.py ──► output/har_features_scaled.parquet
       │                                     output/scaler_minmax.csv ─────────────┐
       │                                                                           │
       └──► perturb_data.py ──► perturbed_data/<config>/RawData                    │
                                         │                                         ▼
                                         └──► featurize_perturbed.py ──► perturbed_data/<config>/features/
                                                                         har_features_scaled.parquet
```

### 1. Clean features — `process_data_fixed.py`

Turns a raw data folder into one row per **window** (128 samples = 2.56 s, 50 % overlap) with the 561 HAPT features plus `activity_Id` and `user_Id`. The processing follows the original paper: noise filtering, separating gravity from body motion, jerk signals, magnitudes, FFTs, and so on.

```bash
python process_data_fixed.py                 # clean data, all 30 subjects
```

It writes:

| File | What it is |
|---|---|
| `output/har_features_scaled.parquet` | 10,929 windows × (561 features + 2 labels), scaled to [-1, 1] |
| `output/scaler_minmax.csv` | The scaler: one `lo` / `hi` value per feature |

Useful options: `--raw-dir`, `--out-dir`, `--users all|train|test`, `--scaler <file>` (apply an existing scaler instead of fitting a new one), `--max-activity 6` (basic activities only), and `--also-unscaled`.

### 2. Perturbed raw data — `perturb_data.py`

Creates one full copy of `RawData/` per configuration, with noise bursts added to the chosen sensor axes of the **test subjects only**.

```bash
python perturb_data.py --dry-run             # list all configs + disk estimate, write nothing
python perturb_data.py --jobs 8              # run the full grid
python perturb_data.py --filter '^acc_X__'   # only configs matching a regex
```

### 3. Perturbed features — `featurize_perturbed.py`

Runs step 1's pipeline on each perturbed copy (test subjects only), scaled with the **saved clean scaler**.

```bash
python featurize_perturbed.py --jobs 8
python featurize_perturbed.py --filter 'a1.2_' --jobs 4
```

---

## How the noise is injected

### Which channels

There are 6 raw channels: `acc_X/Y/Z` and `gyro_X/Y/Z`. We perturb:

- **one axis at a time**: `acc_X`, `acc_Y`, …, `gyro_Z` (6 sets);
- **two axes of the same sensor**: `acc_XY`, `acc_XZ`, `acc_YZ`, `gyro_XY`, `gyro_XZ`, `gyro_YZ` (6 sets).

Mixing accelerometer and gyroscope axes is deliberately not done yet, to keep the experiment manageable.

### What a burst looks like

In each test recording, **20 bursts** are placed at random, non-overlapping positions **inside labelled activity segments**, so they actually land in windows that get classified. During a burst, each targeted axis gets extra noise:

```
noise = clip( scale × σ × S(α, β),  −clip × σ,  +clip × σ )
```

In other words, the noise follows an alpha-stable distribution with stability α, skewness β and **scale parameter γ = scale × σ** (location 0), and is then **clipped** to the threat model's maximum amplitude A = `clip` × σ (default 3σ). Setting `clip` to `None` in `GRID` gives the old, unbounded noise.

- `S(α, β)` is a standard alpha-stable random number. The lower α is, the heavier the tails, meaning rarer but more extreme spikes:
  - α = 2 → Gaussian
  - α = 1 → Cauchy
- `σ` is that channel's standard deviation over all **training-subject** recordings. This makes the noise level comparable between the accelerometer (units of g) and the gyroscope (rad/s).
- Why the clip: without it, low α produces occasional **enormous spikes**. With `scale` = 1 and 2-second bursts on `acc_X`, the largest single noise value was about 11,000σ at α = 1.2 (scaled features up to ±5,000 instead of ±1). That violates the project's "bounded perturbation" requirement and is trivially detectable, so the results would mostly measure a few absurd outliers.
- `config.json` also records `frac_samples_perturbed`, the fraction of test-recording samples that lie inside a burst (about 3 % for L = 25 and 12 % for L = 100), so the burst budget can be stated per unit time.
- When two axes are attacked together, their bursts happen **at the same time** (one tampered sensor), but each axis gets its own independent noise.

### The parameter grid (36 points × 12 channel sets = 432 configs)

| Parameter | Values | Meaning |
|---|---|---|
| `alpha` | 1.2, 1.5, 1.8, 2.0 | Tail heaviness (2.0 = Gaussian baseline) |
| `beta` | 0 | Skewness (symmetric noise) |
| `scale` | 0.5, 1, 2 | The stable scale parameter γ, in units of σ (γ = scale × σ) |
| `burst_len` | 25, 50, 100 samples | 0.5 s, 1 s, 2 s |
| `n_bursts` | 20 | Bursts per recording |
| `clip` | 3 | Amplitude bound A, in units of σ (`None` = unbounded) |

### Reading a config name

```
acc_XZ__a1.8_b0_s2_L100_n20_c3
│   │    │    │  │  │    │   └─ amplitude clipped at 3σ (absent = unbounded)
│   │    │    │  │  │    └───── 20 bursts per recording
│   │    │    │  │  └────────── burst length = 100 samples
│   │    │    │  └───────────── scale: γ = 2σ
│   │    │    └──────────────── beta = 0
│   │    └───────────────────── alpha = 1.8
│   └────────────────────────── axes X and Z ...
└────────────────────────────── ... of the accelerometer
```

### What's inside each config folder

```
perturbed_data/acc_XZ__a1.8_b0_s2_L100_n20_c3/
├── RawData/          Same 123 file names as dataset/RawData.
│                     Perturbed files are real files; everything untouched
│                     (training subjects, the other sensor, labels.txt) is a
│                     symlink to the original, which saves space.
├── config.json       All parameters, σ values, which subjects were perturbed
├── bursts.csv        Every burst: file, exp, user, start, end
│                     (0-based sample index, end exclusive)
└── features/
    └── har_features_scaled.parquet   3,162 test windows × (561 + 2)
```

`perturbed_data/manifest.csv` lists all configs with their parameters in one table, which is handy for filtering.

---

## Loading the data

```python
import pandas as pd
from har_utils import load_scaler, invert_minmax

TEST_SUBJECTS = {2, 4, 9, 10, 12, 13, 18, 20, 24}

# Clean data (all subjects), already scaled to [-1, 1]
clean = pd.read_parquet("output/har_features_scaled.parquet")
train      = clean[~clean.user_Id.isin(TEST_SUBJECTS)]
test_clean = clean[ clean.user_Id.isin(TEST_SUBJECTS)]

X_train, y_train = train.iloc[:, :-2], train.activity_Id

# One perturbed test set (same rows, same order as test_clean)
cfg = "acc_XZ__a1.8_b0_s2_L100_n20_c3"
test_pert = pd.read_parquet(f"perturbed_data/{cfg}/features/har_features_scaled.parquet")

# Loop over many configs
manifest = pd.read_csv("perturbed_data/manifest.csv")
for cfg in manifest.query("sensor == 'gyro' and alpha == 1.2").config_id:
    df = pd.read_parquet(f"perturbed_data/{cfg}/features/har_features_scaled.parquet")
    ...

# Need the raw (unscaled) feature values? Undo the scaling:
raw = invert_minmax(clean, load_scaler("output/scaler_minmax.csv"))
```

- **Columns:** the 561 named features, then `activity_Id` (1–12, see `dataset/activity_labels.txt`), then `user_Id` (1–30).
- **Typical experiment:** train on `train`, evaluate on `test_clean` (baseline) and on each `test_pert`, and compare.

---

## Attack experiments

Steps 1–3 answer "what does random corruption do to the 561-feature representation?". The attack experiments
answer the project's main question: **does an attacker who chooses the burst do more damage than random
corruption, under the same limits?** The full specification is in [THREAT_MODEL.md](THREAT_MODEL.md); in short,
per 2.56 s window the attacker gets **one burst** of **L = 25 samples** on **≤ 2 axes of one sensor**, with
amplitude **≤ 3σ** (clipped α-stable noise, α ∈ {1.2, 1.5, 1.8, 2}), and **Q = 100** probability queries to the
deployed classifier.

Everything here works on raw windows in memory (`raw_windows.py`, 10,929 windows: the same count as the
authors'), so a query costs milliseconds instead of a re-run of the feature pipeline.

| Script | What it does |
|---|---|
| `train_classifiers.py` | Trains three classifiers on 18 training subjects (3 more held out for model selection) for median kernels k ∈ {1, 3, 5, 9}; test accuracy for every test-time k -> `results/clean_accuracy_seed<S>.csv` |
| `run_attacks.py` | 66 runs (22 per architecture) per seed, see below |
| `summarize_results.py` | `results/summary.csv`, `results/curves.csv`, `results/fig_*.png` (means over seeds) |
| `bootstrap_results.py` | `results/bootstrap_{metrics,contrasts,by_activity}.csv`: 95 % CIs and paired differences |

Classifiers (`models.py`): `cnn` (3-layer 1D-CNN), `gru` (2-layer GRU), and `feat`: 158 HAR-style statistical
and spectral features per window (computed in torch) feeding a small MLP. `feat` stands in for the original
561-feature models: it summarises the window instead of learning temporal filters.

**Seeds and uncertainty.** Every experiment is repeated for 3 seeds (`models/seed<S>/`, `results/runs/seed<S>/`).
A seed changes model initialisation, batch order and all attack randomness; the subject split is fixed.
`bootstrap_results.py` resamples the **9 test subjects** (not windows: windows of one person are strongly
correlated), averages over seeds inside each replicate and reports 95 % percentile intervals plus the
seed-to-seed std. All conditions share the same resamples, so differences (search vs. random, α = 1.2 vs.
Gaussian, defended vs. baseline) get **paired** intervals and a one-sided bootstrap p-value. With only 9
subjects the intervals are deliberately conservative.

Runs in `run_attacks.py --list`:

| Experiment | Question | Compared |
|---|---|---|
| `main` | Does selection add vulnerability, and which choice matters? | random-1, random-Q, search-Q in modes `placement`, `dist`, `placement+dist`, `full` |
| `alpha` | Is heavy-tailed noise worse than Gaussian at the **same amplitude bound**? | one α at a time |
| `amp`, `burst_len`, `channels` | How does vulnerability scale with A, L, C? | random vs. search |
| `defense` | Does median filtering help, and does it survive an attacker who knows about it? | k ∈ {1, 3, 5, 7, 9}, test-time only vs. retrained; random-1, transfer from k = 3, adaptive search |
| `beta` | Does skewed (asymmetric) noise matter? | fixed β ∈ {−1, −0.5, 0.5, 1} vs. β = 0; β as an attacker choice |
| `mixed` | Is tampering with both sensors at once worse? | C = 2, 3 axes mixing acc + gyro vs. one sensor |
| `label` | What if the attacker only sees the predicted label? | random-Q, Thompson sampling across windows, surrogate-model transfer (1 query); score search as reference |
| `targeted` | Can the attacker choose *which* wrong label? | each of the 6 basic activities as target; random / label-only / search |

- **random-1** = one random burst (random corruption). **random-Q** = best of Q random bursts. **search-Q** =
  20 % random exploration + local search on the best burst so far.
- All methods in a run start from the **same random burst** (query 1), so differences are paired.
- **ASR** (attack success rate) is computed over windows that are correctly classified on clean input;
  `adv_acc` is accuracy over all evaluated test windows.
- `results/runs/<run>/bursts.csv.gz` stores every final burst: channels, α, γ, and its position in the raw
  recording (`start_in_recording`, `end_in_recording`, 0-based, end exclusive), plus whether it flipped the label.

**Stream-level attack** (`stream_attack.py`, see THREAT_MODEL.md): the per-window experiments treat windows
as independent, but consecutive windows overlap by 50 %. Here one burst per 2.56 s block is written into the
continuous recording and *every* window is scored, including those straddling two blocks. It compares
random-1 / random-Q / stream-aware search with "window-transfer" (per-window bursts written into the stream).
`schedule.csv.gz` is a complete burst timetable per recording.

**Subject cross-validation** (`run_cv.sh`): the official split tests on only 9 subjects. `--fold 0..4` in
`train_classifiers.py`, `run_attacks.py` and `stream_attack.py` rotates a fixed partition of all 30 subjects
into 5 test groups of 6 (σ and the standardisation come from that fold's training subjects). Each fold trains
its own models and runs `main`, `defense` and the stream attack; `bootstrap_results.py --runs results/runs_cv`
then bootstraps over all 30 subjects.

Quick local test (seconds; use tiny settings on the login node only):

```bash
python train_classifiers.py --archs cnn --median-ks 3 --epochs 2 --models-dir /tmp/m
python run_attacks.py --only main --arch cnn --queries 10 --n-eval 200 --models-dir /tmp/m --out-dir /tmp/r
```

---

## Important design decisions

These were chosen on purpose. Please keep them in mind before changing things.

1. **Only test subjects are perturbed.** The threat model is an attacker tampering with a *deployed* device. The model is trained on clean data and attacked at prediction time. Perturbing training data would be a different attack (poisoning). We use the official UCI split:
   - 21 training subjects;
   - 9 test subjects: 2, 4, 9, 10, 12, 13, 18, 20, 24.

2. **One global scaler, fitted on training subjects only.** All 7,767 training windows are pooled to find one min/max per feature. The same scaler is then applied to every row of every dataset. Note that this is *not* per person.
   - The original UCI authors fitted their scaling on train and test together. We don't, because perturbed test data would then influence the scaling.
   - A side effect: some clean test values fall slightly outside [-1, 1]. That is expected.

3. **Noise σ comes from training subjects only**, for the same reason.

4. **Paired comparisons (common random numbers).** Burst positions and the underlying random draws depend only on the recording, burst length, burst count and seed. They do *not* depend on α, β or scale. So `…a1.2_b0_s1_L50…` and `…a2_b0_s1_L50…` hit **exactly the same samples** with the same underlying randomness, and differences between them are due to the distribution alone.

5. **Noise "leaks" a little into nearby windows.** The feature pipeline uses low-pass filters (0.3 Hz for gravity, 0.1 Hz for gyro bias) with long tails. As a result, a burst slightly changes windows that don't overlap it. Roughly 70–90 % of test windows differ *at all* from clean, even though bursts touch far fewer. To decide which windows were "really" attacked, use `bursts.csv` or a sensible threshold, not "any change".

6. **`scale` is the stable scale parameter, not a standard deviation.** The noise is exactly S(α, β; γ, 0) with γ = scale × σ. We use the standard S1 parameterisation, the same as `scipy.stats.levy_stable`. This holds exactly for our grid; it would need a location correction only for α = 1 with β ≠ 0.
   - For α < 2 the variance is infinite, so γ only sets the width of the distribution's centre.
   - For α = 2 (Gaussian) the variance is 2γ², i.e. the standard deviation is √2·γ. Keep this in mind when comparing "Gaussian" noise to other work.

7. **Amplitude limit.** Noise is clipped at `clip` × σ (default 3σ), as the threat model requires a maximum amplitude. The clipped noise is therefore no longer exactly alpha-stable: it is alpha-stable noise passed through a saturating transmitter. Decision 6 describes the noise *before* the clip.

8. **The median filter is already part of the preprocessing.** `har_utils.CFG["median_k"] = 3`, as in the UCI pipeline (and `k = 3` in `models.py`). The "undefended" system therefore already has a weak median filter; the defense experiments compare k = 1 (none), 3 (baseline) and larger kernels.

---

## Changing the experiment

**Different grid:** edit the `GRID` dictionary at the top of `perturb_data.py`. Then run the steps again:

```bash
sbatch run_perturb_data.sh            # only new configs are generated
sbatch run_featurize_perturbed.sh     # only new configs are featurized
```

**Cross-sensor combinations or 3-axis attacks:** `channel_sets()` in `perturb_data.py` controls this. `--max-order 3` gives all three axes of one sensor.

**Regenerate something from scratch:** delete the config folder(s), or pass `--overwrite` to `perturb_data.py`. For features, delete `features/har_features_scaled.parquet` and re-run.

> ⚠️ If you re-run `process_data_fixed.py` and the clean features change (e.g. you tweak `har_utils.CFG`), the scaler changes too. In that case, **re-featurize all perturbed configs** so that everything uses the same scaler.

**Feature-pipeline settings:** all tunable choices (filters, FFT bins, window shift, …) live in `CFG` at the top of `har_utils.py` and are explained in its docstring. `check_pipeline.py` shows how close our features are to the authors' (Spearman ρ per feature).

---

## Running on the cluster (SLURM)

- **Never run heavy jobs on the login node.** Use the `run_*.sh` scripts with `sbatch`.
- **Log folders must exist before you submit.** SLURM opens the log file before the script starts, so a `mkdir` inside the script is too late:
  ```bash
  mkdir -p logs/perturb_logs logs/featurize_logs
  ```
- **Check progress:**
  - `squeue -u $USER` shows running and queued jobs;
  - `sacct -j <jobid> -X` shows finished ones;
  - logs are in `logs/`.
- **Extra arguments are passed through**, e.g. `sbatch run_perturb_data.sh --filter '^gyro'`.

Approximate cost:

| Step | Time | Disk |
|---|---|---|
| Clean features | ~6 min, 1 CPU | 52 MB |
| Perturbed raw data (432 configs) | ~2 min, 8 CPUs | ~5.5 GB |
| Perturbed features (432 configs) | ~17 min, 18 × 8 CPUs | ~6.5 GB |

---

## Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `AssertionError: expected 61 acc + 61 gyro + labels.txt` | The raw data folder is incomplete, or contains extra files. |
| `output/scaler_minmax.csv missing` | Run the clean pipeline (`run_process_data.sh`) first. |
| `--users test has no training rows` | Test-only runs must use the saved scaler: add `--scaler output/scaler_minmax.csv`. |
| A SLURM job "completes" but there is no log | The log folder didn't exist at submit time (see above). |
| `ImportError: pyarrow` | Activate the environment (`conda activate ml_ds_proj`), or `conda install -c conda-forge pyarrow`. |
| A config is listed as `skipped` | It already exists. Use `--overwrite` (perturbation) or delete its Parquet file (features). |
