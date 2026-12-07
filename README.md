# Impulsive-noise attacks on sensor-based activity recognition

This project asks a simple question: **how badly can short bursts of heavy-tailed noise, injected into a phone's motion sensors, fool a human-activity classifier?**

We use the UCI *Smartphone-Based Recognition of Human Activities and Postural Transitions* (HAPT) dataset. It contains raw accelerometer and gyroscope recordings (3 axes each, 50 Hz) from 30 people performing 12 activities. We:

1. inject noise bursts into the **raw** sensor signals (before any feature engineering), drawing the noise from **alpha-stable** distributions (Gaussian noise is the special case α = 2);
2. turn the raw signals into the 561 standard HAPT features;
3. *(next step)* train classifiers on clean data and measure how much accuracy drops on perturbed test data.

> If you only want to **use** the data that already exists, skip to [Loading the data](#loading-the-data).

---

## Contents

- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [The pipeline, step by step](#the-pipeline-step-by-step)
- [How the noise is injected](#how-the-noise-is-injected)
- [Loading the data](#loading-the-data)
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
```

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
├── run_process_data.sh             SLURM wrapper for process_data_fixed.py
├── run_perturb_data.sh             SLURM wrapper for perturb_data.py
├── run_featurize_perturbed.sh      SLURM array job for featurize_perturbed.py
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
noise = scale × σ × S(α, β)
```

In other words, the noise follows an alpha-stable distribution with stability α, skewness β and **scale parameter γ = scale × σ** (location 0). There is **no clipping**: the noise is used exactly as drawn.

- `S(α, β)` is a standard alpha-stable random number. The lower α is, the heavier the tails, meaning rarer but more extreme spikes:
  - α = 2 → Gaussian
  - α = 1 → Cauchy
- `σ` is that channel's standard deviation over all **training-subject** recordings. This makes the noise level comparable between the accelerometer (units of g) and the gyroscope (rad/s).
- Because nothing is clipped, low α produces occasional **very large spikes**. For example, with `scale` = 1 and 2-second bursts on `acc_X`, the largest single noise value was about 11,000σ at α = 1.2, about 1,500σ at α = 1.5, and about 6σ at α = 2. Expect extreme outliers in the perturbed features too: scaled values reach about ±5,000 at α = 1.2, instead of roughly ±1.
- When two axes are attacked together, their bursts happen **at the same time** (one tampered sensor), but each axis gets its own independent noise.

### The parameter grid (36 points × 12 channel sets = 432 configs)

| Parameter | Values | Meaning |
|---|---|---|
| `alpha` | 1.2, 1.5, 1.8, 2.0 | Tail heaviness (2.0 = Gaussian baseline) |
| `beta` | 0 | Skewness (symmetric noise) |
| `scale` | 0.5, 1, 2 | The stable scale parameter γ, in units of σ (γ = scale × σ) |
| `burst_len` | 25, 50, 100 samples | 0.5 s, 1 s, 2 s |
| `n_bursts` | 20 | Bursts per recording |

### Reading a config name

```
acc_XZ__a1.8_b0_s2_L100_n20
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
perturbed_data/acc_XZ__a1.8_b0_s2_L100_n20/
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
cfg = "acc_XZ__a1.8_b0_s2_L100_n20"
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

7. **No amplitude limit.** Noise is not clipped, so the heavy tails act in full. If you later want to model an attacker with a maximum amplitude, a clip would have to be added back to `perturb_data.py`. That would also mean the noise is no longer exactly alpha-stable.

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
