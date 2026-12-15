This project will investigate the vulnerability of sensor-based ML systems to short, attacker-selected bursts of impulsive interference. Students will evaluate two compact time-series classifiers using bounded perturbations generated from Gaussian and α-stable distributions. The threat model will explicitly limit affected sensor channels, burst duration, maximum amplitude, and model queries. Experiments will compare random disturbances with attacker-selected burstplacement and distribution parameters, followed by evaluation of a simple defense such as median filtering. Using subject-separated training and test data, the intended contribution is a clearly specified sensor-tampering threat model and an assessment of whether adversarial
selection creates additional vulnerability beyond random corruption.

We start by using the UCI Smartphone-Based Recognition of Human Activities and PosturalTransitions—raw accelerometer and gyroscope recordings from 30 participants at 50Hz. Use the RawData/ files to inject bursts before preprocessing.

## Where things live (cluster, as of 15 Dec 2026)

Code is in git (GitHub: `S-Caio/mlds2_proj`). Every person works in their **own clone**. Large data is
**not** in git: it lives once, in the shared folder, and clones link to it.

```
/d/hpc/projects/FRI/cs67685/mlds2/
├── GIT_SETUP.md         how to set up a clone + rules for shared data (read this first)
├── mlds2_proj/          the OLD shared clone, now mainly the home of the shared data
│   ├── perturbed_data/  perturbed copies of RawData + features, one subfolder per person (shared)
│   ├── cache/  models/  results/   shared by the attack experiments
│   └── output/          clean features + scaler (generated)
├── caio/                Caio's clone (this one)
└── <name>/              other people's clones
```

Inside a clone:

```
caio/
├── har_utils.py               feature library: filtering, windowing, 561 features, scaler helpers
├── process_data_fixed.py      RawData -> output/har_features_scaled.parquet + output/scaler_minmax.csv
├── perturb_data.py            RawData -> perturbed_data/caio/<config_id>/RawData (bursts on test subjects only)
├── featurize_perturbed.py     perturbed_data/<config_id>/RawData -> .../features/har_features_scaled.parquet
├── make_fidelity_figures.py   our features vs. the authors' (R² per feature) -> output/figures_fidelity/
├── check_pipeline.py, pipeline_diagnostics.py   older comparison / tuning scripts
├── run_*.sh                   SLURM wrappers (conda env ml_ds_proj)
├── dataset/                   UCI HAPT: RawData/, Train/, Test/ (tracked in git, do not modify)
├── logs/                      SLURM logs
├── output/                    generated, git-ignored, except output/figures_fidelity/ (tracked)
├── perturbed_data -> ../mlds2_proj/perturbed_data     links to shared data (local only,
├── cache, models, results -> ../mlds2_proj/...        listed in .git/info/exclude)
```

Per perturbed config: `perturbed_data/<owner>/<config_id>/{RawData/, bursts.csv, config.json, features/}`;
`perturbed_data/<owner>/manifest.csv` lists that folder's configs.

## Branches

- `main`: feature-pipeline fixes (commit `048949d`); generated `output/` files are still tracked there.
- `caio_branch`: Caio's work; stops tracking generated `output/` files (.gitignore).
- `threat-model-attacks`, `stream-cv` (Noam): attack experiments (raw-window CNN/GRU/feature-MLP
  classifiers, query-limited attacks, median-filter defense, MHEALTH). As of 15 Dec his latest edits
  are uncommitted and sit in `git stash` in `mlds2_proj/` (stash "temporary stash", made on
  `threat-model-attacks`); `mlds2_proj/` is checked out on `main` until it is restored with
  `git checkout threat-model-attacks && git stash pop`.

## Rules

- Do code changes in your own clone, on a branch; merge into `main` via pull request.
- Never `git checkout`, `git stash` or `git add .` in `mlds2_proj/`.
- Anything written through the data links is shared immediately with everyone. When changing the
  perturbation code, write to a separate folder (`perturb_data.py --out-dir ...`,
  `featurize_perturbed.py --perturbed-dir ...`) instead of overwriting the shared configs.
  Layout: `perturbed_data/{caio,noam,...}`, one subfolder per person (`perturb_data.py` writes to
  `perturbed_data/caio` by default). The old top-level grid (432 configs, clipped at ±3 sigma, scaled by
  the channel std) was deleted on 15 Dec 2026.
- New shared folders need access entries for all three accounts (`cs67685`, `ne87026`, `fz59701`),
  including default entries (`setfacl -d -m ...`), see GIT_SETUP.md.

## Feature pipeline status

`har_utils.py` reproduces the authors' 561 features well for 442 of them (R² ≥ 0.95 against their
X_train/X_test; was 382 before the Dec-2026 fixes). Reverse-engineered definitions: MATLAB `entropy()`
(uint8 + 256-bin histogram), frequency entropy on 2|X|/N, MAD = mean absolute deviation, jerk = plain
sample difference, gyro bias = 2nd-order 0.1 Hz low-pass subtracted. Still not reproduced (119):
AR coefficients, frequency Min, band energies above ~20 Hz, MaxInds/MeanFreq of jerk magnitudes;
all of these depend on spectral content above the 20 Hz noise cutoff. Per-feature table:
`output/figures_fidelity/fidelity_r2.csv`.

The clean features were regenerated with the fixed pipeline (15 Dec 2026). Current perturbation grid
(`perturb_data.py`): alpha 2 .. 0.5 (step 0.25) x beta {-1, -0.8, -0.6, 0.6, 0.8, 1}, scale 1 in raw sensor
units (no std scaling, no clipping), 25-sample bursts, 20 per recording, 12 channel sets. Generated and
featurised in perturbed_data/caio (504 configs, checks: PERTURBED_FEATURES_CHECK.md); ASR of the tabular
models + Noam's NNs: evaluate_perturbed.py / run_evaluate_perturbed.sh -> plot_asr.py -> output/perturbed_eval/.
Always scale perturbed features with the same `output/scaler_minmax.csv` as the clean features.
