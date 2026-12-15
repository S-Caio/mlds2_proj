# Perturbed features: checks (15 Dec 2026)

This note covers the features computed from `perturbed_data/caio/` (504 configs), which were generated
with `perturb_data.py` and featurised with `featurize_perturbed.py`, both on `caio_branch`.

## What was generated
- **Noise:** Nolan S0 α-stable noise, scale 1 in raw sensor units (g for the accelerometer, rad/s for
  the gyroscope). No standard-deviation scaling and no clipping.
- **Grid:**
  - α ∈ {2, 1.75, 1.5, 1.25, 1, 0.75, 0.5}
  - β ∈ {−1, −0.8, −0.6, 0.6, 0.8, 1}
  - 12 channel sets: 1 or 2 axes of one sensor
  - 504 configs in total. At α = 2, β has no effect, so the 6 β configs per channel set are identical.
- **Bursts:** 25 samples each, 20 per recording. They are applied only to the 9 test subjects
  (2, 4, 9, 10, 12, 13, 18, 20, 24).
- **Features:** 561 per window, in `perturbed_data/caio/<config_id>/features/har_features_scaled.parquet`.
  They are min-max scaled with `caio/output/scaler_minmax.csv`, the same scaler as the clean features in
  `caio/output/har_features_scaled.parquet`.
- **Per-config check table:** `caio/output/perturbed_checks/feature_check_per_config.csv`.

## Checks
- **Rows match:** every config has the same 3,162 test windows as the clean features, in the same order,
  with the same activity and subject labels and the same 561 columns.
- **No NaN or infinite values** in any of the 504 configs.
- **No errors or warnings** in any of the 18 featurisation tasks. Each config took 1.5–6 min.

## Largest scaled feature value per α
Clean training features lie in [−1, 1] after scaling. Each value is the maximum |feature| over all
configs, windows and features at that α.

| α | Largest, all configs | Largest, accelerometer configs | Largest, gyroscope configs | Median over configs of each config's largest | Share of windows with any \|feature\| > 1.5 |
|---|---|---|---|---|---|
| 2.00 | 87.8 | 87.8 | 11.7 | 24.9 | 13.8 % |
| 1.75 | 749 | 749 | 50 | 50 | 14.5 % |
| 1.50 | 4.84·10³ | 4.84·10³ | 396 | 334 | 16.0 % |
| 1.25 | 3.76·10⁴ | 3.76·10⁴ | 3.46·10³ | 2.36·10³ | 18.2 % |
| 1.00 | 4.72·10⁵ | 4.72·10⁵ | 5.8·10⁴ | 1.91·10⁴ | 20.8 % |
| 0.75 | 1.23·10⁷ | 1.23·10⁷ | 4.05·10⁶ | 5.14·10⁵ | 24.0 % |
| 0.50 | 7.82·10¹⁰ | 7.82·10¹⁰ | 9.19·10⁹ | 5.83·10⁸ | 30.3 % |

Where the maxima occur:
- At every α, the maximum is in an accelerometer config with β = −0.8 or −1.
- The feature is always a high-frequency band energy: `f_body_acc_BE[41-48]_Y` (about 16–19 Hz). At
  α = 2 it is `f_body_acc_Jerk_BE[49-56]_Y`, and at α = 0.5 `f_body_acc_Jerk_BE[41-48]_Z`.
- These bands have almost no energy in clean data, so their scaler range is tiny and any broadband
  noise blows them up.

The accelerometer is hit much harder than the gyroscope at every α, because the same raw scale (1 g
versus 1 rad/s) is large compared with the accelerometer's high-frequency content.

## Bursts also change windows they don't overlap
Bursts overlap only **22.5 %** of test windows. Features still change in later windows, because the
feature pipeline uses causal IIR filters (`har_utils.py`):
- a 0.3 Hz gravity low-pass on the accelerometer;
- a 0.1 Hz low-pass subtracted from the gyroscope to remove its bias.

These filters match the authors' features, so this spillover is real behaviour of the pipeline, not a bug.

Median of the largest |feature change| per window (scaled units) in windows that do **not** overlap a
burst, by time since the last burst ended:

| Config | Windows overlapping a burst | 0–2 s | 2–5 s | 5–20 s | > 20 s |
|---|---|---|---|---|---|
| acc_X, α = 2, β = 1 | 6.28 | 1.06 | 0.33 | 3·10⁻⁴ | ≈ 0 (10⁻⁸) |
| gyro_X, α = 2, β = 1 | 1.40 | 0.28 | 0.12 | 0.01 | ≈ 0 (10⁻⁷) |
| acc_X, α = 0.5, β = 1 | 877 | 3.73 | 1.36 | 0.014 | ≈ 0 (10⁻⁸) |
| gyro_X, α = 0.5, β = 1 | 66.5 | 1.47 | 1.11 | 0.06 | ≈ 0 (10⁻⁶) |

The first column gives the median over the windows that do overlap a burst, for comparison.

About 97 % of windows differ from clean by more than 10⁻⁹. Most of those differences are rounding-level
and should not be counted as "perturbed".

## Implications for evaluation
- Report the attack success rate separately for windows that overlap a burst and for spillover windows,
  for example those within 5 s after a burst. The window positions can be rebuilt with the loop in
  `har_utils.Windowing_type_1` (window_shift = −2) and matched against each config's `bursts.csv`.
- Before scoring the `.joblib` models in `caio/output/tabular/models/`, turn the scaled features back into
  raw values with `har_utils.invert_minmax(df, load_scaler("output/scaler_minmax.csv"))`.
- From α ≈ 1 down, the band-energy features reach 10⁵–10¹⁰ times their clean range. Expect the attack
  success rate to saturate there, for accelerometer configs in particular.
