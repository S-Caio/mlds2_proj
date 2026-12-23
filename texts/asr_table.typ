// Attack success rate (ASR) tables on hit windows, γ = 1. Data: asr_subject.csv, asr_by_axis.csv, collapse.csv
// (make_subject_tables.py).
//
//   #import "asr_table.typ": asr-table, asr-axis-table, collapse-table
//   #asr-table            (<tab:asr>:       per model, interval over test subjects, SD between training seeds)
//   #collapse-table       (<tab:collapse>:  ASR and share of errors in the most common wrong class)
//   #asr-axis-table       (<tab:asr-axis>:  per model and single axis)
#import "booktabs.typ": *

#let asr-rows = csv("asr_subject.csv", row-type: dictionary)
#let axis-rows = csv("asr_by_axis.csv", row-type: dictionary)
#let collapse-rows = csv("collapse.csv", row-type: dictionary)

#let asr-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 5,
    align: (left, left, right, center, right),
    toprule,
    table.header([*Family*], [*Model*], [*ASR (%)*], [*95% CI*], [*Seed SD*]),
    midrule,
    ..grouped-rows(asr-rows, "family", label: g => g.replace(" (", "\n("), r => (
      r.model, r.asr, [#r.lo – #r.hi], r.seed_sd,
    )),
    bottomrule,
  ),
  caption: [Attack success rate (ASR) on hit windows, i.e. test windows that overlap at least one burst:
    among those a model classifies correctly on clean input, the share it misclassifies after the
    perturbation. Averaged over all configurations with β ≠ 0 and the Gaussian ones, with equal weight for every α,
    and over 10 perturbation draws and 3 training seeds. The 95% confidence interval comes from resampling the 9 test
    subjects; the last column is the standard deviation between training seeds, which the interval does not include.],
) <tab:asr>
]

#let collapse-cells(m, s) = {
  let r = collapse-rows.filter(r => r.model == m and r.sensor == s)      // α = 2, then α = 0.5
  let flag(x) = if x.at_ceiling == "1" [#x.asr\*] else [#x.asr]
  ([#flag(r.at(0)) → #flag(r.at(1))],
   [#r.at(0).share #r.at(0).wrong_class → #r.at(1).share #r.at(1).wrong_class])
}

#let collapse-table = [
#figure(
  {
    set text(size: 0.8em)
    table(
      ..booktabs-args,
      columns: 5,
      align: (left, center, left, center, left),
      toprule,
      table.header(
        [], table.cell(colspan: 2)[*Accelerometer*], table.cell(colspan: 2)[*Gyroscope*],
        [*Model*], [*ASR (%)*], [*Top wrong class (% of errors)*], [*ASR (%)*], [*Top wrong class (% of errors)*],
      ),
      cmidrule(1, 1, 2),
      cmidrule(1, 3, 4),
      midrule,
      ..collapse-rows.map(r => r.model).dedup().map(m => (m, ..collapse-cells(m, "acc"), ..collapse-cells(m, "gyro"))).flatten(),
      bottomrule,
    )
  },
  caption: [Collapse onto one class at γ = 1, from Gaussian noise (α = 2) → to α = 0.5 with β = 1, single-axis bursts. The top wrong
    class is the one that receives the most errors. \* marks an ASR within 3 percentage points of the ceiling, i.e. the
    ASR of a model that assigns every window to its top wrong class (81–88%).],
) <tab:collapse>
]

#let asr-axis-table = [
#figure(
  {
    set text(size: 0.85em)
    table(
      ..booktabs-args,
      columns: 7,
      align: (left + horizon, ..(center,) * 6),
      toprule,
      table.header(
        [], table.cell(colspan: 3)[*Accelerometer*], table.cell(colspan: 3)[*Gyroscope*],
        [*Model*], [*X*], [*Y*], [*Z*], [*X*], [*Y*], [*Z*],
      ),
      cmidrule(1, 1, 3),
      cmidrule(1, 4, 6),
      midrule,
      ..axis-rows.map(r => r.model).dedup().map(m => (
        m, ..axis-rows.filter(r => r.model == m).map(r => [#r.est \ #text(size: 0.8em)[#r.lo – #r.hi]]),
      )).flatten(),
      bottomrule,
    )
  },
  caption: [Attack success rate (%) on hit windows when a single axis is perturbed (γ = 1), averaged as in @tab:asr. Small
    numbers: 95% confidence intervals over the test subjects.],
) <tab:asr-axis>
]

// #sensor-limit-table   (<tab:sensor-limit>: ASR with the signal or the features limited; make_variant_results.py)
#let sensor-limit-rows = csv("sensor_limit.csv", row-type: dictionary)

#let sensor-limit-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 7,
    align: (left, ..(center,) * 6),
    toprule,
    table.header(
      [], table.cell(colspan: 3)[*Accelerometer*], table.cell(colspan: 3)[*Gyroscope*],
      [*Model*], [*Original*], [*Signal*], [*Features*], [*Original*], [*Signal*], [*Features*],
    ),
    cmidrule(1, 1, 3),
    cmidrule(1, 4, 6),
    midrule,
    ..sensor-limit-rows.map(r => (
      r.model, r.acc_none, r.acc_clip, r.acc_fclip, r.gyro_none, r.gyro_clip, r.gyro_fclip,
    )).flatten(),
    bottomrule,
  ),
  caption: [Attack success rate (%) on hit windows at α = 0.5, β = 1 and γ = 1, single-axis bursts. _Signal_: perturbed samples limited
    to the sensor range (±2 g, ±10 rad/s). _Features_: noise unchanged, but every feature limited to its range in the training
    data (does not apply to the networks). Mean over 10 perturbation draws; 95% confidence intervals over the test subjects are at
    most ±4 points.],
) <tab:sensor-limit>
]
