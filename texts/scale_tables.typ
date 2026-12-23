// Why the noise scale (γ = 1 in raw sensor units, same for both sensors, no std scaling, no clipping) was a
// poor choice. Data and figures: make_scale_figures.py (noise and ASR from the 10 perturbation draws).
//
// Defines three tables and two figures; nothing is shown until you place one. Import the ones you want:
//   #import "scale_tables.typ": clean-scale-table, noise-scale-table, asr-sensor-table, burst-figure, asr-sensor-figure
//   #clean-scale-table   (<tab:clean-scale>: clean signal scale per sensor vs the noise)
//   #noise-scale-table   (<tab:noise-scale>: noise magnitude per α, % of burst samples beyond the sensor range)
//   #asr-sensor-table    (<tab:asr-sensor>:  ASR on hit windows, accelerometer vs gyroscope, per model)
//   #burst-figure        (<fig:burst>:       one burst, clean vs perturbed, both sensors)
//   #asr-sensor-figure   (<fig:asr-sensor>:  ASR against α, accelerometer vs gyroscope, per model)
#import "booktabs.typ": *

// "7.8·10^4" -> 7.8·10⁴
#let sci(s) = {
  if s.contains("^") {
    let (m, e) = s.split("^")
    [#m#super[#e]]
  } else { s }
}

#let clean-scale-rows = csv("clean_scale.csv", row-type: dictionary)

#let clean-scale-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 7,
    align: (left, left, right, right, right, right, right),
    toprule,
    table.header(
      table.cell(rowspan: 2, align: left + bottom)[*Sensor*],
      table.cell(rowspan: 2, align: left + bottom)[*Unit*],
      table.cell(colspan: 3, align: center)[*Clean signal*],
      table.cell(colspan: 2, align: center)[*Noise-to-signal ratio*],
      cmidrule(1, 2, 4), cmidrule(1, 5, 6),
      [*SD*], [*SD above 10 Hz*], [*Range*], [*SD*], [*SD above 10 Hz*],
    ),
    midrule,
    ..clean-scale-rows.map(r => (
      r.sensor, r.unit, r.clean_sd, r.hf_sd, r.range, [#r.noise_over_sd×], [#r.noise_over_hf×],
    )).flatten(),
    bottomrule,
  ),
  caption: [Clean signal scale per sensor (all recordings, mean over the three axes) against the noise,
    whose median $|eta|$ is ≈ 1 raw unit at every α.
    The range is where the phone's sensor saturates. The same γ = 1 is 40× the accelerometer's
    high-frequency content but only 14× the gyroscope's.],
) <tab:clean-scale>
]

#let noise-scale-rows = csv("noise_scale.csv", row-type: dictionary)

#let noise-scale-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 6,
    align: (left, right, right, right, right, right),
    toprule,
    table.header(
      table.cell(rowspan: 2, align: left + bottom)[*α*],
      table.cell(colspan: 3, align: center)[*Noise |η| (raw units)*],
      table.cell(colspan: 2, align: center)[*Beyond sensor range (%)*],
      cmidrule(1, 1, 3), cmidrule(1, 4, 5),
      [*Median*], [*99th pct.*], [*Max*], [*Acc. (±2 g)*], [*Gyro. (±10 rad/s)*],
    ),
    midrule,
    ..noise-scale-rows.map(r => (
      r.alpha, sci(r.eta_median), sci(r.eta_p99), sci(r.eta_max), [#r.beyond_acc_pct ± #r.beyond_acc_ci], [#r.beyond_gyro_pct ± #r.beyond_gyro_ci],
    )).flatten(),
    bottomrule,
  ),
  caption: [Noise magnitude inside the bursts, on channel X (β = 1), over 10 perturbation draws, and
    the share of burst samples whose perturbed value lies beyond what the sensor can record. Even
    Gaussian noise (α = 2) puts a quarter of accelerometer burst samples out of range; the gyroscope
    stays in range until the tails get heavy. Median, percentile and maximum are over all draws
    together; shares are means ± 95% confidence interval.],
) <tab:noise-scale>
]

#let asr-sensor-rows = csv("asr_by_sensor.csv", row-type: dictionary)

#let asr-sensor-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 5,
    align: (left, left, right, right, right),
    toprule,
    table.header([*Family*], [*Model*], [*Accelerometer (%)*], [*Gyroscope (%)*], [*Ratio*]),
    midrule,
    ..grouped-rows(asr-sensor-rows, "family", label: g => g.replace(" (", "\n("), r => (
      r.model, [#r.acc_pct ± #r.acc_ci], [#r.gyro_pct ± #r.gyro_ci], [#r.ratio×],
    )),
    bottomrule,
  ),
  caption: [Attack success rate on windows hit by a burst, averaged over all α, β and channel sets of
    each sensor; mean ± 95% confidence interval over 10 perturbation draws. Every model but the GRU is fooled more often by the
    accelerometer bursts, up to 10× for the random forest.],
) <tab:asr-sensor>
]

#let burst-figure = [
#figure(
  image("figures/burst_example.pdf", width: 100%),
  caption: [One burst on axis X of a test recording during walking, clean (black) and perturbed. The
    burst covers the same samples on both sensors; dashed lines mark the sensor range. With the same
    γ = 1, the accelerometer burst leaves the physically possible range even for Gaussian noise.],
) <fig:burst>
]

#let asr-sensor-figure = [
#figure(
  image("figures/asr_by_sensor.pdf", width: 100%),
  caption: [Attack success rate on hit windows against α, accelerometer vs gyroscope configurations
    (mean over β, channel sets and 3 seeds). Lines are means over 10 perturbation draws; shaded bands are
    95% confidence intervals.],
) <fig:asr-sensor>
]
