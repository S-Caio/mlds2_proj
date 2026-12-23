// Attack success rate against one noise parameter, one line per value of the other (alternative to the
// α × β heatmaps). Figures: make_param_figures.py (from output/replicates/full, 10 perturbation draws).
//
// Two versions, two charts each; nothing is shown until you place one. Import the ones you want:
//   #import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, alpha-model-figure, beta-model-figure
//   #alpha-sensor-figure   (<fig:alpha-sensor>: ASR vs α, lines per β; accelerometer | gyroscope)
//   #beta-sensor-figure    (<fig:beta-sensor>:  ASR vs β, lines per α; accelerometer | gyroscope)
//   #alpha-model-figure    (<fig:alpha-model>:  ASR vs α, lines per β; one panel per model)
//   #beta-model-figure     (<fig:beta-model>:   ASR vs β, lines per α; one panel per model and sensor)
//   #axes-model-figure     (<fig:axes-model>:   ASR vs α, lines per β; one panel per model and sensor)

#let alpha-sensor-figure = [
#figure(
  image("figures/param_alpha_by_sensor.pdf", width: 100%),
  caption: [Attack success rate on hit windows against α, one line per β, for accelerometer and gyroscope
    bursts (mean over the 8 models, the channel sets and 3 seeds). All lines meet at α = 2, where the noise
    is Gaussian and β has no effect. Lines are means over 10 perturbation
    draws; shaded bands are 95% confidence intervals.],
) <fig:alpha-sensor>
]

#let beta-sensor-figure = [
#figure(
  image("figures/param_beta_by_sensor.pdf", width: 100%),
  caption: [Attack success rate on hit windows against β, one line per α, for accelerometer and gyroscope
    bursts (mean over the 8 models, the channel sets and 3 seeds). No β between −0.6 and 0.6 was tested;
    the axis is compressed there. Lines are means over 10 perturbation
    draws; shaded bands are 95% confidence intervals.],
) <fig:beta-sensor>
]

#let alpha-model-figure = [
#figure(
  image("figures/param_alpha_by_model.pdf", width: 100%),
  caption: [Attack success rate on hit windows against α, one line per β, for each model (mean over both
    sensors, the channel sets and 3 seeds). Lines are means over 10 perturbation
    draws; shaded bands are 95% confidence intervals.],
) <fig:alpha-model>
]

#let beta-model-figure = [
#figure(
  image("figures/param_beta_by_model.pdf", width: 100%),
  caption: [Attack success rate on hit windows against β, one line per α, for each model and attacked sensor.
    Darker lines have smaller α (heavier tails); gray is Gaussian noise (α = 2), where β has no effect. No β
    between −0.6 and 0.6 was tested; the axis is compressed there. Mean over the channel sets of each sensor, 3 seeds and 10
    perturbation draws; whiskers are 95% confidence intervals over the draws (typically ±1 percentage point).],
) <fig:beta-model>
]

#let axes-model-figure = [
#figure(
  image("figures/param_axes_by_model.pdf", width: 100%),
  caption: [Attack success rate on hit windows against α, one line per β, for each model and attacked sensor.
    Darker lines have larger |β|; dashed lines have β < 0. All lines meet at α = 2, where β has no effect.
    Mean over the channel sets of each sensor, 3 seeds and 10
    perturbation draws; whiskers are 95% confidence intervals over the draws (typically ±1 percentage point).],
) <fig:axes-model>
]
