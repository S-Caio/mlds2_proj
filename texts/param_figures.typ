// Attack success rate against one noise parameter, one line per value of the other (alternative to the
// α × β heatmaps). Figures: make_param_figures.py (from output/replicates/{full,beta0}, 10 perturbation draws).
//
// Nothing is shown until you place a figure. Import the ones you want:
//   #import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, axes-model-figure, beta-model-figure
//   #alpha-sensor-figure   (<fig:alpha-sensor>: ASR vs α, lines per β; accelerometer | gyroscope)
//   #beta-sensor-figure    (<fig:beta-sensor>:  ASR vs β, lines per α; accelerometer | gyroscope)
//   #beta-model-figure     (<fig:beta-model>:   ASR vs β, lines per α; one panel per model and sensor, first row cut)
//   #axes-model-figure     (<fig:axes-model>:   ASR vs α, lines per β; one panel per model and sensor)
//   #beta-symmetry-figure (<fig:beta-symmetry>: ASR(+|β|) − ASR(−|β|) vs α, lines per |β|; one panel per model)
// Zooms (cut y axes):
//   #alpha-trees-figure    (<fig:alpha-trees>:  ASR vs α; random forest and XGBoost, both sensors)
//   #beta-trees-figure     (<fig:beta-trees>:   ASR vs β; random forest and XGBoost, both sensors)
//   #alpha-acc-figure      (<fig:alpha-acc>:    ASR vs α; accelerometer, the four most affected models)
//   #beta-acc-figure       (<fig:beta-acc>:     ASR vs β; accelerometer, the four most affected models)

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
    bursts (mean over the 8 models, the channel sets and 3 seeds). β was tested at 0, ±0.6, ±0.8 and ±1.
    Lines are means over 10 perturbation
    draws; shaded bands are 95% confidence intervals.],
) <fig:beta-sensor>
]

#let beta-model-figure = [
#figure(
  image("figures/param_beta_by_model_zoom.pdf", width: 100%),
  caption: [Attack success rate on hit windows against β, one line per α, for each model and attacked sensor.
    Darker lines have smaller α (heavier tails); gray is Gaussian noise (α = 2), where β has no effect. β
    was tested at 0, ±0.6, ±0.8 and ±1. The y axis of the first row is cut to 70–100%. Mean over the channel sets of each sensor, 3 seeds and 10
    perturbation draws; whiskers are 95% confidence intervals over the draws (typically ±1 percentage point).],
) <fig:beta-model>
]

#let axes-model-figure = [
#figure(
  image("figures/param_alpha_by_model.pdf", width: 100%),
  caption: [Attack success rate on hit windows against α, one line per β, for each model and attacked sensor.
    Darker lines have larger |β|; dashed lines have β < 0; gray is symmetric noise (β = 0). All lines meet at α = 2, where β has no effect.
    Mean over the channel sets of each sensor, 3 seeds and 10
    perturbation draws; whiskers are 95% confidence intervals over the draws (typically ±1 percentage point).],
) <fig:axes-model>
]

#let alpha-trees-figure = [
#figure(
  image("figures/param_alpha_zoom_trees.pdf", width: 100%),
  caption: [Zoom of @fig:axes-model on the tree-based models: attack success rate on hit windows against α, one
    line per β (gray: β = 0). The y axes are cut and differ between sensors: 30–65% for the accelerometer, 3–9% for the
    gyroscope. Whiskers are 95% confidence intervals over the 10 perturbation draws.],
) <fig:alpha-trees>
]

#let beta-trees-figure = [
#figure(
  image("figures/param_beta_zoom_trees.pdf", width: 100%),
  caption: [Zoom of @fig:beta-model on the tree-based models: attack success rate on hit windows against β, one
    line per α. The y axes are cut and differ between sensors: 30–65% for the accelerometer, 3–9% for the
    gyroscope. Whiskers are 95% confidence intervals over the 10 perturbation draws.],
) <fig:beta-trees>
]

#let alpha-acc-figure = [
#figure(
  image("figures/param_alpha_acc_zoom.pdf", width: 100%),
  caption: [Zoom of the first row of @fig:axes-model: attack success rate on hit windows against α, one line per
    β (gray: β = 0), for accelerometer bursts on the four most affected models. The y axis is cut to 70–90%. Whiskers are 95%
    confidence intervals over the 10 perturbation draws.],
) <fig:alpha-acc>
]

#let beta-acc-figure = [
#figure(
  image("figures/param_beta_acc_zoom.pdf", width: 100%),
  caption: [Zoom of the first row of @fig:beta-model: attack success rate on hit windows against β, one line per
    α, for accelerometer bursts on the four most affected models. The y axis is cut to 70–90%. Whiskers are 95%
    confidence intervals over the 10 perturbation draws.],
) <fig:beta-acc>
]

#let beta-symmetry-figure = [
#figure(
  image("figures/param_beta_symmetry.pdf", width: 100%),
  caption: [Symmetry in β: attack success rate on hit windows at +|β| minus that at −|β|, in percentage points,
    against α. Zero means the sign of β does not matter; above zero, positive β is more harmful. Darker lines have
    larger |β|. α = 2 is left out because β has no effect there. Mean over the channel sets of each sensor, 3 seeds
    and 10 perturbation draws; whiskers are 95% confidence intervals of the difference, taken within each draw.
    Points are shifted slightly along the α axis to separate the whiskers.],
) <fig:beta-symmetry>
]

// Noise-scale sweep (make_sweep_figures.py, from scale_sweep.py) and per-axis β effect (make_subject_tables.py)
//   #sweep-acc-figure, #sweep-gyro-figure   (<fig:sweep-acc>, <fig:sweep-gyro>: ASR and collapse share vs k, lines per α)
//   #beta-axis-figure                       (<fig:beta-axis>: ASR(β > 0) − ASR(β < 0) for each single axis)

#let sweep-acc-figure = [
#figure(
  image("figures/sweep_acc.pdf", width: 100%),
  caption: [Noise-scale sweep, accelerometer: attack success rate on hit windows, and share of the errors that go to the
    most common wrong class, against the noise scale k (γ = k · σ of the clean channel). One line per α; each averages
    β = ±0.6, ±0.8 and ±1 (at α = 2, β has no effect). β = 0 was also run but is not included. Dashed: ceiling, the ASR of a model that
    assigns every window to its most common wrong class. Mean over the three single axes, 3 perturbation draws and 3 seeds.
    Shares based on few errors (small k) are noisy; those with fewer than 100 errors are left out.],
) <fig:sweep-acc>
]

#let sweep-gyro-figure = [
#figure(
  image("figures/sweep_gyro.pdf", width: 100%),
  caption: [Noise-scale sweep, gyroscope. Same layout and averaging as @fig:sweep-acc: each line averages
    β = ±0.6, ±0.8 and ±1.],
) <fig:sweep-gyro>
]

#let beta-axis-figure = [
#figure(
  image("figures/beta_by_axis.pdf", width: 100%),
  caption: [Effect of the sign of β for each single axis (γ = 1): ASR at positive β minus ASR at negative β, averaged over
    |β| = 0.6, 0.8 and 1 and α < 2. Whiskers are 95% confidence intervals over the test subjects.],
) <fig:beta-axis>
]

//   #offset-figure   (<fig:offset>: β = +1 minus β = −1 with full noise, spikes only, offset only; make_variant_results.py)
#let offset-figure = [
#figure(
  image("figures/offset_spikes.pdf", width: 100%),
  caption: [Why the sign of β matters: ASR at β = +1 minus ASR at β = −1 for accelerometer bursts (γ = 1, mean over α = 1.5, 1 and
    0.75). _Offset only_: every sample of a burst is replaced by the median noise of that burst. _Spikes only_: that median is subtracted.
    Whiskers are 95% confidence intervals over the test subjects.],
) <fig:offset>
]

//   #sweep-limit-acc-figure, #sweep-limit-gyro-figure   (<fig:sweep-limit-acc>, <fig:sweep-limit-gyro>: the same sweep with the
//                                                        perturbed signal limited to the sensor range; compare_sweeps.py)
#let sweep-limit-acc-figure = [
#figure(
  image("figures/sweep_limit_acc.pdf", width: 100%),
  caption: [Noise-scale sweep with the perturbed signal limited to the sensor range (±2 g), accelerometer. Same layout, noise and
    averaging as @fig:sweep-acc: each line averages β = ±0.6, ±0.8 and ±1.],
) <fig:sweep-limit-acc>
]

#let sweep-limit-gyro-figure = [
#figure(
  image("figures/sweep_limit_gyro.pdf", width: 100%),
  caption: [Noise-scale sweep with the perturbed signal limited to the sensor range (±10 rad/s), gyroscope. Same layout, noise and
    averaging as @fig:sweep-gyro: each line averages β = ±0.6, ±0.8 and ±1.],
) <fig:sweep-limit-gyro>
]
