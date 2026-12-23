// Experimental setup. Data: perturbation_grid.csv, tabular_hyperparams.csv (make_text_tables.py; both
// are read from what was actually generated / trained, not from the current code defaults).
//
// Defines two tables; nothing is shown until you place one. Import the ones you want:
//   #import "experiment_tables.typ": perturbation-table, hyperparam-table
//   #perturbation-table   (label <tab:perturbation>: noise / burst grid of the attack)
//   #hyperparam-table     (label <tab:hyperparams>:  tabular models' search grids and chosen values)
#import "booktabs.typ": *

#let perturbation-rows = csv("perturbation_grid.csv", row-type: dictionary)

#let perturbation-table = [
#figure(
  table(
    ..booktabs-args,
    columns: (auto, auto, 1fr),
    align: left,
    toprule,
    table.header([*Group*], [*Setting*], [*Value*]),
    midrule,
    ..grouped-rows(perturbation-rows, "group", r => (r.setting, r.value)),
    bottomrule,
  ),
  caption: [Perturbation grid: α-stable noise bursts added to the raw test signals.],
) <tab:perturbation>
]

#let hyperparam-rows = csv("tabular_hyperparams.csv", row-type: dictionary)

#let hyperparam-table = [
#figure(
  table(
    ..booktabs-args,
    columns: (auto, 1.2fr, 1.2fr, 1fr),
    align: left,
    toprule,
    table.header([*Model*], [*Searched*], [*Fixed*], [*Selected (seeds 0, 1, 2)*]),
    midrule,
    // one line per seed
    ..hyperparam-rows.map(r => (r.model, r.searched, r.fixed, r.selected.replace(" / ", "\n"))).flatten(),
    bottomrule,
  ),
  caption: [Hyperparameters of the tabular models, chosen by validation macro F1 on the official split.],
) <tab:hyperparams>
]
