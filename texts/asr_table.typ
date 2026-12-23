// Attack success rate on hit windows per model over the whole perturbation grid, with the uncertainty from 10
// perturbation draws. Data: asr_summary.csv (make_text_tables.py, from output/replicates/full; the CSV also has
// the SD between draws).
//
//   #import "asr_table.typ": asr-table
//   #asr-table            (label <tab:asr>)
#import "booktabs.typ": *

#let asr-rows = csv("asr_summary.csv", row-type: dictionary)

#let asr-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 4,
    align: (left, left, right, center),
    toprule,
    table.header([*Family*], [*Model*], [*ASR (%)*], [*95% CI*]),
    midrule,
    ..grouped-rows(asr-rows, "family", label: g => g.replace(" (", "\n("), r => (
      r.model, r.asr_hit_pct, [#r.ci_lo – #r.ci_hi],
    )),
    bottomrule,
  ),
  caption: [Attack success rate (ASR) on hit windows, i.e. test windows that overlap at least one burst:
    among those a model classifies correctly on clean input, the share it misclassifies after the
    perturbation. Averaged over all configurations with β ≠ 0 and the Gaussian ones, with equal weight for every α. The 95% confidence
    interval comes from 10 perturbation draws (new burst positions and noise values).],
) <tab:asr>
]
