// Clean (unperturbed) results on the official split: test on its 9 subjects (3162 windows), mean ± SD over
// 3 seeds. Data: clean_test_accuracy.csv (make_text_tables.py; it also has the 5-fold CV numbers).
#import "booktabs.typ": *

#let clean-rows = csv("clean_test_accuracy.csv", row-type: dictionary)
#let pm(m, sd) = [#m ± #sd]

#figure(
  table(
    ..booktabs-args,
    columns: 4,
    align: (left, left, right, right),
    toprule,
    table.header([*Family*], [*Model*], [*Accuracy (%)*], [*Macro F1 (%)*]),
    midrule,
    // "Tabular (561 features)" -> two lines, so the model column has room
    ..grouped-rows(clean-rows, "family", label: g => g.replace(" (", "\n("), r => (
      r.model,
      pm(r.test_acc_pct, r.test_acc_sd_pct), pm(r.test_macro_f1_pct, r.test_macro_f1_sd_pct),
    )),
    bottomrule,
  ),
  caption: [Test-set performance on unperturbed data (mean ± SD over 3 seeds).],
) <tab:clean-test>
