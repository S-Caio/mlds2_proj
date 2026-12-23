// UCI HAPT dataset facts. Data: dataset_split.csv, dataset_classes.csv (make_text_tables.py);
// recording facts from dataset/README.txt.
//
// Defines three tables; nothing is shown until you place one. Import the ones you want:
//   #import "dataset_tables.typ": dataset-table, split-table, classes-table
//   #dataset-table      (label <tab:dataset>: recording facts)
//   #split-table        (label <tab:split>:   official subject split)
//   #classes-table      (label <tab:classes>: windows per activity)
#import "booktabs.typ": *

#let fmt-int(s) = {
  // thousands separator: 10929 -> 10,929
  let d = str(s).clusters().rev()
  d.chunks(3).map(c => c.rev().join()).rev().join(",")
}

#let dataset-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 2,
    align: (left, left),
    toprule,
    [Subjects], [30 volunteers, aged 19–48],
    [Recordings], [61 sessions],
    [Device], [Samsung Galaxy S II, worn on the waist],
    [Signals], [3-axis accelerometer + 3-axis gyroscope, 50 Hz],
    [Windows], [2.56 s (128 samples), 50% overlap],
    [Features], [561 per window],
    [Classes], [6 basic activities + 6 postural transitions],
    bottomrule,
  ),
  caption: [The UCI HAPT dataset.],
) <tab:dataset>
]

#let split-rows = csv("dataset_split.csv", row-type: dictionary)

#let split-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 4,
    align: (left, right, right, left),
    toprule,
    table.header([*Part*], [*Subjects*], [*Windows*], [*Subject IDs*]),
    midrule,
    ..split-rows.map(r => {
      let name = if r.role == "" { r.part } else { h(1em) + [of which #r.role] }
      let cells = (name, r.subjects, fmt-int(r.windows), r.ids)
      if r.part == "Total" { (midrule, ..cells) } else { cells }
    }).flatten(),
    bottomrule,
  ),
  caption: [Official subject split. Validation subjects are held out of the training subjects
    for model selection.],
) <tab:split>
]

#let class-rows = csv("dataset_classes.csv", row-type: dictionary)

#let classes-table = [
#figure(
  table(
    ..booktabs-args,
    columns: 6,
    align: (left, left, right, right, right, right),
    toprule,
    table.header([*Group*], [*Activity*], [*Windows*], [*Share (%)*], [*Train*], [*Test*]),
    midrule,
    ..grouped-rows(class-rows, "group", r => (
      r.activity, fmt-int(r.windows), r.share_pct, fmt-int(r.train), fmt-int(r.test),
    )),
    bottomrule,
  ),
  caption: [Windows per activity, overall and in the official train / test subjects.],
) <tab:classes>
]
