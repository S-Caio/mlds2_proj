// booktabs-style rules for tables: use with `stroke: none` on the table.
#let toprule = table.hline(stroke: 0.08em)
#let midrule = table.hline(stroke: 0.05em)
#let bottomrule = table.hline(stroke: 0.08em)
// light rule between row groups
#let grouprule = table.hline(stroke: 0.03em)
// partial rule under a spanning header, like \cmidrule(lr){a-b}: columns start..end (inclusive), drawn
// above row y (counted from the table's first row, header included)
#let cmidrule(y, start, end) = table.hline(y: y, start: start, end: end + 1, stroke: 0.03em)

// common table settings
#let booktabs-args = (stroke: none, inset: (x: 0.6em, y: 0.45em))

// rows grouped by `key`, one merged cell per group (vertically centred), hairline between groups.
// `cells(r)` gives the remaining cells of one row as an array; `label(g)` formats the group cell.
#let grouped-rows(rows, key, cells, label: g => g) = {
  let groups = rows.map(r => r.at(key)).dedup()
  groups.enumerate().map(((i, g)) => {
    let members = rows.filter(r => r.at(key) == g)
    if i > 0 { (grouprule,) }
    (table.cell(rowspan: members.len(), align: left + horizon)[#label(g)],)
    members.map(cells).flatten()
  }).flatten()
}
