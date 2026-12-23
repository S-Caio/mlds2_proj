"""
make_param_figures.py -- line charts of attack success rate (hit windows) against one noise parameter, with one
line per value of the other: a simpler alternative to the α × β heatmaps of plot_asr.py.

    python make_param_figures.py [--no-beta0] [--out-dir DIR]

β = 0 (symmetric noise, output/replicates/beta0) is a gray line (x = α) or a point (x = β, axis to scale);
--no-beta0 leaves it out and compresses the β axis instead.

Charts:
    split by sensor  (1 x 2 panels: accelerometer | gyroscope; mean over the 8 models and the channel sets)
        texts/figures/param_alpha_by_sensor.pdf   x = α, one line per β
        texts/figures/param_beta_by_sensor.pdf    x = β, one line per α
by model and sensor (4 x 4 panels; hue = sensor, shade = the other parameter; mean over the channel sets)
        texts/figures/param_alpha_by_model.pdf    x = α, one line per β
        texts/figures/param_beta_by_model.pdf     x = β, one line per α
        texts/figures/param_beta_by_model_zoom.pdf   as param_beta_by_model, first row cut to 70-100%
        texts/figures/param_beta_acc_zoom.pdf     its first row (accelerometer) with the y axis cut to 70-90%
        texts/figures/param_alpha_acc_zoom.pdf    the same with x = α, one line per β (first row of param_alpha_by_model)
        texts/figures/param_beta_zoom_trees.pdf   both sensors for random forest and XGBoost, one cut y axis per sensor
        texts/figures/param_alpha_zoom_trees.pdf  the same with x = α, one line per β (zoom of param_alpha_by_model)
symmetry in β (2 x 4 panels, one per model; hue = sensor, shade = |β|)
        texts/figures/param_beta_symmetry.pdf     x = α, y = ASR(+|β|) - ASR(-|β|), in percentage points
(+ a .png preview of each). Source: output/replicates/full (replicates.py): mean over 10 perturbation draws,
shaded band (figures by model: whisker) = 95% confidence interval of that mean.

Colours (dataviz default palette, checked with its validate_palette.py --ordinal):
    β is two-sided -> diverging: red for β < 0, blue for β > 0, darker = larger |β|.
    α is ordered   -> one blue ramp, darker = heavier tails; α = 2 (Gaussian) is the gray reference line
                      (seven blue steps cannot all be told apart).
Tested β: 0, ±0.6, ±0.8, ±1. With --no-beta0, β lines are not drawn across the gap between -0.6 and 0.6, and the
β axis is compressed there (shaded 'not tested' band).
"""
import argparse
import os

import matplotlib
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

import replicates as rp
from make_scale_figures import INK, INK2, MODELS, NICE, SENSORS, style

FIG = "texts/figures"
ALPHAS = [2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5]
TREES = [m for m in MODELS if NICE[m[1]] in ("Random forest", "XGBoost")]
BETAS = [-1.0, -0.8, -0.6, 0.6, 0.8, 1.0]                  # main() adds 0 unless --no-beta0
LEGEND_BETAS = [-0.6, 0.6, -0.8, 0.8, -1.0, 1.0]

ALPHA_COL = dict(zip(ALPHAS, ["#8c8c8c", "#84b9f3", "#519ced", "#257de0", "#1d6ac6", "#1757ac", "#0e3d7e"]))
BETA_COL = {0.0: "#8c8c8c", -0.6: "#f39a98", -0.8: "#ec4647", -1.0: "#b32325", 0.6: "#84b9f3", 0.8: "#257de0", 1.0: "#0f4a96"}
LINE = dict(linewidth=1.6, marker="o", markersize=3.2, markeredgecolor="white", markeredgewidth=0.5)


def load():
    d = pd.concat([rp.load(), rp.load_beta0()], ignore_index=True) if 0.0 in BETAS else rp.load()
    return d[d["arch"].isin([a for _, a in MODELS])]       # only the models shown in the write-up


def band_line(ax, x, t, **line):
    """Mean over the draws with its 95% CI as a band; t: rows of replicates.mean_ci in plotting order."""
    ax.fill_between(x, t["lo"], t["hi"], color=line["color"], alpha=0.22, linewidth=0, zorder=1.5)
    ax.plot(x, t["mean"], **line)


def whisker_line(ax, x, t, **line):
    """Thin line through the means; each measured point is its 95% CI drawn as a capped whisker (no round marker:
    the intervals are narrower than one, so it would hide them)."""
    ax.plot(x, t["mean"], zorder=2, **line)
    ax.errorbar(x, t["mean"], yerr=t["half"], fmt="none", ecolor=line["color"], elinewidth=0.9, capsize=2.2, capthick=0.9,
                zorder=3)


def alpha_panel(ax, sub):
    """x = α (2 -> 0.5, i.e. heavier tails to the right), one line per β."""
    t = rp.mean_ci(sub, ["beta", "alpha"])
    for b in BETAS:
        y = t.loc[b].reindex(ALPHAS)
        band_line(ax, y.index, y, color=BETA_COL[b], **LINE)
    ax.set_xlim(2.08, 0.42)
    ax.set_xticks([2, 1.5, 1, 0.5])


GAP = 0.4   # each side of β is shifted towards 0 by this much: the untested (−0.6, 0.6) shrinks to (−0.2, 0.2)


def beta_x(b):
    if 0.0 in BETAS:                               # with a point at 0 the axis is to scale
        return b
    return b + GAP if b < 0 else b - GAP


def beta_sides(y):
    """Pieces of a line against β that are drawn separately: one line with β = 0, else none across the gap."""
    return [y] if 0.0 in BETAS else [y[y.index < 0], y[y.index > 0]]


def beta_panel(ax, sub):
    """x = β, one line per α; the two sides of the untested gap are drawn separately, on a compressed axis."""
    t = rp.mean_ci(sub, ["alpha", "beta"])
    for a in ALPHAS:
        y = t.loc[a]
        for side in beta_sides(y):
            band_line(ax, [beta_x(b) for b in side.index], side, color=ALPHA_COL[a], zorder=3 if a < 2 else 2, **LINE)
    beta_axis(ax)


def beta_axis(ax, sparse_ticks=False):
    ax.set_xticks([beta_x(b) for b in BETAS])
    lab = [f"{b:g}".replace("-", "−") for b in BETAS]
    if 0.0 in BETAS:                                # to scale: label what fits, tick every measured value
        wide = ax.get_subplotspec().get_gridspec().ncols <= 2
        ax.set_xticklabels([l if abs(b) in ((0, 0.6, 1) if wide else (0, 1)) else "" for l, b in zip(lab, BETAS)])
        return
    if sparse_ticks:   # small panels: label the ends of each side only
        lab = [l if abs(b) in (0.6, 1.0) else "" for l, b in zip(lab, BETAS)]
    ax.set_xticklabels(lab)
    ax.axvspan(-0.12, 0.12, color="#f4f4f4", zorder=0, linewidth=0)
    ax.text(0, 97, "not\ntested", ha="center", va="top", fontsize=5.5, color=INK2, linespacing=1.0)


def legend_alpha_lines():
    return [plt.Line2D([], [], color=ALPHA_COL[a], **LINE,
                       label=f"α = {a:g}" + (" (Gauss.)" if a == 2 else "")) for a in ALPHAS]


def legend_beta_lines():
    return [plt.Line2D([], [], color=BETA_COL[b], **LINE, label=f"β = {b:g}".replace("-", "−")) for b in BETAS]


def finish(fig, axes, xlabel, handles, title, name, ncol):
    for ax in axes.flat:
        ax.set_ylim(0, 100)
    for ax in axes[:, 0] if axes.ndim == 2 else axes[:1]:
        ax.set_ylabel("ASR, hit windows (%)", fontsize=7.5, color=INK)
    for ax in axes[-1, :] if axes.ndim == 2 else axes:
        ax.set_xlabel(xlabel, fontsize=7.5, color=INK)
    fig.legend(handles=handles, title=title, title_fontsize=7, loc="outside lower center", ncol=ncol, fontsize=7,
               frameon=False, columnspacing=1.2, handlelength=2.2)
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300)
    plt.close(fig)


def by_sensor(d):
    for kind in ("alpha", "beta"):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
        for ax, s in zip(axes, SENSORS):
            style(ax)
            sub = d[d["sensor"] == s]
            (alpha_panel if kind == "alpha" else beta_panel)(ax, sub)
            ax.set_title(SENSORS[s]["name"], fontsize=8, color=INK)
        if kind == "alpha":
            finish(fig, axes, "α (heavier tails →)", legend_beta_lines(), "One line per β", "param_alpha_by_sensor", 6)
        else:
            finish(fig, axes, "β (skewness)", legend_alpha_lines(), "One line per α", "param_beta_by_sensor", 7)


# hue = sensor (as in make_scale_figures.py), shade = value of the other parameter
ALPHA_SHADE = {"acc": ALPHA_COL,
               "gyro": dict(zip(ALPHAS, ["#8c8c8c", "#f29a66", "#e97a35", "#d2601c", "#ad4a10", "#86370a", "#5c2404"]))}
ABS_BETA_SHADE = {"acc": {0.0: "#8c8c8c", 0.6: "#84b9f3", 0.8: "#257de0", 1.0: "#0f4a96"},
                  "gyro": {0.0: "#8c8c8c", 0.6: "#f29a66", 0.8: "#d2601c", 1.0: "#86370a"}}


def line_style(sensor, param, v):
    """Line for value v of the parameter that is not on the x axis."""
    if param == "alpha":
        return dict(color=ALPHA_SHADE[sensor][v], linewidth=1.0)
    return dict(color=ABS_BETA_SHADE[sensor][abs(v)], linewidth=1.0, linestyle="-" if v >= 0 else (0, (3, 1.5)))


def by_model_sensor(d, x, zoom=None):
    """No averaging over the other noise parameter: x = "alpha" -> one line per β; x = "beta" -> one line per α.
    4 x 4 panels: each model has an accelerometer panel with a gyroscope panel below it (mean over the channel
    sets and training seeds).
    zoom=(lo, hi): cut the y axis of the first row (accelerometer, four most affected models) to that range,
    marked in its axis label and with break marks (file *_zoom)."""
    other, values = ("beta", BETAS) if x == "alpha" else ("alpha", ALPHAS)
    fig, axes = plt.subplots(4, 4, figsize=(6.3, 7.6), sharex=True, sharey="row" if zoom else True)
    for i, (fam, a) in enumerate(MODELS):
        t = rp.mean_ci(d[(d["family"] == fam) & (d["arch"] == a)], ["sensor", other, x])
        for k, s in enumerate(SENSORS):
            ax = axes[2 * (i // 4) + k, i % 4]
            style(ax)
            for v in values:
                y, ln = t.loc[s, v], line_style(s, other, v)
                if x == "alpha":
                    y = y.reindex(ALPHAS)
                    whisker_line(ax, y.index, y, **ln)
                else:
                    for side in beta_sides(y):
                        whisker_line(ax, [beta_x(b) for b in side.index], side, **ln)
            if x == "alpha":
                ax.set_xlim(2.08, 0.42)
                ax.set_xticks([2, 1.5, 1, 0.5])
            else:
                beta_axis(ax, sparse_ticks=True)
            ax.set_ylim(0, 100)
            if zoom and i < 4 and k == 0:
                lo, hi = zoom
                assert t.loc[s, "lo"].min() >= lo and t.loc[s, "hi"].max() <= hi, "data outside the cut axis"
                ax.set_ylim(lo, hi)
                ax.set_yticks(range(lo, hi + 1, 10))
                if x == "beta":
                    [t_.set_y(lo + 0.97 * (hi - lo)) for t_ in ax.texts]        # "not tested" label
                ax.plot([0, 0], [0.035, 0.065], transform=ax.transAxes, linestyle="none", clip_on=False, zorder=5,
                        marker=[(-1, -0.5), (1, 0.5)], markersize=6, color=INK2, markeredgewidth=0.8)
            if k == 0:
                ax.set_title(NICE[a], fontsize=8, color=INK)
            if i % 4 == 0:
                ax.set_ylabel(f"{SENSORS[s]['name']}\n"
                              + (f"ASR (%), axis {zoom[0]}–{zoom[1]}" if zoom and i < 4 and k == 0
                                 else "ASR, hit windows (%)"), fontsize=7, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("α (heavier tails →)" if x == "alpha" else "β (skewness)", fontsize=7.5, color=INK)
    order = LEGEND_BETAS + ([0.0] if 0.0 in BETAS else []) if other == "beta" else ALPHAS     # legend fills column by column
    sym = "β" if other == "beta" else "α"
    handles = [tuple(plt.Line2D([], [], **line_style(s, other, v)) for s in SENSORS) for v in order]
    labels = [f"{sym} = {v:g}".replace("-", "−") + (" (Gaussian)" if other == "alpha" and v == 2 else "") for v in order]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
               title=f"One line per {sym} (blue: accelerometer, orange: gyroscope)", title_fontsize=7,
               loc="outside lower center", ncol=(4 if 0.0 in BETAS else 3) if other == "beta" else 4, fontsize=7, frameon=False,
               columnspacing=1.6, handlelength=5)
    name = f"param_{x}_by_model" + ("_zoom" if zoom else "")
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300)
    plt.close(fig)


def acc_zoom(d, x, models=MODELS[:4], lo=70, hi=90):
    """Accelerometer panels of param_alpha_by_model (x = "alpha", one line per β) or param_beta_by_model (x = "beta",
    one line per α) for some models (default: the four most affected ones, its first row), y axis cut to lo-hi."""
    other, values = ("beta", BETAS) if x == "alpha" else ("alpha", ALPHAS)
    fig, axes = plt.subplots(1, len(models), figsize=(6.3, 3.3), sharex=True, sharey=True)
    for ax, (fam, a) in zip(axes, models):
        style(ax)
        t = rp.mean_ci(d[(d["family"] == fam) & (d["arch"] == a) & (d["sensor"] == "acc")], [other, x])
        assert t["lo"].min() >= lo and t["hi"].max() <= hi, "data outside the cut axis"
        for v in values:
            y, ln = t.loc[v], line_style("acc", other, v)
            if x == "alpha":
                y = y.reindex(ALPHAS)
                whisker_line(ax, y.index, y, **ln)
            else:
                for side in beta_sides(y):
                    whisker_line(ax, [beta_x(b) for b in side.index], side, **ln)
        if x == "alpha":
            ax.set_xlim(2.08, 0.42)
            ax.set_xticks([2, 1.5, 1, 0.5])
        else:
            beta_axis(ax, sparse_ticks=True)
            [t_.set_y(lo + 0.97 * (hi - lo)) for t_ in ax.texts]                # "not tested" label, inside the cut axis
        ax.set_ylim(lo, hi)
        ax.set_yticks(range(lo, hi + 1, 5))
        ax.set_title(NICE[a], fontsize=8, color=INK)
        ax.set_xlabel("α (heavier tails →)" if x == "alpha" else "β (skewness)", fontsize=7.5, color=INK)
    axes[0].set_ylabel(f"Accelerometer\nASR, hit windows (%), axis from {lo}%", fontsize=7, color=INK)
    order = LEGEND_BETAS + ([0.0] if 0.0 in BETAS else []) if other == "beta" else ALPHAS     # legend fills column by column
    sym = "β" if other == "beta" else "α"
    handles = [plt.Line2D([], [], **line_style("acc", other, v),
                          label=f"{sym} = {v:g}".replace("-", "−") + (" (Gaussian)" if other == "alpha" and v == 2 else ""))
               for v in order]
    fig.legend(handles=handles, title=f"One line per {sym}", title_fontsize=7, loc="outside lower center",
               ncol=(4 if 0.0 in BETAS else 3) if other == "beta" else 4, fontsize=7, frameon=False)
    fig.savefig(os.path.join(FIG, f"param_{x}_acc_zoom.pdf"))
    fig.savefig(os.path.join(FIG, f"param_{x}_acc_zoom.png"), dpi=300)
    plt.close(fig)


def zoom_trees(d, x, limits={"acc": (30, 65, 5), "gyro": (3, 9, 1)}):
    """Random forest and XGBoost panels of param_alpha_by_model (x = "alpha", one line per β) or param_beta_by_model
    (x = "beta", one line per α), both sensors, y axis cut per sensor to limits = (lo, hi, tick step). The two rows
    have different scales."""
    other, values = ("beta", BETAS) if x == "alpha" else ("alpha", ALPHAS)
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.2), sharex=True, sharey="row")
    for j, (fam, a) in enumerate(TREES):
        t = rp.mean_ci(d[(d["family"] == fam) & (d["arch"] == a)], ["sensor", other, x])
        for k, s in enumerate(SENSORS):
            ax, (lo, hi, step) = axes[k, j], limits[s]
            assert t.loc[s, "lo"].min() >= lo and t.loc[s, "hi"].max() <= hi, "data outside the cut axis"
            style(ax)
            for v in values:
                y, ln = t.loc[s, v], line_style(s, other, v)
                if x == "alpha":
                    y = y.reindex(ALPHAS)
                    whisker_line(ax, y.index, y, **ln)
                else:
                    for side in beta_sides(y):
                        whisker_line(ax, [beta_x(b) for b in side.index], side, **ln)
            if x == "alpha":
                ax.set_xlim(2.08, 0.42)
                ax.set_xticks([2, 1.5, 1, 0.5])
            else:
                beta_axis(ax, sparse_ticks=True)
                [t_.set_y(lo + 0.97 * (hi - lo)) for t_ in ax.texts]            # "not tested" label, inside the cut axis
            ax.set_ylim(lo, hi)
            ax.set_yticks(range(lo, hi + 1, step))
            if k == 0:
                ax.set_title(NICE[a], fontsize=8, color=INK)
            else:
                ax.set_xlabel("α (heavier tails →)" if x == "alpha" else "β (skewness)", fontsize=7.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"{SENSORS[s]['name']}\nASR, hit windows (%), axis {lo}–{hi}%", fontsize=7, color=INK)
    order = LEGEND_BETAS + ([0.0] if 0.0 in BETAS else []) if other == "beta" else ALPHAS     # legend fills column by column
    sym = "β" if other == "beta" else "α"
    handles = [tuple(plt.Line2D([], [], **line_style(s, other, v)) for s in SENSORS) for v in order]
    labels = [f"{sym} = {v:g}".replace("-", "−") + (" (Gaussian)" if other == "alpha" and v == 2 else "") for v in order]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
               title=f"One line per {sym} (blue: accelerometer, orange: gyroscope)", title_fontsize=7,
               loc="outside lower center", ncol=(4 if 0.0 in BETAS else 3) if other == "beta" else 4, fontsize=7, frameon=False, columnspacing=1.6, handlelength=5)
    name = f"param_{x}_zoom_trees"
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300)
    plt.close(fig)


def beta_difference(d):
    """ASR(+|β|) - ASR(-|β|) in percentage points, per model, sensor, |β| and α < 2 (at α = 2 β has no effect).
    The difference is taken within each perturbation draw, so its 95% CI is that of the paired difference."""
    p = rp.per_draw(d[d["alpha"] < 2].assign(abs_beta=d["beta"].abs()), ["arch", "sensor", "abs_beta", "alpha", "beta"])
    b = p.index.get_level_values("beta")
    return rp.ci(p[b > 0].droplevel("beta") - p[b < 0].droplevel("beta"))


def beta_symmetry(d):
    """beta_difference against α: one panel per model, one line per |β| and sensor. 0 = symmetric in β."""
    t = beta_difference(d)
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 4.6), sharex=True, sharey=True)
    absb, alphas = [0.6, 0.8, 1.0], ALPHAS[1:]
    for ax, (_, a) in zip(axes.flat, MODELS):
        style(ax)
        ax.axhline(0, color=INK2, linewidth=0.8, zorder=1.8)
        for s in SENSORS:
            for i, b in enumerate(absb):
                y = t.loc[a, s, b].reindex(alphas)
                dodge = 0.035 * (i - 1)                       # keeps the whiskers of the three |β| apart
                whisker_line(ax, y.index - dodge, y, **line_style(s, "beta", b))
        ax.set_xlim(1.87, 0.38)
        ax.set_xticks([1.5, 1, 0.5])
        ax.set_title(NICE[a], fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("ASR(+|β|) − ASR(−|β|)\n(percentage points)", fontsize=7, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("α (heavier tails →)", fontsize=7.5, color=INK)
    handles = [tuple(plt.Line2D([], [], **line_style(s, "beta", b)) for s in SENSORS) for b in absb]
    fig.legend(handles, [f"|β| = {b:g}" for b in absb], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
               title="One line per |β| (blue: accelerometer, orange: gyroscope); above 0: positive β more harmful",
               title_fontsize=7, loc="outside lower center", ncol=3, fontsize=7, frameon=False, columnspacing=1.6,
               handlelength=5)
    fig.savefig(os.path.join(FIG, "param_beta_symmetry.pdf"))
    fig.savefig(os.path.join(FIG, "param_beta_symmetry.png"), dpi=300)
    plt.close(fig)


def main():
    global FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-beta0", action="store_true", help="leave out β = 0")
    ap.add_argument("--out-dir", default=FIG)
    args = ap.parse_args()
    FIG = args.out_dir
    if not args.no_beta0:
        BETAS.insert(3, 0.0)
    plt.rcParams["figure.constrained_layout.use"] = True
    os.makedirs(FIG, exist_ok=True)
    d = load()
    by_sensor(d)
    by_model_sensor(d, "alpha")
    by_model_sensor(d, "beta")
    acc_zoom(d, "alpha")
    acc_zoom(d, "beta")
    zoom_trees(d, "alpha")
    zoom_trees(d, "beta")
    by_model_sensor(d, "beta", zoom=(70, 100))
    beta_symmetry(d)
    print(f"-> {FIG}/param_*.pdf (+ .png)")


if __name__ == "__main__":
    main()
