"""
Effect of the VLM vs. the embedding model on retrieval quality.

Input everywhere: a grid with embedding models as rows, VLMs as columns and a
retrieval metric (e.g. nDCG@10) as values, such as `vlm_t2i` / `vlm_i2t`.

Analysis
    variance_decomposition   two-way additive ANOVA: eta^2, variance components,
                             F-tests and an approximate CI for the SD ratio

Plots (static matplotlib, paper-ready)
    plot_main_effects        marginal means of embeddings and VLMs on one y-scale
    plot_interaction         one line per embedding model across VLMs
    plot_variance_shares     stacked eta^2 bars, one per direction
    plot_residual_heatmap    interaction left after removing both main effects
    plot_task_space          every embedding x VLM pair as a point in T2I-I2T space,
                             with the cross-modal models for reference
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import f as f_dist

from latex_tables import clean_model_name, _latex_to_plain

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

# Categorical hues in fixed order (colorblind-validated set)
# SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
#           "#e87ba4", "#008300", "#6250d6", "#e34948"]

# SERIES = ["#2a78d6", "#eb6834", "#e87ba4", "#eda100",
#           "#1baf7a", "#008300", "#6250d6", "#e34948"]
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
YELLOW = "#eda100"
PINK = "#e87ba4"
DARK_GREEN = "#008300"
PURPLE = "#6250d6"
RED = "#e34948"

SERIES = [BLUE, DARK_GREEN, GREEN, YELLOW, PINK, ORANGE, PURPLE, RED]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]

EMB_COLOR = SERIES[0]          # blue  = embedding model
VLM_COLOR = SERIES[1]          # orange = VLM
INTERACTION_COLOR = "#9a9993"  # neutral gray = interaction / residual

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"

DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"]
)


def _style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _make_labeler(abbreviations=None, clean_names=True):
    abbreviations = abbreviations or {}

    def label(raw):
        name = clean_model_name(raw) if clean_names else str(raw)
        if raw in abbreviations:
            name = abbreviations[raw]
        elif name in abbreviations:
            name = abbreviations[name]
        return _latex_to_plain(name)
    return label


def _finish(fig, savepath, show):
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, bbox_inches="tight", dpi=200)
    if show:
        plt.show()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _anova_parts(table):
    Y = table.to_numpy(dtype=float)
    I, J = Y.shape
    m = Y.mean()
    r = Y.mean(axis=1, keepdims=True)
    c = Y.mean(axis=0, keepdims=True)
    resid = Y - r - c + m
    return Y, I, J, m, r, c, resid


def variance_decomposition(table, alpha=0.05):
    """
    Two-way additive ANOVA on an embedding (rows) x VLM (cols) grid.

    Returns
    -------
    pd.Series with
        eta2_*            share of total variance (descriptive, these models)
        sd_*              random-effects SDs in metric units
        sd_ratio_emb_over_vlm and its approximate (1-alpha) CI
        F_*, p_*          F-tests of each main effect against the residual
    """
    Y, I, J, m, r, c, resid = _anova_parts(table)

    ss_emb = J * ((r - m) ** 2).sum()
    ss_vlm = I * ((c - m) ** 2).sum()
    ss_res = (resid ** 2).sum()
    ss_tot = ss_emb + ss_vlm + ss_res

    df_emb, df_vlm, df_res = I - 1, J - 1, (I - 1) * (J - 1)
    ms_emb, ms_vlm, ms_res = ss_emb / df_emb, ss_vlm / df_vlm, ss_res / df_res

    var_emb = max(0.0, (ms_emb - ms_res) / J)
    var_vlm = max(0.0, (ms_vlm - ms_res) / I)

    F_emb, F_vlm = ms_emb / ms_res, ms_vlm / ms_res

    # Approximate CI for sd_emb / sd_vlm from MS_emb / MS_vlm ~ F(df_emb, df_vlm).
    # Exact when the residual is negligible relative to the main effects.
    R = ms_emb / ms_vlm
    ci_lo = R / f_dist.ppf(1 - alpha / 2, df_emb, df_vlm)
    ci_hi = R / f_dist.ppf(alpha / 2, df_emb, df_vlm)

    return pd.Series({
        "eta2_emb": ss_emb / ss_tot,
        "eta2_vlm": ss_vlm / ss_tot,
        "eta2_interaction": ss_res / ss_tot,
        "sd_emb": np.sqrt(var_emb),
        "sd_vlm": np.sqrt(var_vlm),
        "sd_interaction": np.sqrt(ms_res),
        "sd_ratio_emb_over_vlm": np.sqrt(var_emb / var_vlm) if var_vlm > 0 else np.inf,
        "sd_ratio_ci_low": np.sqrt(ci_lo),
        "sd_ratio_ci_high": np.sqrt(ci_hi),
        "F_emb": F_emb,
        "p_emb": f_dist.sf(F_emb, df_emb, df_res),
        "F_vlm": F_vlm,
        "p_vlm": f_dist.sf(F_vlm, df_vlm, df_res),
        "n_emb": I,
        "n_vlm": J,
    })


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_main_effects(
    table,
    metric="nDCG@10",
    abbreviations=None,
    clean_names=True,
    title=None,
    figsize=(11, 4.2),
    savepath=None,
    show=True,
):
    """
    Marginal mean of each embedding model (left) and each VLM (right), on the
    same y-scale. Stems start at the grand mean, so the spread of each panel is
    the size of that factor's effect; the band is +/- the random-effects SD.
    """
    label = _make_labeler(abbreviations, clean_names)
    stats = variance_decomposition(table)
    grand = table.to_numpy(dtype=float).mean()

    panels = [
        ("Embedding model", table.mean(axis=1), EMB_COLOR, stats["sd_emb"]),
        ("VLM", table.mean(axis=0), VLM_COLOR, stats["sd_vlm"]),
    ]
    widths = [len(p[1]) for p in panels]

    fig, axes = plt.subplots(
        1, 2, figsize=figsize, sharey=True,
        gridspec_kw={"width_ratios": widths},
    )

    for ax, (name, means, color, sd) in zip(axes, panels):
        means = means.sort_values(ascending=False)
        x = np.arange(len(means))

        ax.axhspan(grand - sd, grand + sd, color=color, alpha=0.10, linewidth=0)
        ax.axhline(grand, color=TEXT_2, linewidth=1, linestyle="--")
        ax.vlines(x, grand, means.values, color=color, linewidth=2)
        ax.scatter(x, means.values, s=60, color=color, zorder=3,
                   edgecolor=SURFACE, linewidth=1.5)

        ax.set_xticks(x)
        ax.set_xticklabels([label(i) for i in means.index], rotation=35, ha="right")
        ax.set_xlim(-0.6, len(means) - 0.4)
        ax.set_title(f"{name}   (σ = {sd:.3f})", color=TEXT, fontsize=11, loc="left")
        _style_axes(ax)

    axes[0].set_ylabel(f"Mean {metric}", color=TEXT)
    axes[1].annotate("grand mean", xy=(len(panels[1][1]) - 0.45, grand),
                     xytext=(0, 4), textcoords="offset points",
                     ha="right", fontsize=8, color=TEXT_2)

    if title:
        fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    _finish(fig, savepath, show)
    return fig


def plot_interaction(
    table,
    metric="nDCG@10",
    abbreviations=None,
    clean_names=True,
    title=None,
    figsize=(10, 5),
    ax=None,
    savepath=None,
    show=True,
):
    """
    One line per embedding model across the VLMs (sorted best -> worst).
    Near-parallel lines = little interaction: the two choices add up.
    """
    label = _make_labeler(abbreviations, clean_names)

    col_order = table.mean(axis=0).sort_values(ascending=False).index
    row_order = table.mean(axis=1).sort_values(ascending=False).index
    data = table.loc[row_order, col_order]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    x = np.arange(data.shape[1])
    for k, (emb, row) in enumerate(data.iterrows()):
        color = SERIES[k % len(SERIES)]
        ax.plot(x, row.values, color=color, linewidth=2,
                marker=MARKERS[k % len(MARKERS)], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=label(emb))

    ax.set_xticks(x)
    ax.set_xticklabels([label(c) for c in data.columns], rotation=35, ha="right")
    ax.set_xlim(-0.3, len(x) - 0.3)
    ax.set_ylabel(metric, color=TEXT)
    ax.set_xlabel("VLM (sorted by mean)", color=TEXT_2)
    ax.legend(title="Embedding model", fontsize=8, title_fontsize=9,
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style_axes(ax)

    if own_fig:
        _finish(fig, savepath, show)
    return fig


def plot_variance_shares(
    results,
    title=None,
    figsize=(8, 2.6),
    savepath=None,
    show=True,
):
    """
    Stacked horizontal bars of eta^2, one bar per direction.

    results: dict {"T2I": variance_decomposition(...), "I2T": ...}
             or a DataFrame with those Series as columns.
    """
    if isinstance(results, dict):
        results = pd.DataFrame(results)

    parts = [
        ("eta2_emb", "Embedding model", EMB_COLOR),
        ("eta2_vlm", "VLM", VLM_COLOR),
        ("eta2_interaction", "Interaction", INTERACTION_COLOR),
    ]
    names = list(results.columns)[::-1]          # first direction on top
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=figsize)
    left = np.zeros(len(names))
    for key, lab, color in parts:
        vals = results.loc[key, names].to_numpy(dtype=float)
        ax.barh(y, vals, left=left, height=0.55, color=color, label=lab,
                edgecolor=SURFACE, linewidth=2)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.06:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center",
                        color="white", fontsize=10, fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of variance (η²)", color=TEXT)
    ax.legend(ncol=3, frameon=False, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.38))
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style_axes(ax, grid_axis=None)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    _finish(fig, savepath, show)
    return fig


def plot_residual_heatmap(
    table,
    metric="nDCG@10",
    abbreviations=None,
    clean_names=True,
    title=None,
    figsize=(10, 6),
    fmt="+.3f",
    savepath=None,
    show=True,
):
    """
    What is left after removing both main effects: positive cells are pairings
    that work better than embedding + VLM alone predict, negative ones worse.
    """
    import seaborn as sns

    label = _make_labeler(abbreviations, clean_names)

    col_order = table.mean(axis=0).sort_values(ascending=False).index
    row_order = table.mean(axis=1).sort_values(ascending=False).index
    data = table.loc[row_order, col_order]
    *_, resid = _anova_parts(data)
    resid = pd.DataFrame(resid, index=[label(i) for i in data.index],
                         columns=[label(c) for c in data.columns])

    lim = np.abs(resid.to_numpy()).max()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(resid, annot=True, fmt=fmt, cmap=DIVERGING, center=0,
                vmin=-lim, vmax=lim, linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": f"Residual {metric}"}, ax=ax)
    ax.set_xlabel("VLM (sorted by mean)", color=TEXT_2)
    ax.set_ylabel("Embedding model (sorted by mean)", color=TEXT_2)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_title(title or f"Interaction residuals ({metric})",
                 color=TEXT, fontsize=11, loc="left")

    _finish(fig, savepath, show)
    return fig


def plot_task_space(
    vlm_t2i,
    vlm_i2t,
    crossmodal=None,
    metric="nDCG@10",
    color_by="both",
    abbreviations=None,
    clean_names=True,
    hulls=True,
    diagonal=False,
    equal_axes=False,
    inset="auto",
    inset_bounds=None,
    title=None,
    figsize=None,
    savepath=None,
    show=True,
):
    """
    Each embedding model x VLM pair as one point with T2I score on x and I2T
    score on y; cross-modal models are added as reference stars.

    The cross-modal and VLM-pipeline datasets differ, so their absolute scores
    are not directly comparable: read the plot for how models rank and move
    across the two tasks, not for gaps between the two families.

    Parameters
    ----------
    vlm_t2i, vlm_i2t : DataFrame
        Embedding model x VLM grids (rows = embedding models). Columns are
        matched across directions via clean_model_name, so 'T2I_COCO_captions_X'
        and 'I2T_inverted_COCO_captions_X' are the same VLM X.
    crossmodal : DataFrame, optional
        One row per cross-modal model with columns 'T2I' and 'I2T'
        (e.g. xm_comparison).
    color_by : "embedding", "vlm" or "both"
        "both" draws two side-by-side panels with the same points: coloured by
        embedding model (with hulls) and coloured by VLM.
    hulls : bool
        Shade the convex hull of each embedding model's points.
    diagonal : bool
        Draw the y = x line (only meaningful if the two scores are comparable).
    equal_axes : bool
        Use the same range and scale on x and y. If False (default), each axis
        is fitted to its own data.
    inset : "auto", True or False
        Add a zoomed inset on the VLM-pipeline points. "auto" adds it when the
        cross-modal models stretch the axes so much that the pipeline cloud
        covers less than 30% of either axis.
    inset_bounds : tuple, optional
        Inset position (x0, y0, width, height) in axes fractions. By default
        the first free corner is used (lower-right, upper-left, upper-right,
        lower-left), i.e. one that covers neither the zoomed region nor a
        cross-modal point.
    """
    from scipy.spatial import ConvexHull

    if color_by not in ("embedding", "vlm", "both"):
        raise ValueError('color_by must be "embedding", "vlm" or "both"')

    label = _make_labeler(abbreviations, clean_names)

    # --- long table: one row per (embedding, VLM) with both scores ---------
    def to_long(table, name):
        t = table.copy()
        t.columns = [clean_model_name(c) for c in t.columns]
        long = t.stack().rename(name).reset_index()
        long.columns = ["emb", "vlm", name]
        return long

    points = to_long(vlm_t2i, "t2i").merge(to_long(vlm_i2t, "i2t"),
                                           on=["emb", "vlm"], how="inner")
    if points.empty:
        raise ValueError("No (embedding, VLM) pairs shared by vlm_t2i and vlm_i2t")

    # Fixed colour order: groups sorted by their mean over both tasks (best first)
    points["avg"] = (points["t2i"] + points["i2t"]) / 2
    emb_order = points.groupby("emb")["avg"].mean().sort_values(ascending=False).index
    vlm_order = points.groupby("vlm")["avg"].mean().sort_values(ascending=False).index

    def limits(v, frac=0.06):
        lo, hi = v.min(), v.max()
        pad = (hi - lo) * frac or 0.01
        return lo - pad, hi + pad

    # Zoom region (pipeline points only) and full region (with cross-modal)
    px = limits(points["t2i"])
    py = limits(points["i2t"])
    if crossmodal is not None:
        fx = limits(pd.concat([points["t2i"], crossmodal["T2I"]]))
        fy = limits(pd.concat([points["i2t"], crossmodal["I2T"]]))
    else:
        fx, fy = px, py

    if equal_axes:
        px = py = (min(px[0], py[0]), max(px[1], py[1]))
        fx = fy = (min(fx[0], fy[0]), max(fx[1], fy[1]))

    if inset == "auto":
        inset = crossmodal is not None and (
            (px[1] - px[0]) < 0.3 * (fx[1] - fx[0])
            or (py[1] - py[0]) < 0.3 * (fy[1] - fy[0])
        )

    if inset and inset_bounds is None:
        size, m = 0.36, 0.08
        corners = [(1 - m - size, m), (m, 1 - m - size),
                   (1 - m - size, 1 - m - size), (m, m)]

        def fx_(v):
            return (v - fx[0]) / (fx[1] - fx[0])

        def fy_(v):
            return (v - fy[0]) / (fy[1] - fy[0])

        # regions to keep clear, in axes fractions (with a small margin)
        zoom_box = (fx_(px[0]) - 0.04, fy_(py[0]) - 0.04,
                    fx_(px[1]) + 0.04, fy_(py[1]) + 0.04)
        stars = ([] if crossmodal is None else
                 list(zip(fx_(crossmodal["T2I"]), fy_(crossmodal["I2T"]))))

        def free(x0, y0):
            x1, y1 = x0 + size, y0 + size
            zx0, zy0, zx1, zy1 = zoom_box
            if not (x1 < zx0 or x0 > zx1 or y1 < zy0 or y0 > zy1):
                return False
            return all(not (x0 - 0.05 <= sx <= x1 + 0.05 and y0 - 0.05 <= sy <= y1 + 0.05)
                       for sx, sy in stars)

        x0, y0 = next((c for c in corners if free(*c)), corners[0])
        inset_bounds = (x0, y0, size, size)

    def draw_points(ax, mode, size):
        key, order = ("emb", emb_order) if mode == "embedding" else ("vlm", vlm_order)
        for k, group in enumerate(order):
            xy = points.loc[points[key] == group, ["t2i", "i2t"]].to_numpy()
            color = SERIES[k % len(SERIES)]
            if hulls and mode == "embedding" and len(xy) >= 3:
                try:
                    hull = ConvexHull(xy)
                    ax.fill(xy[hull.vertices, 0], xy[hull.vertices, 1],
                            color=color, alpha=0.14, linewidth=0, zorder=1)
                except Exception:          # collinear points: skip the hull
                    pass
            ax.scatter(xy[:, 0], xy[:, 1], s=size, color=color,
                       marker=MARKERS[k % len(MARKERS)],
                       edgecolor=SURFACE, linewidth=0.8, zorder=3,
                       label=label(group))

    modes = ["embedding", "vlm"] if color_by == "both" else [color_by]
    if figsize is None:
        figsize = (14, 6.5) if len(modes) == 2 else (8.5, 6.5)
    fig, axes = plt.subplots(1, len(modes), figsize=figsize,
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]

    for ax, mode in zip(axes, modes):
        legend_title = "Embedding model" if mode == "embedding" else "VLM"

        if diagonal:
            d = (max(fx[0], fy[0]), min(fx[1], fy[1]))
            ax.plot(d, d, color=TEXT_2, linewidth=1, linestyle="--", zorder=1)

        draw_points(ax, mode, size=46)

        if crossmodal is not None:
            ax.scatter(crossmodal["T2I"], crossmodal["I2T"], s=170, marker="*",
                       color=TEXT, edgecolor=SURFACE, linewidth=1, zorder=4,
                       label="Cross-modal model")
            for name, row in crossmodal.iterrows():
                # labels of stars in the right part of the plot go to the left
                right = (row["T2I"] - fx[0]) / (fx[1] - fx[0]) > 0.6
                ax.annotate(label(name), xy=(row["T2I"], row["I2T"]),
                            xytext=(-7 if right else 7, 5),
                            textcoords="offset points",
                            ha="right" if right else "left",
                            fontsize=8.5, color=TEXT)

        ax.set_xlim(*fx)
        ax.set_ylim(*fy)
        if equal_axes:
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"T2I {metric}", color=TEXT)
        # ax.set_title(f"Coloured by {legend_title if mode == 'vlm' else legend_title.lower()}",
        #              color=TEXT, fontsize=11, loc="left")
        ax.legend(title=legend_title, fontsize=8, title_fontsize=9,
                  frameon=False, loc="lower right", )#bbox_to_anchor=(1.01, 1))
        _style_axes(ax, grid_axis="both")

        if inset:
            ins = ax.inset_axes(list(inset_bounds))
            if diagonal:
                d = (max(px[0], py[0]), min(px[1], py[1]))
                ins.plot(d, d, color=TEXT_2, linewidth=0.8, linestyle="--", zorder=1)
            draw_points(ins, mode, size=26)
            ins.set_xlim(*px)
            ins.set_ylim(*py)
            ins.set_facecolor(SURFACE)
            ins.tick_params(colors=TEXT_2, labelsize=7)
            for side in ins.spines.values():
                side.set_color(TEXT_2)
                side.set_linewidth(0.8)
            ins.grid(color=GRID, linewidth=0.6)
            ins.set_axisbelow(True)
            ins.set_title("VLM pipeline (zoom)", fontsize=8, color=TEXT_2, loc="left")
            ax.indicate_inset_zoom(ins, edgecolor=TEXT_2, alpha=0.8)

    axes[0].set_ylabel(f"I2T {metric}", color=TEXT)

    if title:
        fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    _finish(fig, savepath, show)
    return fig
