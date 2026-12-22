"""
Preference analyses for the caption-ranking study.

Sections
    1. Human preferences: overall, per user, per image
    2. Caption length effect
    3. Embedding models vs humans

All functions take "long" DataFrames built with data_quality.make_long:

    from data_quality import load_rankings, make_long
    from preference_analysis import *

    long     = make_long(df, "human")
    emb_long = make_long(model_df, "embedding")   # username = embedding model name

Every plotting function takes `save=None`. Pass a path prefix without extension
(e.g. "figures/user_preferences") to also save the figure(s) as PNG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import (binomtest, chi2_contingency, friedmanchisquare,
                         kendalltau, mannwhitneyu, spearmanr)
from statsmodels.discrete.conditional_models import ConditionalLogit

try:  # works both as a package (caption_analysis_scripts.preference_analysis) and as a plain module
    from .data_quality import finish_figure, make_long, rotate_xticks  # noqa: F401
except ImportError:
    from data_quality import finish_figure, make_long, rotate_xticks  # noqa: F401

HUMAN_RANKER = "Mean human ranker"

# Raw model identifier -> paper label (all other embedders keep their raw name)
RANKER_NAMES = {
    "models/gemini-embedding-2":            "GeminiEmb2",
    "jinaai/jina-embeddings-v5-omni-small": "Jinav5",
    "ViT-L-14/laion2b_s32b_b82k":           "ViT-L/14",
    'jinaai/jina-embeddings-v4':            "Jinav4",
}


CAPTION_AXIS = "Caption source"
RANKER_AXIS = "Ranker"#"Ranker (human or embedding model)"


def _norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def ranker_label(name):
    """Paper label for a ranker; unknown names are returned unchanged."""
    return RANKER_NAMES.get(name, name)



def as_long(df, source="human"):
    if "rank" in df.columns and "model" in df.columns:
        out = df
    elif "user_order" in df.columns:
        out = make_long(df, source)
    else:
        raise ValueError("expected a rankings DataFrame (with 'user_order') or a long table from make_long")
    if source == "embedding" and "username" in out.columns:
        out = out.assign(username=out["username"].map(ranker_label))
    return out

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def heatmap(ax, mat, title, cmap, fmt, vmin=None, vmax=None, marks=None, colorbar=True,
            xlabel=None, ylabel=None):
    """Annotated heatmap of a DataFrame. `marks` (same shape, bool) adds a '*'."""
    im = ax.imshow(mat.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=0, ha="center")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if pd.notna(v):
                s = format(v, fmt)
                if marks is not None and bool(marks.iat[i, j]):
                    s += "*"
                ax.text(j, i, s, ha="center", va="center", fontsize=8)
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontweight="bold")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046)


def n_candidates(long):
    return long["model"].nunique()


def _within_round(l, feat):
    """Adds len_rank (1 = longest caption of the round) and returns the mean
    within-round Spearman between len_rank and rank (positive = longer preferred)."""
    l = l.assign(len_rank=l.groupby("id")[feat].rank(ascending=False, method="average"))
    rhos = [
        spearmanr(g["len_rank"], g["rank"])[0]
        for _, g in l.groupby("id")
        if g["len_rank"].nunique() > 1
    ]
    return l, (float(np.nanmean(rhos)) if rhos else np.nan)


# ===========================================================================
# 1. Human preferences
# ===========================================================================
def overall_scores(long):
    """Mean rank and win rate per caption model.

    Returns (overall, user_balanced): the first weights every submission
    equally, the second every user equally.
    """
    long = as_long(long, "human")
    overall = (long.groupby("model")
                   .agg(mean_rank=("rank", "mean"), win_rate=("win", "mean"), n=("rank", "size"))
                   .sort_values("mean_rank"))
    balanced = (long.groupby(["username", "model"])[["rank", "win"]].mean()
                    .groupby("model").mean()
                    .rename(columns={"rank": "mean_rank", "win": "win_rate"})
                    .sort_values("mean_rank"))
    return overall, balanced


def model_preferences(long, plot=True, alpha=0.05, save=None):
    """Per user x caption model: mean rank, win rate, and win rate vs all other
    users (leave-one-out) with a binomial test. Per user: chi-square test of
    whether their 1st places are distributed differently from the other users'.

    Returns (stats, distinct).
    """
    long = as_long(long, "human")
    stats = (long.groupby(["username", "model"])
                 .agg(n=("rank", "size"), rank_sum=("rank", "sum"), wins=("win", "sum"))
                 .reset_index())
    stats["mean_rank"] = stats["rank_sum"] / stats["n"]
    stats["win_rate"] = stats["wins"] / stats["n"]

    tot = stats.groupby("model")[["n", "rank_sum", "wins"]].transform("sum")
    others_n = tot["n"] - stats["n"]
    stats["others_win_rate"] = (tot["wins"] - stats["wins"]) / others_n
    stats["others_mean_rank"] = (tot["rank_sum"] - stats["rank_sum"]) / others_n
    stats["win_rate_diff"] = stats["win_rate"] - stats["others_win_rate"]
    stats["mean_rank_diff"] = stats["mean_rank"] - stats["others_mean_rank"]

    def _pval(r):
        p0 = r["others_win_rate"]
        if pd.isna(p0):
            return np.nan
        p0 = min(max(p0, 1e-6), 1 - 1e-6)
        return binomtest(int(r["wins"]), int(r["n"]), p0).pvalue

    stats["win_pval"] = stats.apply(_pval, axis=1)

    wins_tab = stats.pivot(index="username", columns="model", values="wins").fillna(0)
    total_wins = wins_tab.sum()
    rows = []
    for user, w in wins_tab.iterrows():
        table = np.vstack([w.values, (total_wins - w).values])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
            chi2, p = np.nan, np.nan
        else:
            chi2, p, _, _ = chi2_contingency(table)
        n_rounds = w.sum()
        rows.append({"username": user, "n_rounds": int(n_rounds), "favourite": w.idxmax(),
                     "fav_win_rate": w.max() / n_rounds, "chi2": chi2, "pval": p})
    distinct = pd.DataFrame(rows).set_index("username").sort_values("pval")

    if plot:
        order = distinct.index
        piv = lambda col: stats.pivot(index="username", columns="model", values=col).loc[order]
        diff = piv("win_rate_diff")
        m = np.nanmax(np.abs(diff.values)) or 1

        fig, axes = plt.subplots(1, 3, figsize=(20, max(4, 0.45 * len(order))))

        heatmap(axes[0], piv("mean_rank"), "Mean rank (1 = best)", "RdYlGn_r", ".2f", 1, n_candidates(long),
                xlabel=CAPTION_AXIS, ylabel="Ranker: human annotator")
        heatmap(axes[1], piv("win_rate"), "Win rate (ranked 1st)", "Greens", ".0%", 0, 1,
                xlabel=CAPTION_AXIS)
        heatmap(axes[2], diff, f"Win rate vs other users (* p<{alpha})", "RdBu", "+.0%",
                -m, m, marks=piv("win_pval") < alpha, xlabel=CAPTION_AXIS)
        axes[0].set_yticklabels([f"{u} (n={distinct.loc[u, 'n_rounds']})" for u in order])
        for ax in axes[1:]:
            ax.set_yticklabels([])
        fig.suptitle("Caption model preferences per user (sorted by taste distinctiveness)")
        plt.tight_layout()
        finish_figure(fig, save)

    return stats, distinct


def user_preference_shares(long):
    """Preference share per user and caption model: rank points (k - rank),
    averaged and normalised so each user's shares sum to 1.

    Returns (shares, n) where n = number of rankings per user.
    """
    long = as_long(long, "human")
    k = n_candidates(long)
    points = (k - long["rank"]) / (k * (k - 1) / 2)
    shares = long.assign(points=points).groupby(["username", "model"])["points"].mean().unstack()
    n = long.groupby("username")["id"].nunique()
    return shares, n


def plot_preference_bars(shares, n, save=None):
    """100% stacked horizontal bar per user, grouped by favourite model."""
    fav = shares.idxmax(axis=1)
    order = (shares.assign(fav=fav, strength=shares.max(axis=1))
                   .sort_values(["fav", "strength"], ascending=[True, False]).index)
    s = shares.loc[order]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(s))))
    left = np.zeros(len(s))
    for m in s.columns:
        ax.barh(range(len(s)), s[m], left=left, label=m)
        for i, (l, v) in enumerate(zip(left, s[m])):
            if v >= 0.08:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white")
        left += s[m].values
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f"{u} (n={n[u]})" for u in s.index])
    ax.invert_yaxis()
    ax.axvline(1 / s.shape[1], color="black", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Preference share (rank points)")
    ax.set_title("User preference profiles (grouped by favourite model)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    finish_figure(fig, save)


def plot_user_radars(shares, n, ncols=5, show_average=True, save=None):
    """One radar chart per user (FIFA-card style), common scale."""
    models = list(shares.columns)
    k = len(models)
    angles = np.linspace(0, 2 * np.pi, k, endpoint=False).tolist()
    angles += angles[:1]
    colors = dict(zip(models, plt.cm.tab10.colors))
    rmax = np.ceil(shares.values.max() * 10) / 10
    fav = shares.idxmax(axis=1)
    avg = shares.mean().tolist()
    avg += avg[:1]

    users = fav.sort_values().index
    nrows = int(np.ceil(len(users) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows),
                             subplot_kw=dict(polar=True), squeeze=False)
    for ax, u in zip(axes.flat, users):
        vals = shares.loc[u].tolist()
        vals += vals[:1]
        c = colors[fav[u]]
        ax.plot(angles, [1 / k] * (k + 1), color="gray", ls="--", lw=0.8)
        if show_average:
            ax.plot(angles, avg, color="black", lw=0.8, alpha=0.5)
        ax.plot(angles, vals, color=c, lw=2)
        ax.fill(angles, vals, color=c, alpha=0.3)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(models, fontsize=7)
        ax.set_ylim(0, rmax)
        ax.set_yticks(np.arange(0.1, rmax + 0.01, 0.1))
        ax.set_yticklabels([])
        ax.set_title(f"{u}\n(n={n[u]})", fontsize=9, pad=12)
    for ax in axes.flat[len(users):]:
        ax.set_visible(False)
    fig.suptitle("User preference profiles per captioning model\n"
                 "(dashed = no preference, black line = average user)", fontsize=12)
    plt.tight_layout()
    finish_figure(fig, save)


def plot_radar_overlay(shares, rows=None, title="Preference comparison", save=None):
    """Several profiles (users, embedding models, averages) on one radar."""
    rows = list(shares.index) if rows is None else rows
    models = list(shares.columns)
    angles = np.linspace(0, 2 * np.pi, len(models), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, [1 / len(models)] * len(angles), color="gray", ls="--", lw=0.8, label="no preference")
    for r in rows:
        vals = shares.loc[r].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, lw=2, label=r)
        ax.fill(angles, vals, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(models)
    ax.set_yticklabels([])
    ax.legend(bbox_to_anchor=(1.1, 1.05), fontsize=8)
    ax.set_title(title)
    finish_figure(fig, save)


def plot_tetrahedron_interactive(shares, n, html_path=None):
    """Interactive 3D tetrahedron (corner = caption model). Requires plotly.

    Saves to `html_path` when given; returns the plotly figure.
    """
    import plotly.graph_objects as go

    models = list(shares.columns)
    if len(models) != 4:
        raise ValueError("the tetrahedron view needs exactly 4 caption models")
    V = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    P = shares.values @ V
    fav = shares.idxmax(axis=1)

    fig = go.Figure()
    for i in range(4):
        for j in range(i + 1, 4):
            fig.add_trace(go.Scatter3d(x=V[[i, j], 0], y=V[[i, j], 1], z=V[[i, j], 2], mode="lines",
                                       line=dict(color="lightgray", width=3),
                                       showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=V[:, 0] * 1.1, y=V[:, 1] * 1.1, z=V[:, 2] * 1.1, mode="text",
                               text=models, textfont=dict(size=14), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers",
                               marker=dict(symbol="x", size=5, color="black"), name="no preference"))
    for m in models:
        mask = (fav == m).values
        if not mask.any():
            continue
        users = shares.index[mask]
        hover = [f"<b>{u}</b><br>rounds: {n[u]}<br>"
                 + "<br>".join(f"{mm}: {shares.loc[u, mm]:.0%}" for mm in models) for u in users]
        fig.add_trace(go.Scatter3d(x=P[mask, 0], y=P[mask, 1], z=P[mask, 2], mode="markers",
                                   marker=dict(size=4 + 1.5 * np.sqrt(n[users].values),
                                               line=dict(width=1, color="black")),
                                   name=f"favours {m}", text=hover, hoverinfo="text"))
    fig.update_layout(title="Users in model-preference space (corner = model, hover for details)",
                      scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                 aspectmode="cube"),
                      height=700)
    if html_path:
        fig.write_html(html_path, include_plotlyjs=True)
    return fig


def model_performance_per_anchor(long, plot=True, alpha=0.05, save=None):
    """Per image x caption model: mean rank, win rate, and deviation from the
    model's overall mean rank (Mann-Whitney, this image vs other images).
    Per image: Friedman test and Kendall's W (agreement between users).

    Returns (stats, per_anchor).
    """
    long = as_long(long, "human")
    stats = (long.groupby(["anchor_id", "model"])
                 .agg(n=("rank", "size"), mean_rank=("rank", "mean"), win_rate=("win", "mean"))
                 .reset_index())
    overall = long.groupby("model")["rank"].mean()
    stats["overall_mean_rank"] = stats["model"].map(overall)
    stats["rank_dev"] = stats["mean_rank"] - stats["overall_mean_rank"]

    def _dev_pval(r):
        same_model = long["model"] == r["model"]
        here = long.loc[same_model & (long["anchor_id"] == r["anchor_id"]), "rank"]
        rest = long.loc[same_model & (long["anchor_id"] != r["anchor_id"]), "rank"]
        if len(here) < 2 or len(rest) < 2:
            return np.nan
        return mannwhitneyu(here, rest, alternative="two-sided").pvalue

    stats["dev_pval"] = stats.apply(_dev_pval, axis=1)

    rows = []
    for anchor, g in long.groupby("anchor_id"):
        mat = g.pivot(index="id", columns="model", values="rank").dropna()
        n, k = mat.shape
        if n >= 2 and k >= 3:
            chi2, p = friedmanchisquare(*[mat[c] for c in mat.columns])
            W = chi2 / (n * (k - 1))
        else:
            p, W = np.nan, np.nan
        means = mat.mean()
        rows.append({"anchor_id": anchor, "n_rankings": n, "best_model": means.idxmin(),
                     "best_mean_rank": means.min(), "kendall_W": W, "friedman_pval": p})
    per_anchor = pd.DataFrame(rows).set_index("anchor_id").sort_values("kendall_W", ascending=False)

    if plot:
        order = per_anchor.index
        piv = lambda col: stats.pivot(index="anchor_id", columns="model", values=col).loc[order]
        dev = piv("rank_dev")
        m = np.nanmax(np.abs(dev.values)) or 1

        fig, axes = plt.subplots(1, 3, figsize=(20, max(5, 0.45 * len(order))))
        heatmap(axes[0], piv("mean_rank"), "Mean rank (1 = best)", "RdYlGn_r", ".2f", 1, n_candidates(long))
        heatmap(axes[1], piv("win_rate"), "Win rate (ranked 1st)", "Greens", ".0%", 0, 1)
        heatmap(axes[2], dev, f"Rank vs model's overall mean (* p<{alpha})", "RdBu_r", "+.2f",
                -m, m, marks=piv("dev_pval") < alpha)
        axes[0].set_yticklabels([f"{a} (n={per_anchor.loc[a, 'n_rankings']}, "
                                 f"W={per_anchor.loc[a, 'kendall_W']:.2f})" for a in order])
        for ax in axes[1:]:
            ax.set_yticklabels([])
        fig.suptitle("Caption model performance per image (sorted by user agreement, Kendall's W)")
        plt.tight_layout()
        finish_figure(fig, save)

    return stats, per_anchor


# ===========================================================================
# 2. Caption length effect
# ===========================================================================
def length_vs_rank(long, features=("n_words", "n_chars"), plot=True, save=None):
    """Correlation between caption length and rank: overall (confounded with
    caption model), within each round, and within each caption model.

    Sign convention: rho_overall / rho_within_<model> negative = longer preferred;
    mean_rho_within_round positive = longer preferred. Chance for
    longest_caption_win_rate = 1 / number of candidates.
    """
    long = as_long(long, "human")
    results = {}
    rng = np.random.default_rng(0)
    for feat in features:
        rho_all, p_all = spearmanr(long[feat], long["rank"])
        l, rho_round = _within_round(long, feat)
        longest_won = l.loc[l["len_rank"] == 1, "win"].mean()
        per_model = {m: spearmanr(g[feat], g["rank"]) for m, g in long.groupby("model")}

        res = {"rho_overall": rho_all, "p_overall": p_all,
               "mean_rho_within_round": rho_round, "longest_caption_win_rate": longest_won}
        for m, r in per_model.items():
            res[f"rho_within_{m}"] = r[0]
            res[f"p_within_{m}"] = r[1]
        results[feat] = res

        if plot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
            for m, g in long.groupby("model"):
                ax1.scatter(g[feat], g["rank"] + rng.uniform(-0.2, 0.2, len(g)), s=12, alpha=0.4, label=m)
            means = long.groupby("rank")[feat].mean()
            ax1.plot(means.values, means.index, "k-o", lw=2, label="mean length")
            ax1.invert_yaxis()
            ax1.set_yticks(sorted(long["rank"].unique()))
            ax1.set_xlabel(feat)
            ax1.set_ylabel("Rank (1 = best)")
            ax1.set_title(f"{feat} vs rank (Spearman ρ = {rho_all:.2f})")
            ax1.legend(fontsize=7)

            ranks = sorted(long["rank"].unique())
            ax2.boxplot([long.loc[long["rank"] == r, feat] for r in ranks])
            ax2.set_xticklabels([f"rank {r}" for r in ranks])
            ax2.set_ylabel(feat)
            ax2.set_title(f"{feat} by rank (longest wins {longest_won:.0%}, "
                          f"chance {1 / n_candidates(long):.0%})")
            plt.tight_layout()
            finish_figure(fig, save, f"_{feat}")

    return pd.DataFrame(results)


def add_predictors(long, reference="human", feat="n_chars", emb_long=None):
    """Adds log2_len, caption-model dummies m_<model> (minus `reference`) and,
    if emb_long is given, one emb_<embedder> column with that embedder's rank."""
    long = as_long(long, "human")
    emb_long = None if emb_long is None else as_long(emb_long, "embedding")
    d = long.copy()
    d["log2_len"] = np.log2(d[feat])
    dummies = pd.get_dummies(d["model"], prefix="m", dtype=float).drop(columns=f"m_{reference}")
    d = pd.concat([d, dummies], axis=1)
    if emb_long is not None:
        emb_wide = (emb_long.pivot_table(index=["anchor_id", "model"], columns="username", values="rank")
                            .add_prefix("emb_"))
        d = d.merge(emb_wide, left_on=["anchor_id", "model"], right_index=True, how="left")
    return d


def model_columns(d):
    return [c for c in d.columns if c.startswith("m_")]


def explode_rankings(d):
    """Each ranking -> sequential choices: best of k, best of remaining k-1, ..."""
    k = d["rank"].max()
    stages = []
    for s in range(1, k):
        g = d[d["rank"] >= s].copy()
        g["chosen"] = (g["rank"] == s).astype(int)
        g["group"] = g["id"].astype(str) + f"_{s}"
        stages.append(g)
    return pd.concat(stages, ignore_index=True)


def fit_clogit(data, cols):
    """Conditional logit on exploded data. Returns (result, table, AIC)."""
    res = ConditionalLogit(data["chosen"], data[cols].astype(float), groups=data["group"]).fit()
    ci = res.conf_int()
    table = pd.DataFrame({
        "coef": res.params,
        "odds_ratio": np.exp(res.params),
        "OR_low": np.exp(ci[0]),
        "OR_high": np.exp(ci[1]),
        "p": res.pvalues,
    })
    return res, table, 2 * len(cols) - 2 * res.llf


def model_vs_length(long, reference="human", feat="n_chars", winner_only=False):
    """Rank-ordered logit: caption model only, length only, model + length.

    Returns (comparison, full_table, fits). Lower AIC = better.
    log2_len odds ratio = effect of doubling caption length.
    """
    long = as_long(long, "human")
    d = add_predictors(long, reference, feat)
    data = explode_rankings(d)
    if winner_only:
        data = data[data["group"].str.endswith("_1")]

    specs = {
        "model only": model_columns(d),
        "length only": ["log2_len"],
        "model + length": model_columns(d) + ["log2_len"],
    }
    fits = {name: fit_clogit(data, cols) for name, cols in specs.items()}
    comparison = pd.DataFrame({
        name: {"log_lik": r.llf, "AIC": aic, "n_params": len(specs[name])}
        for name, (r, _, aic) in fits.items()
    }).T
    return comparison, fits["model + length"][1], fits


def plot_odds_ratios(table, title="Model + length (rank-ordered logit)", save=None):
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(t) + 1.5))
    y = range(len(t))
    ax.errorbar(t["odds_ratio"], y,
                xerr=[t["odds_ratio"] - t["OR_low"], t["OR_high"] - t["odds_ratio"]],
                fmt="o", color="black", capsize=4)
    ax.axvline(1, color="red", ls="--")
    ax.set_xscale("log")
    ax.set_yticks(list(y))
    ax.set_yticklabels([i.replace("m_", "model: ").replace("log2_len", "length ×2")
                        .replace("emb_score", "embedder rank step") for i in t.index])
    ax.set_xlabel("Odds ratio of being preferred (log scale)")
    ax.set_title(title)
    plt.tight_layout()
    finish_figure(fig, save)


def bootstrap_by_cluster(d, cols, cluster="anchor_id", n_boot=500, seed=0):
    """Cluster bootstrap of the rank-ordered logit.

    d: output of add_predictors (must contain `cols`). Resamples whole images
    (cluster="anchor_id") or users (cluster="username").
    """
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in d.groupby(cluster)}
    keys = list(groups)
    coefs = []
    for _ in range(n_boot):
        parts = []
        for i, c in enumerate(rng.choice(keys, size=len(keys), replace=True)):
            g = groups[c].copy()
            g["id"] = g["id"].astype(str) + f"_b{i}"
            parts.append(g)
        data = explode_rankings(pd.concat(parts, ignore_index=True))
        try:
            res = ConditionalLogit(data["chosen"], data[cols].astype(float), groups=data["group"]).fit()
            coefs.append(res.params)
        except Exception:
            continue

    ors = np.exp(pd.DataFrame(coefs))
    return pd.DataFrame({
        "OR_median": ors.median(),
        "OR_2.5%": ors.quantile(0.025),
        "OR_97.5%": ors.quantile(0.975),
        "share_OR>1": (ors > 1).mean(),
        "n_ok": len(ors),
    })


def leave_one_image_out(long, reference="human", feat="n_chars"):
    """Refit model + length dropping one image at a time. Odds ratios per dropped image."""
    long = as_long(long, "human")
    rows = {}
    for a in long["anchor_id"].unique():
        _, table, _ = model_vs_length(long[long["anchor_id"] != a], reference, feat)
        rows[a] = table["odds_ratio"]
    return pd.DataFrame(rows).T.sort_values("log2_len")


# ===========================================================================
# 3. Embedding models vs humans
# ===========================================================================
def overall_profiles(long, emb_long, plot=True, save=None):
    """Mean rank and win rate per caption model: humans (pooled) and each embedder."""
    long = as_long(long, "human")
    emb_long = as_long(emb_long, "embedding")
    def prof(l):
        return l.groupby("model").agg(mean_rank=("rank", "mean"), win_rate=("win", "mean"))

    profiles = {HUMAN_RANKER: prof(long)}
    for e in sorted(emb_long["username"].unique()):
        profiles[e] = prof(emb_long[emb_long["username"] == e])
    mean_rank_tab = pd.DataFrame({k: v["mean_rank"] for k, v in profiles.items()}).T
    win_tab = pd.DataFrame({k: v["win_rate"] for k, v in profiles.items()}).T

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 0.5 * len(mean_rank_tab) + 2))
        heatmap(axes[0], mean_rank_tab, "Mean rank of each caption source (1 = best)",
                "RdYlGn_r", ".2f", 1, n_candidates(long),
                xlabel=CAPTION_AXIS, ylabel=RANKER_AXIS)
        heatmap(axes[1], win_tab, "Win rate of each caption source", "Greens", ".0%", 0, 1,
                xlabel=CAPTION_AXIS)
        axes[1].set_yticklabels([])
        plt.tight_layout()
        finish_figure(fig, save)

    return mean_rank_tab, win_tab


def _as_dict(g):
    return dict(zip(g["model"], g["rank"]))


def _top(r):
    return min(r, key=r.get)


def _compare(r, human_list, exclude_id=None):
    """Agreement of ranking r with the human rankings of one image:
    (mean tau with individuals, top-1 agreement with individuals,
     tau with consensus, top-1 equals consensus winner)."""
    others = [d for i, d in human_list if i != exclude_id]
    if not others:
        return (np.nan,) * 4
    taus, tops = [], []
    for d in others:
        ms = list(d)
        taus.append(kendalltau([r[m] for m in ms], [d[m] for m in ms])[0])
        tops.append(_top(d) == _top(r))
    cons = pd.DataFrame(others).mean()
    tau_cons = kendalltau([r[m] for m in cons.index], cons.values)[0]
    return np.nanmean(taus), np.mean(tops), tau_cons, float(cons.idxmin() == _top(r))


def _boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def agreement_with_humans(long, emb_long, n_boot=2000, seed=0):
    """Per image, compare each ranker with the human rankings of that image.

    Rankers: each embedding model, a length baseline (longest caption first),
    and humans leave-one-out (each human vs the other humans = ceiling).

    Returns (agree, summary): per-image values and image-bootstrap means/CIs.
    """
    long = as_long(long, "human")
    emb_long = as_long(emb_long, "embedding")
    human_by_anchor = {
        a: [(i, _as_dict(g)) for i, g in ga.groupby("id")]
        for a, ga in long.groupby("anchor_id")
    }
    embedders = sorted(emb_long["username"].unique())

    rows = []
    for a, hl in human_by_anchor.items():
        for e in embedders:
            g = emb_long[(emb_long["username"] == e) & (emb_long["anchor_id"] == a)]
            if not g.empty:
                rows.append((a, e, "embedding", *_compare(_as_dict(g), hl)))

        lens = long[long["anchor_id"] == a].drop_duplicates("model").set_index("model")["n_chars"]
        rows.append((a, "length baseline", "baseline",
                     *_compare(lens.rank(ascending=False).to_dict(), hl)))

        if len(hl) >= 2:
            h = np.array([_compare(d, hl, exclude_id=i) for i, d in hl], dtype=float)
            rows.append((a, "humans (LOO)", "human", *np.nanmean(h, axis=0)))

    cols = ["tau_mean", "top1_mean", "tau_consensus", "top1_consensus"]
    agree = pd.DataFrame(rows, columns=["anchor_id", "ranker", "kind"] + cols)

    summ = []
    for (r, kind), g in agree.groupby(["ranker", "kind"]):
        row = {"ranker": r, "kind": kind, "n_images": len(g)}
        for col in cols:
            lo, hi = _boot_ci(g[col], n_boot, seed)
            row[col], row[col + "_lo"], row[col + "_hi"] = g[col].mean(), lo, hi
        summ.append(row)
    summary = pd.DataFrame(summ).set_index("ranker").sort_values("tau_mean", ascending=False)
    return agree, summary


def plot_agreement(summary, k, save=None):
    """Bars of mean Kendall tau and top-1 agreement with humans, with bootstrap CIs."""
    colors = {"human": "gray", "baseline": "darkorange", "embedding": "steelblue"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(summary) + 2))
    for ax, col, chance, title in [
        (axes[0], "tau_mean", 0, "Kendall τ with individual human rankings"),
        (axes[1], "top1_mean", 1 / k, "Top-1 agreement with individual humans"),
    ]:
        s = summary.sort_values(col)
        y = range(len(s))
        ax.barh(y, s[col], xerr=[s[col] - s[col + "_lo"], s[col + "_hi"] - s[col]],
                color=[colors[c] for c in s["kind"]], capsize=3)
        ax.axvline(chance, color="red", ls="--", lw=1, label="chance")
        ax.set_yticks(list(y))
        ax.set_yticklabels(s.index)
        ax.set_title(title + "\n(error bars: image bootstrap 95% CI)")
        ax.legend()
    plt.tight_layout()
    finish_figure(fig, save)


def plot_agreement_per_image(agree, save=None):
    """Heatmap image x ranker of mean Kendall tau with human rankings."""
    tau_img = agree.pivot(index="anchor_id", columns="ranker", values="tau_mean")
    fixed = [c for c in ["humans (LOO)", "length baseline"] if c in tau_img.columns]
    cols = fixed + sorted(c for c in tau_img.columns if c not in fixed)
    tau_img = tau_img[cols]
    if "humans (LOO)" in tau_img.columns:
        tau_img = tau_img.sort_values("humans (LOO)", ascending=False)

    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 4, 0.45 * len(tau_img) + 2))
    heatmap(ax, tau_img, "Mean Kendall τ with human rankings per image\n"
                     "(top rows = images where humans agree most)", "RdBu", "+.2f", -1, 1,
        xlabel=RANKER_AXIS, ylabel="Image")
    plt.tight_layout()
    finish_figure(fig, save)
    return tau_img


def length_bias(l, feat="n_chars"):
    """Within-round length preference of one ranker (or pooled rankers)."""
    l, rho = _within_round(l, feat)
    return pd.Series({"rho_within_round": rho,
                      "longest_win_rate": l.loc[l["len_rank"] == 1, "win"].mean()})


def length_bias_table(long, emb_long, feat="n_chars", plot=True, save=None):
    """Length bias of humans (pooled) and of each embedding model.
    Positive rho = prefers the longer captions of a round."""
    long = as_long(long, "human")
    emb_long = as_long(emb_long, "embedding")
    lb = {"HUMANS": length_bias(long, feat)}
    for e in sorted(emb_long["username"].unique()):
        lb[e] = length_bias(emb_long[emb_long["username"] == e], feat)
    tab = pd.DataFrame(lb).T.sort_values("rho_within_round", ascending=False)

    if plot:
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(tab) + 1.5))
        t = tab.iloc[::-1]
        ax.barh(t.index, t["rho_within_round"],
                color=["gray" if i == "HUMANS" else "steelblue" for i in t.index])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Within-round ρ (positive = prefers longer captions)")
        ax.set_title("Length bias: humans vs embedding models")
        plt.tight_layout()
        finish_figure(fig, save)

    return tab


def embedding_beyond_length(long, emb_long, feat="n_chars", n_boot=0, seed=0):
    """Does each embedder's ranking predict human choices beyond caption length?

    Rank-ordered logit on human rankings with log2_len and emb_score
    (k-1 = embedder's top pick, 0 = its last). dAIC_vs_length_only > ~10 means
    the embedder adds clear information beyond length. With n_boot > 0 also
    adds an image-bootstrap CI for OR_emb_given_len.
    """
    long = as_long(long, "human")
    emb_long = as_long(emb_long, "embedding")
    k = n_candidates(long)
    d = add_predictors(long, feat=feat, emb_long=emb_long)
    rows = []
    for e in sorted(emb_long["username"].unique()):
        sub = d.assign(emb_score=k - d[f"emb_{e}"]).dropna(subset=["emb_score"])
        data = explode_rankings(sub)
        _, t_emb, aic_emb = fit_clogit(data, ["emb_score"])
        _, _, aic_len = fit_clogit(data, ["log2_len"])
        _, t_both, aic_both = fit_clogit(data, ["log2_len", "emb_score"])
        row = {
            "embedder": e,
            "OR_emb_alone": t_emb.loc["emb_score", "odds_ratio"],
            "OR_emb_given_len": t_both.loc["emb_score", "odds_ratio"],
            "p_emb_given_len": t_both.loc["emb_score", "p"],
            "OR_len_given_emb": t_both.loc["log2_len", "odds_ratio"],
            "AIC_emb_only": aic_emb,
            "AIC_len_only": aic_len,
            "AIC_len_plus_emb": aic_both,
            "dAIC_vs_length_only": aic_len - aic_both,
        }
        if n_boot:
            b = bootstrap_by_cluster(sub, ["log2_len", "emb_score"], "anchor_id", n_boot, seed)
            row["OR_emb_given_len_boot_lo"] = b.loc["emb_score", "OR_2.5%"]
            row["OR_emb_given_len_boot_hi"] = b.loc["emb_score", "OR_97.5%"]
            row["share_OR_emb>1"] = b.loc["emb_score", "share_OR>1"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("embedder").sort_values("dAIC_vs_length_only", ascending=False)


def embedding_vs_human_radar(long, emb_long, save=None):
    """Preference profile of each embedder next to the average human (user-balanced)."""
    long = as_long(long, "human")
    emb_long = as_long(emb_long, "embedding")
    h_shares, _ = user_preference_shares(long)
    e_shares, _ = user_preference_shares(emb_long)
    combined = pd.concat([e_shares, h_shares.mean().to_frame("HUMANS (avg)").T])[h_shares.columns]
    plot_radar_overlay(combined, title="Embedding models vs average human", save=save)
    return combined

##########################################3
##########################################3
##########################################3
##########################################3
##########################################3

def inter_human_agreement(long, n_boot=2000, seed=0):
    """Inter-annotator agreement per image and a noise ceiling for Kendall's tau.

    Per image (only images with >= 2 human rankings):
      kendall_W          agreement of all annotators at once (0 = none, 1 = identical)
      mean_pairwise_tau  mean tau between two annotators (same as humans (LOO) tau_mean)
      ceiling_lower      mean tau of each annotator with the consensus of the OTHERS
      ceiling_upper      mean tau of each annotator with the consensus of ALL (incl. self)

    Noise ceiling: compare a ranker's tau_mean (mean tau with individual
    annotators, from agreement_with_humans) with [ceiling_lower, ceiling_upper].
    Model as an extra annotator: compare its tau_mean with mean_pairwise_tau,
    and its tau_consensus with ceiling_lower.

    Returns (per_anchor, overall) where overall has image-bootstrap 95% CIs.
    """
    long = as_long(long, "human")
    rows = []
    for a, ga in long.groupby("anchor_id"):
        mat = ga.pivot(index="id", columns="model", values="rank").dropna()
        n, k = mat.shape
        if n < 2:
            continue
        R = mat.values.astype(float)

        pair_taus = [kendalltau(R[i], R[j])[0] for i in range(n) for j in range(i + 1, n)]
        S = ((R.sum(axis=0) - n * (k + 1) / 2) ** 2).sum()
        W = 12 * S / (n ** 2 * (k ** 3 - k))

        consensus_all = R.mean(axis=0)
        upper = [kendalltau(R[i], consensus_all)[0] for i in range(n)]
        lower = [kendalltau(R[i], np.delete(R, i, axis=0).mean(axis=0))[0] for i in range(n)]

        rows.append({
            "anchor_id": a,
            "n_rankings": n,
            "kendall_W": W,
            "mean_pairwise_tau": np.nanmean(pair_taus),
            "ceiling_lower": np.nanmean(lower),
            "ceiling_upper": np.nanmean(upper),
        })

    per_anchor = (pd.DataFrame(rows).set_index("anchor_id")
                    .sort_values("mean_pairwise_tau", ascending=False))

    overall = {}
    for col in ["kendall_W", "mean_pairwise_tau", "ceiling_lower", "ceiling_upper"]:
        lo, hi = _boot_ci(per_anchor[col], n_boot, seed)
        overall[col] = {"mean": per_anchor[col].mean(), "ci_lo": lo, "ci_hi": hi}
    return per_anchor, pd.DataFrame(overall).T