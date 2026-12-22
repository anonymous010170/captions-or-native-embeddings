"""
Data preparation and data-quality checks for the caption-ranking study.

Typical notebook use:

    from data_quality import *   # or: from caption_analysis_scripts.data_quality import *

    df = records_to_dataframe(records)        # raw list of dicts -> DataFrame
    save_rankings(df, "caption_rankings.parquet")
    df = load_rankings("caption_rankings.parquet")

    validate_rankings(df)
    rankings_per_anchor(df)
    counts = rounds_per_user(df)
    gaps = time_between_rounds(df)
    gap_summary(gaps)
    match = order_match_per_user(df)

Every plotting function takes `save=None`. Pass a path prefix without extension
(e.g. "figures/rounds_per_user") to also save the figure(s) as PNG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ORDER_COLS = ("presented_order", "user_order")


# ---------------------------------------------------------------------------
# Plot helpers (also used by preference_analysis.py)
# ---------------------------------------------------------------------------
def finish_figure(fig, save=None, suffix=""):
    """Save the figure as <save><suffix>.png when `save` is given, then show it."""
    if save:
        fig.savefig(f"{save}{suffix}.png", dpi=300, bbox_inches="tight")
    plt.show()


def rotate_xticks(ax, rotation=60):
    ax.tick_params(axis="x", rotation=rotation)
    for label in ax.get_xticklabels():
        label.set_ha("right")


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def to_ordered(candidates):
    """[{'rank', 'content', 'data_id'}, ...] -> rank-sorted [{'model', 'content'}, ...].

    The position in the list is the rank (index 0 = rank 1).
    """
    return [
        {"model": c["data_id"], "content": c["content"]}
        for c in sorted(candidates, key=lambda c: c["rank"])
    ]


def records_to_dataframe(records):
    """Raw list of submission dicts (with 'rank'/'data_id' fields) -> DataFrame
    whose order columns are rank-sorted lists of {'model', 'content'}."""
    df = pd.DataFrame(records)
    df["created_at"] = pd.to_datetime(df["created_at"])
    for col in ORDER_COLS:
        if col in df.columns:
            df[col] = df[col].apply(to_ordered)
    return df


def save_rankings(df, path):
    df.to_parquet(path, engine="pyarrow", index=False)


def load_rankings(path):
    df = pd.read_parquet(path)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def _model_name(c):
    m = c["model"] if "model" in c else c["data_id"]
    return m.replace("_captions", "")


def order_models(order):
    """Tuple of caption-model names in the order given."""
    return tuple(_model_name(c) for c in order)


def make_long(df, source="human"):
    """One row per (submission, caption) with the rank the ranker gave it.

    Columns: id, anchor_id, username, source, model, content, rank, win,
    n_words, n_chars. Works for human data and for embedding-model data
    (where `username` is the embedding model name).
    """
    rows = []
    for _, r in df.iterrows():
        for pos, c in enumerate(r["user_order"]):
            rows.append({
                "id": r["id"],
                "anchor_id": r["anchor_id"],
                "username": r["username"],
                "source": source,
                "model": _model_name(c),
                "content": c["content"],
                "rank": pos + 1,
            })
    long = pd.DataFrame(rows)
    long["win"] = long["rank"] == 1
    long["n_words"] = long["content"].str.split().str.len()
    long["n_chars"] = long["content"].str.len()
    return long


# ---------------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------------
def validate_rankings(df):
    """Basic integrity checks. Returns a DataFrame of problems (empty = all good)."""
    issues = []

    def add(kind, ids, detail=""):
        for i in ids:
            issues.append({"issue": kind, "id": i, "detail": detail})

    add("duplicate id", df.loc[df["id"].duplicated(keep=False), "id"].unique())

    sizes = df["user_order"].apply(len)
    k = int(sizes.mode().iat[0])
    add(f"user_order does not contain {k} captions", df.loc[sizes != k, "id"])

    user_sets = df["user_order"].apply(lambda o: frozenset(order_models(o)))
    add("repeated caption model in user_order", df.loc[user_sets.apply(len) != sizes, "id"])

    if "presented_order" in df.columns:
        pres_sets = df["presented_order"].apply(lambda o: frozenset(order_models(o)))
        add("user_order and presented_order contain different captions",
            df.loc[user_sets != pres_sets, "id"])

    long = make_long(df)
    n_texts = long.groupby(["anchor_id", "model"])["content"].nunique()
    for (a, m), _ in n_texts[n_texts > 1].items():
        issues.append({"issue": "caption text differs across submissions",
                       "id": None, "detail": f"{a} / {m}"})

    rep = df.groupby(["username", "anchor_id"]).size()
    for (u, a), n in rep[rep > 1].items():
        issues.append({"issue": "same user ranked the same image more than once",
                       "id": None, "detail": f"{u} / {a} ({n}x)"})

    return pd.DataFrame(issues, columns=["issue", "id", "detail"])


def rankings_per_anchor(df, plot=True, save=None):
    """Number of rankings collected for each image."""
    counts = df.groupby("anchor_id").size().sort_values(ascending=False).rename("n_rankings")

    if plot:
        fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(counts)), 4.5))
        counts.plot.bar(ax=ax, color="steelblue")
        ax.axhline(counts.median(), color="red", ls="--", label=f"median = {counts.median():.0f}")
        ax.set_title("Rankings per image")
        ax.set_xlabel("Image")
        ax.set_ylabel("Number of rankings")
        rotate_xticks(ax)
        ax.legend()
        plt.tight_layout()
        finish_figure(fig, save)

    return counts


# ---------------------------------------------------------------------------
# Annotator activity
# ---------------------------------------------------------------------------
def rounds_per_user(df, plot=True, distinct_rounds=False, save=None):
    """Rounds per user, with a bar plot per user and the distribution.

    distinct_rounds=True counts unique round_number values instead of submissions.
    """
    if distinct_rounds:
        counts = df.groupby("username")["round_number"].nunique()
    else:
        counts = df.groupby("username").size()
    counts = counts.sort_values(ascending=False).rename("n_rounds")

    if plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})

        counts.plot.bar(ax=ax1, color="steelblue")
        ax1.set_title("Rounds completed per user")
        ax1.set_xlabel("User")
        ax1.set_ylabel("Number of rounds")
        rotate_xticks(ax1)

        bins = range(int(counts.min()), int(counts.max()) + 2)
        ax2.hist(counts, bins=bins, align="left", color="darkorange", edgecolor="black")
        ax2.axvline(counts.mean(), color="red", ls="--", label=f"mean = {counts.mean():.1f}")
        ax2.axvline(counts.median(), color="green", ls=":", label=f"median = {counts.median():.1f}")
        ax2.set_title("Distribution of rounds per user")
        ax2.set_xlabel("Number of rounds")
        ax2.set_ylabel("Number of users")
        ax2.legend()

        plt.tight_layout()
        finish_figure(fig, save)

    return counts


def time_between_rounds(
    df,
    plot=True,
    ncols=4,
    max_gap_s=None,
    log_scale=False,
    save=None,
    censor=False,
):
    """Seconds between consecutive submissions of each user.

    Returns one row per gap (gap_idx 1 = between 1st and 2nd round).
    max_gap_s drops longer gaps (e.g. 30 * 60 to ignore breaks between sessions).
    Plots one panel per user with a linear trend, then a box plot per user
    sorted by median gap (descending).

    If censor=True, usernames are displayed as P01, P02, etc.
    The returned DataFrame retains the original usernames.
    """
    d = df.copy()
    d["created_at"] = pd.to_datetime(d["created_at"])
    d = d.sort_values(["username", "created_at"])
    d["gap_s"] = d.groupby("username")["created_at"].diff().dt.total_seconds()
    d["gap_idx"] = d.groupby("username").cumcount()

    gaps = d.dropna(subset=["gap_s"])[
        ["username", "gap_idx", "round_number", "created_at", "gap_s"]
    ]

    if max_gap_s is not None:
        gaps = gaps[gaps["gap_s"] <= max_gap_s]

    if not plot or gaps.empty:
        return gaps

    # Create consistent display labels for users
    users = gaps["username"].unique()
    if censor:
        user_labels = {
            user: f"P{i:02d}"
            for i, user in enumerate(users, start=1)
        }
    else:
        user_labels = {user: user for user in users}

    # ---- Per-user time series plots ----
    nrows = int(np.ceil(len(users) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4 * ncols, 3 * nrows),
        squeeze=False,
    )

    for ax, user in zip(axes.flat, users):
        g = gaps[gaps["username"] == user]
        x = g["gap_idx"].to_numpy(dtype=float)
        y = g["gap_s"].to_numpy()

        ax.plot(
            x,
            y,
            marker="o",
            color="steelblue",
            label="gap",
        )

        if len(x) >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            ax.plot(
                x,
                slope * x + intercept,
                "r--",
                label=f"trend ({slope:+.1f} s/round)",
            )

        if log_scale:
            ax.set_yscale("log")

        ax.set_title(user_labels[user], fontsize=10)
        ax.set_xlabel("Gap # (round i → i+1)")
        ax.set_ylabel("Seconds")
        ax.legend(fontsize=7)

    for ax in axes.flat[len(users):]:
        ax.set_visible(False)

    fig.suptitle("Time between consecutive rounds per user", y=1.0)
    plt.tight_layout()
    finish_figure(fig, save, "_per_user")

    # ---- Box plot sorted by median gap ----
    order = (
        gaps.groupby("username")["gap_s"]
        .median()
        .sort_values(ascending=False)
        .index
    )

    fig, ax = plt.subplots(
        figsize=(max(8, 0.6 * len(order)), 5)
    )

    ax.boxplot([
        gaps.loc[gaps["username"] == u, "gap_s"]
        for u in order
    ])

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(
        [user_labels[u] for u in order],
        rotation=60 if not censor else 0,
        ha="center",
    )

    if log_scale:
        ax.set_yscale("log")

    ax.set_ylabel("Seconds between rounds")
    # ax.set_title("Time between rounds per user (sorted by median)")
    plt.tight_layout()
    finish_figure(fig, save, "_boxplot")

    return gaps


def gap_summary(gaps):
    """Median gap pooled over all rounds, median of per-user medians, and per-user medians."""
    per_user = gaps.groupby("username")["gap_s"].median().sort_values(ascending=False)
    return {
        "median_all_rounds_s": gaps["gap_s"].median(),
        "median_of_user_medians_s": per_user.median(),
        "per_user_median_s": per_user,
    }


# ---------------------------------------------------------------------------
# Effort check: did users just keep the presented order?
# ---------------------------------------------------------------------------
def order_match_per_user(df, plot=True, save=None, censor=False):
    """Share of each user's submissions where user_order == presented_order."""
    if "presented_order" not in df.columns:
        raise ValueError("df has no 'presented_order' column")

    d = df.copy()
    d["is_match"] = [
        order_models(u) == order_models(p)
        for u, p in zip(d["user_order"], d["presented_order"])
    ]

    summary = d.groupby("username")["is_match"].agg(n_rounds="size", n_match="sum")
    summary["n_no_match"] = summary["n_rounds"] - summary["n_match"]
    summary["match_pct"] = 100 * summary["n_match"] / summary["n_rounds"]
    summary["no_match_pct"] = 100 - summary["match_pct"]
    summary = summary.sort_values("match_pct", ascending=False)

    # Censor usernames only for display
    if censor:
        display_labels = [f"P{i:02d}" for i in range(1, len(summary) + 1)]
    else:
        display_labels = summary.index

    if plot:
        fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(summary)), 5))

        x = range(len(summary))
        ax.bar(x, summary["match_pct"], label="Match", color="seagreen")
        ax.bar(
            x,
            summary["no_match_pct"],
            bottom=summary["match_pct"],
            label="No match",
            color="lightgray",
        )

        for i, (pct, n) in enumerate(
            zip(summary["match_pct"], summary["n_rounds"])
        ):
            if pct > 0:
                ax.text(
                    i,
                    pct / 2,
                    f"{pct:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
            ax.text(
                i,
                101,
                f"n={n}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

        overall = 100 * summary["n_match"].sum() / summary["n_rounds"].sum()

        ax.set_xticks(x)
        ax.set_xticklabels(display_labels)
        ax.set_ylim(0, 108)
        ax.set_ylabel("% of submissions")
        # ax.set_title(f"User order identical to presented order (overall {overall:.1f}%)")
        if not censor:
            rotate_xticks(ax)
        ax.legend(loc="center right")
        plt.tight_layout()
        finish_figure(fig, save)

    return summary