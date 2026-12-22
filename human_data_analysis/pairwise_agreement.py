"""
Pairwise agreement of two distance matrices (old human data, jina) with new human rankings.

For every anchor A and every candidate pair {x, y} that new participants compared:
    - count how often x beat y and y beat x in the new rankings
    - old matrix predicts the closer one:  argmin(D_old[A,x], D_old[A,y])
    - jina predicts the closer one:        argmin(D_jina[A,x], D_jina[A,y])
All pairs are used, whichever source nominated the items.

Outputs
-------
pairs      one row per (anchor, x, y): wins, predictions, whether sources agree
per_anchor judgment counts where each source was right, per anchor
summary    agreement rates on
             - all pairs
             - pairs where old and jina disagree (the only pairs that separate them)
             - pairs where old and jina agree (both make the same prediction)
           with anchor-cluster bootstrap CIs

agreement_by_set_size() breaks the same numbers down by candidate-set size |C(i)|
(4..8), where C(i) = old top-k  U  jina top-k.
"""

from __future__ import annotations

import ast
from collections import defaultdict

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# new rankings -> pairwise wins
# ----------------------------------------------------------------------------

def _parse_order(cell, candidate_key="data_id"):
    if isinstance(cell, str):
        cell = ast.literal_eval(cell)
    items = sorted(cell, key=lambda d: int(d["rank"]))
    return [int(d[candidate_key]) for d in items]


def pairwise_wins(df, anchor_col="anchor_id", order_col="user_order", candidate_key="data_id"):
    """(anchor, x, y) with x < y  ->  [wins of x over y, wins of y over x]."""
    wins = defaultdict(lambda: [0, 0])
    for _, r in df.iterrows():
        a = int(r[anchor_col])
        ranking = _parse_order(r[order_col], candidate_key)
        for i, better in enumerate(ranking):
            for worse in ranking[i + 1:]:
                if better == worse:
                    continue
                x, y = min(better, worse), max(better, worse)
                wins[(a, x, y)][0 if better == x else 1] += 1
    return wins


# ----------------------------------------------------------------------------
# predictions
# ----------------------------------------------------------------------------

def _predict(D, a, x, y, higher_is_closer):
    dx, dy = D[a, x], D[a, y]
    if dx == dy:
        return None
    x_closer = dx > dy if higher_is_closer else dx < dy
    return x if x_closer else y


def build_pair_table(df, D_old, D_jina, old_is_similarity=False, jina_is_similarity=False, **kw):
    D_old, D_jina = np.asarray(D_old), np.asarray(D_jina)
    rows = []
    for (a, x, y), (wx, wy) in pairwise_wins(df, **kw).items():
        old_pred = _predict(D_old, a, x, y, old_is_similarity)
        jina_pred = _predict(D_jina, a, x, y, jina_is_similarity)
        n = wx + wy
        rows.append(
            {
                "anchor_id": a,
                "x": x,
                "y": y,
                "wins_x": wx,
                "wins_y": wy,
                "n": n,
                "new_majority": x if wx > wy else (y if wy > wx else None),
                "old_pred": old_pred,
                "jina_pred": jina_pred,
                "sources_agree": old_pred == jina_pred,
                # number of judgments that went the way each source predicted
                "old_right": (wx if old_pred == x else wy) if old_pred is not None else np.nan,
                "jina_right": (wx if jina_pred == x else wy) if jina_pred is not None else np.nan,
            }
        )
    t = pd.DataFrame(rows)
    t["old_rate"] = t["old_right"] / t["n"]
    t["jina_rate"] = t["jina_right"] / t["n"]
    t["old_majority_match"] = np.where(t["new_majority"].isna(), np.nan, t["old_pred"] == t["new_majority"])
    t["jina_majority_match"] = np.where(t["new_majority"].isna(), np.nan, t["jina_pred"] == t["new_majority"])
    return t


def _both_predict(t):
    return t["old_pred"].notna() & t["jina_pred"].notna()


def _split(t):
    """(pairs where sources disagree, pairs where sources agree); both need a prediction."""
    ok = _both_predict(t)
    return t[ok & ~t["sources_agree"]], t[ok & t["sources_agree"]]


# ----------------------------------------------------------------------------
# anchor-cluster bootstrap
# ----------------------------------------------------------------------------

def _per_anchor(t):
    return (
        t.dropna(subset=["old_right", "jina_right"])
        .groupby("anchor_id")[["old_right", "jina_right", "n"]]
        .sum()
        .reset_index()
    )


def _ci(v):
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def _boot(pa, n_boot, seed):
    """old vs jina on the same judgments: both rates, their difference, two-sided p."""
    if len(pa) == 0:
        return None
    rng = np.random.default_rng(seed)
    o, j, n = (pa[c].to_numpy(float) for c in ("old_right", "jina_right", "n"))
    idx = rng.integers(0, len(pa), size=(n_boot, len(pa)))
    old = o[idx].sum(1) / n[idx].sum(1)
    jina = j[idx].sum(1) / n[idx].sum(1)
    diff = old - jina
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return {
        "old_rate": o.sum() / n.sum(),
        "jina_rate": j.sum() / n.sum(),
        "diff": (o.sum() - j.sum()) / n.sum(),
        "old_ci": _ci(old),
        "jina_ci": _ci(jina),
        "diff_ci": _ci(diff),
        "diff_p_boot": p,
        "n_anchors": len(pa),
        "n_judgments": int(n.sum()),
    }


def _boot_rate(pa, col, n_boot, seed):
    """Single agreement rate (used when old and jina predict the same winner)."""
    if len(pa) == 0:
        return None
    rng = np.random.default_rng(seed)
    r, n = pa[col].to_numpy(float), pa["n"].to_numpy(float)
    idx = rng.integers(0, len(pa), size=(n_boot, len(pa)))
    rate = r[idx].sum(1) / n[idx].sum(1)
    return {
        "rate": r.sum() / n.sum(),
        "rate_ci": _ci(rate),
        "n_anchors": len(pa),
        "n_judgments": int(n.sum()),
    }


# ----------------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------------

def agreement_analysis(df, D_old, D_jina, old_is_similarity=False, jina_is_similarity=False,
                       n_boot=10000, seed=0, **kw):
    t = build_pair_table(df, D_old, D_jina, old_is_similarity, jina_is_similarity, **kw)
    disagree, agree = _split(t)
    n_used = disagree["n"].sum() + agree["n"].sum()

    summary = {
        "n_unique_pairs": len(t),
        "n_pairs_sources_disagree": len(disagree),
        "n_pairs_sources_agree": len(agree),
        "share_judgments_disagree": float(disagree["n"].sum() / n_used) if n_used else np.nan,
        "all_pairs": _boot(_per_anchor(t), n_boot, seed),
        "disagreement_pairs": _boot(_per_anchor(disagree), n_boot, seed),
        # old and jina make identical predictions here -> one rate
        "agreement_pairs": _boot_rate(_per_anchor(agree), "old_right", n_boot, seed),
        "majority_match_all": {
            "old": float(np.nanmean(t["old_majority_match"].astype(float))),
            "jina": float(np.nanmean(t["jina_majority_match"].astype(float))),
        },
    }
    return t, _per_anchor(t), summary


# ----------------------------------------------------------------------------
# candidate-set size
# ----------------------------------------------------------------------------

def _topk(D, k, higher_is_closer):
    D = np.asarray(D, float).copy()
    if higher_is_closer:
        D = -D
    np.fill_diagonal(D, np.inf)                      # exclude the anchor itself
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def candidate_set_sizes(D_old, D_jina, k=4, old_is_similarity=False, jina_is_similarity=False):
    """|C(i)| = |old top-k  U  jina top-k| per anchor, recomputed from the matrices.

    If your own top_k_closest() breaks distance ties differently, use
    candidate_set_sizes_from_topk() with the exact lists used to build the experiment.
    """
    return candidate_set_sizes_from_topk(_topk(D_old, k, old_is_similarity),
                                         _topk(D_jina, k, jina_is_similarity))


def candidate_set_sizes_from_topk(old_topk, jina_topk):
    """old_topk / jina_topk: row i = neighbour ids of anchor i (array or list of lists)."""
    return pd.Series(
        {a: len(set(map(int, o)) | set(map(int, j))) for a, (o, j) in enumerate(zip(old_topk, jina_topk))},
        name="set_size",
    )


def observed_set_sizes(df, anchor_col="anchor_id", order_col="user_order", candidate_key="data_id"):
    """Distinct items actually shown per anchor in the new data (sanity check vs the design)."""
    seen = defaultdict(set)
    for _, r in df.iterrows():
        seen[int(r[anchor_col])].update(_parse_order(r[order_col], candidate_key))
    return pd.Series({a: len(s) for a, s in seen.items()}, name="observed_size").sort_index()


def _weighted_slope(x, y, w):
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    den = np.sum(w * (x - xm) ** 2)
    return np.nan if den == 0 else np.sum(w * (x - xm) * (y - ym)) / den


def agreement_by_set_size(pairs, set_sizes, bins=None, n_boot=10000, seed=0):
    """Agreement rates stratified by candidate-set size.

    pairs      the pair table returned by agreement_analysis()
    set_sizes  Series/dict anchor_id -> |C(i)|
    bins       optional dict size -> group label, e.g. {4: "4-5", 5: "4-5", 6: "6", 7: "7-8", 8: "7-8"}
               to merge sparse sizes

    Returns
    -------
    table  one row per size group
    trend  weighted slope (per extra candidate) of the old-side rate on disagreement
           pairs vs set size, across anchors, with anchor-bootstrap CI
    """
    t = pairs.copy()
    sizes = pd.Series(set_sizes)
    t["set_size"] = t["anchor_id"].map(sizes)
    if t["set_size"].isna().any():
        missing = sorted(t.loc[t["set_size"].isna(), "anchor_id"].unique())
        raise ValueError(f"no set size for anchors {missing}")
    t["group"] = t["set_size"].map(bins) if bins else t["set_size"].astype(int)

    rows = []
    for g, tg in t.groupby("group", sort=True):
        dis, agr = _split(tg)
        used = dis["n"].sum() + agr["n"].sum()
        row = {
            "group": g,
            "n_anchors": tg["anchor_id"].nunique(),
            "n_pairs": len(tg),
            "n_judgments": int(tg["n"].sum()),
            "share_judgments_disagree": dis["n"].sum() / used if used else np.nan,
        }
        a = _boot(_per_anchor(tg), n_boot, seed)
        row.update({"all_old": a["old_rate"], "all_old_ci": a["old_ci"],
                    "all_jina": a["jina_rate"], "all_jina_ci": a["jina_ci"],
                    "all_diff": a["diff"], "all_diff_ci": a["diff_ci"]})
        d = _boot(_per_anchor(dis), n_boot, seed)
        row.update({"dis_n_judgments": d["n_judgments"] if d else 0,
                    "dis_n_anchors": d["n_anchors"] if d else 0,
                    "dis_old": d["old_rate"] if d else np.nan,          # jina = 1 - this
                    "dis_old_ci": d["old_ci"] if d else (np.nan, np.nan)})
        r = _boot_rate(_per_anchor(agr), "old_right", n_boot, seed)
        row.update({"agr_n_judgments": r["n_judgments"] if r else 0,
                    "agr_rate": r["rate"] if r else np.nan,
                    "agr_rate_ci": r["rate_ci"] if r else (np.nan, np.nan)})
        rows.append(row)
    table = pd.DataFrame(rows)

    # trend across anchors: old-side share on disagreement pairs vs set size (weighted by judgments)
    dis, _ = _split(t)
    pa = _per_anchor(dis)
    pa["set_size"] = pa["anchor_id"].map(sizes).astype(float)
    x, n = pa["set_size"].to_numpy(), pa["n"].to_numpy(float)
    y = pa["old_right"].to_numpy(float) / n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pa), size=(n_boot, len(pa)))
    boots = np.array([_weighted_slope(x[i], y[i], n[i]) for i in idx])
    trend = {
        "slope_per_extra_candidate": _weighted_slope(x, y, n),
        "slope_ci": _ci(boots),
        "p_boot": min(1.0, 2 * min(np.nanmean(boots <= 0), np.nanmean(boots >= 0))),
        "n_anchors": len(pa),
    }
    return table, trend


# ----------------------------------------------------------------------------
# printing
# ----------------------------------------------------------------------------

def _f(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def print_agreement(s):
    print(f"Unique pairs: {s['n_unique_pairs']}   old != jina: {s['n_pairs_sources_disagree']}   "
          f"old == jina: {s['n_pairs_sources_agree']}")
    print(f"Share of judgments on pairs where old != jina: {s['share_judgments_disagree']:.3f}")
    for key, label in [("all_pairs", "ALL PAIRS"), ("disagreement_pairs", "PAIRS WHERE OLD != JINA")]:
        r = s[key]
        if r is None:
            print(f"\n{label}: none")
            continue
        print(f"\n{label}  ({r['n_judgments']} judgments, {r['n_anchors']} anchors)")
        print(f"  old  agrees with new humans  {r['old_rate']:.3f}  {_f(r['old_ci'])}")
        print(f"  jina agrees with new humans  {r['jina_rate']:.3f}  {_f(r['jina_ci'])}")
        print(f"  old - jina                   {r['diff']:+.3f}  {_f(r['diff_ci'])}  p_boot={r['diff_p_boot']:.4f}")
    r = s["agreement_pairs"]
    if r is None:
        print("\nPAIRS WHERE OLD == JINA: none")
    else:
        print(f"\nPAIRS WHERE OLD == JINA  ({r['n_judgments']} judgments, {r['n_anchors']} anchors)")
        print(f"  old = jina agree with new humans  {r['rate']:.3f}  {_f(r['rate_ci'])}")
    m = s["majority_match_all"]
    print(f"\nPair-majority match (all pairs): old {m['old']:.3f}   jina {m['jina']:.3f}")


def print_by_set_size(table, trend):
    print("BY CANDIDATE-SET SIZE")
    for _, r in table.iterrows():
        print(f"\n|C| = {r['group']}  ({r['n_anchors']} anchors, {r['n_pairs']} pairs, "
              f"{r['n_judgments']} judgments; {r['share_judgments_disagree']:.0%} on old != jina)")
        print(f"  all pairs     old {r['all_old']:.3f} {_f(r['all_old_ci'])}   "
              f"jina {r['all_jina']:.3f} {_f(r['all_jina_ci'])}   diff {r['all_diff']:+.3f} {_f(r['all_diff_ci'])}")
        if r["dis_n_judgments"]:
            print(f"  old != jina   sided with old {r['dis_old']:.3f} {_f(r['dis_old_ci'])}   "
                  f"({r['dis_n_judgments']} judgments, {r['dis_n_anchors']} anchors)")
        else:
            print("  old != jina   no pairs")
        if r["agr_n_judgments"]:
            print(f"  old == jina   both right {r['agr_rate']:.3f} {_f(r['agr_rate_ci'])}   "
                  f"({r['agr_n_judgments']} judgments)")
        else:
            print("  old == jina   no pairs")
        if r["n_anchors"] < 5:
            print("  (few anchors: CI unreliable, consider merging sizes with `bins`)")
    print(f"\nTrend on old != jina pairs: {trend['slope_per_extra_candidate']:+.3f} per extra candidate "
          f"{_f(trend['slope_ci'])}  p_boot={trend['p_boot']:.4f}  ({trend['n_anchors']} anchors)")


# ----------------------------------------------------------------------------
# inter-rater agreement (different users only)
# ----------------------------------------------------------------------------

def pairwise_judgments(df, user_col="user_id", anchor_col="anchor_id",
                       order_col="user_order", candidate_key="data_id"):
    """One row per individual pairwise judgment: (anchor, x, y, user, x_wins), x < y."""
    rows = []
    for _, r in df.iterrows():
        a, u = int(r[anchor_col]), r[user_col]
        ranking = _parse_order(r[order_col], candidate_key)
        for i, better in enumerate(ranking):
            for worse in ranking[i + 1:]:
                if better == worse:
                    continue
                x, y = min(better, worse), max(better, worse)
                rows.append({"anchor_id": a, "x": x, "y": y, "user": u,
                             "x_wins": int(better == x)})
    return pd.DataFrame(rows)


def inter_rater_agreement(judg, n_boot=10000, seed=0):
    """Share of pairs of judgments by DIFFERENT users on the same candidate pair
    that agree. Returns the anchor mean and the pooled value, with anchor-bootstrap CIs."""
    rows = []
    for (a, x, y), g in judg.groupby(["anchor_id", "x", "y"]):
        X = g["x_wins"].to_numpy()
        n, A = len(X), int(X.sum())
        B = n - A
        uc = g.groupby("user")["x_wins"].agg(["sum", "count"])
        au, nu = uc["sum"].to_numpy(), uc["count"].to_numpy()
        bu = nu - au
        # ordered pairs (j, k), j != k, minus those from the same user
        num = A * (A - 1) + B * (B - 1) - int((au * (au - 1) + bu * (bu - 1)).sum())
        den = n * (n - 1) - int((nu * (nu - 1)).sum())
        rows.append({"anchor_id": a, "num": num, "den": den})
    pa = pd.DataFrame(rows).groupby("anchor_id")[["num", "den"]].sum()
    pa = pa[pa["den"] > 0]

    num, den = pa["num"].to_numpy(float), pa["den"].to_numpy(float)
    rate = num / den
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pa), size=(n_boot, len(pa)))
    return {
        "anchor_mean": rate.mean(), "anchor_mean_ci": _ci(rate[idx].mean(1)),
        "pooled": num.sum() / den.sum(), "pooled_ci": _ci(num[idx].sum(1) / den[idx].sum(1)),
        "n_anchors": len(pa),
    }