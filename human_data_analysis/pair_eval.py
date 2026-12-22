"""
Pair-level evaluation: uses EVERY decided pairwise preference, from anchors that
resolved into a total order and from those that did not.

Unit of analysis is one human-decided pair (anchor, winner, loser). A model is
correct on that pair when it places the human winner closer to the anchor.
Nothing here needs acyclicity, so cyclic and incomparable anchors are included.

Companion to order_eval.py (order-level analysis, total orders only); this file
does not modify or depend on the behaviour of that analysis.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from order_eval import _dist, _iid          # reused, unchanged


# --------------------------------------------------------------------------- #
# 1. every human-decided pair
# --------------------------------------------------------------------------- #


def extract_pairs(details, orders_df=None, anchor_col="anchor", keep_ties=False):
    """
    Flatten build_total_orders' `details` into one row per candidate pair.

    Columns
    -------
    anchor, winner, loser      : human preference (winner judged closer)
    n_judgments                : how many times that pair was ranked by a human
    n_winner, n_loser          : votes each way
    margin                     : n_winner - n_loser
    unanimous                  : bool, n_loser == 0
    status                     : 'decided' | 'tied' | 'uncompared'
    has_total_order            : bool, if orders_df is given
    """
    resolved = set()
    if orders_df is not None and len(orders_df):
        resolved = {str(a) for a in orders_df[anchor_col]}

    rows = []
    for anchor, d in details.items():
        nodes = list(d["candidates"])
        w = d["wins"]
        for a, b in combinations(nodes, 2):
            ab, ba = w.get((a, b), 0), w.get((b, a), 0)
            if ab == 0 and ba == 0:
                status, winner, loser, nw, nl = "uncompared", None, None, 0, 0
            elif ab == ba:
                status, winner, loser, nw, nl = "tied", None, None, ab, ba
            elif ab > ba:
                status, winner, loser, nw, nl = "decided", a, b, ab, ba
            else:
                status, winner, loser, nw, nl = "decided", b, a, ba, ab
            rows.append({
                "anchor": anchor,
                "cand_a": a, "cand_b": b,
                "winner": winner, "loser": loser,
                "status": status,
                "n_judgments": nw + nl,
                "n_winner": nw, "n_loser": nl,
                "margin": nw - nl,
                "unanimous": (nl == 0 and nw > 0),
                "has_total_order": str(anchor) in resolved,
            })

    pairs = pd.DataFrame(rows)
    if not keep_ties:
        pairs = pairs[pairs["status"] == "decided"].reset_index(drop=True)
    return pairs


# --------------------------------------------------------------------------- #
# 2. score every pair against every matrix
# --------------------------------------------------------------------------- #


def score_pairs(pairs, matrices, rank1_is_closest=True, tie_value=0.5):
    """
    Long frame: one row per (model, pair) with `correct` in {0, tie_value, 1}.
    A distance tie (D equal for winner and loser) scores tie_value = chance.
    """
    dec = pairs[pairs["status"] == "decided"]
    out = []
    for name, D in matrices.items():
        corr = np.empty(len(dec), dtype=float)
        for k, (_, r) in enumerate(dec.iterrows()):
            a = _iid(r["anchor"])
            try:
                dw = _dist(D, a, _iid(r["winner"]))
                dl = _dist(D, a, _iid(r["loser"]))
            except (KeyError, IndexError):
                dw = dl = np.nan
            if not (np.isfinite(dw) and np.isfinite(dl)):
                corr[k] = np.nan
            elif dw == dl:
                corr[k] = tie_value
            else:
                closer_wins = dw < dl if rank1_is_closest else dw > dl
                corr[k] = float(closer_wins)
        sub = dec.copy()
        sub["model"] = name
        sub["correct"] = corr
        out.append(sub)

    scored = pd.concat(out, ignore_index=True)
    scored["usable"] = scored["correct"].notna()
    return scored


# --------------------------------------------------------------------------- #
# 3. aggregate, with anchor-clustered uncertainty
# --------------------------------------------------------------------------- #


def _boot_ci(sub, n_boot=2000, alpha=0.05, seed=0):
    """Bootstrap over ANCHORS (pairs inside an anchor are not independent)."""
    rng = np.random.default_rng(seed)
    by_anchor = sub.groupby("anchor")["correct"].agg(["sum", "count"])
    s, c = by_anchor["sum"].to_numpy(), by_anchor["count"].to_numpy()
    n = len(s)
    if n < 2:
        return np.nan, np.nan
    idx = rng.integers(0, n, size=(n_boot, n))
    est = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2))


def summarize_pairs(scored, by=None, n_boot=2000, seed=0):
    """
    Pooled agreement per model, optionally split by extra columns
    (e.g. by='has_total_order', or by=['has_total_order']).

    `agreement` weights every decided pair equally, so anchors with more
    candidates contribute more evidence. `mean_anchor_agreement` is the
    unweighted mean over anchors, reported for comparison.
    """
    keys = ["model"] + ([by] if isinstance(by, str) else list(by or []))
    use = scored[scored["usable"]]
    dropped = (scored.groupby(keys, sort=False)["usable"]
               .apply(lambda x: int((~x).sum())))

    rows = []
    for key, sub in use.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        per_anchor = sub.groupby("anchor")["correct"].mean()
        lo, hi = _boot_ci(sub, n_boot=n_boot, seed=seed)
        rows.append(dict(
            zip(keys, key),
            n_anchors=sub["anchor"].nunique(),
            n_pairs=len(sub),
            agreement=sub["correct"].mean(),
            ci_lo=lo, ci_hi=hi,
            mean_anchor_agreement=per_anchor.mean(),
            n_pairs_dropped=int(dropped.get(key if len(key) > 1 else key[0], 0)),
        ))
    res = pd.DataFrame(rows)
    return res.sort_values(["agreement"], ascending=False).reset_index(drop=True)


def agreement_by_margin(scored, bins=(1, 2, 3, np.inf)):
    """Does the model agree more where the humans agreed more? It should."""
    use = scored[scored["usable"]].copy()
    labels = [f"margin {int(a)}" if np.isfinite(b) and b - a == 1 else f"margin {int(a)}+"
              for a, b in zip(bins[:-1], bins[1:])]
    use["margin_bin"] = pd.cut(use["margin"].abs(), bins=list(bins), right=False,
                               labels=labels, include_lowest=True)
    return (use.groupby(["model", "margin_bin"], observed=True)["correct"]
            .agg(agreement="mean", n_pairs="size").reset_index())


def split_total_vs_not(scored, n_boot=2000, seed=0):
    """
    The headline table for the second analysis: agreement on anchors that
    produced a total order vs. anchors that did not, plus the gap.
    """
    s = summarize_pairs(scored, by="has_total_order", n_boot=n_boot, seed=seed)
    wide = s.pivot(index="model", columns="has_total_order",
                   values=["agreement", "n_pairs", "n_anchors", "ci_lo", "ci_hi"])
    wide.columns = [f"{a}_{'total' if b else 'no_total'}" for a, b in wide.columns]
    wide["gap"] = wide["agreement_total"] - wide["agreement_no_total"]

    # paired bootstrap over anchors for the gap itself
    rng = np.random.default_rng(seed)
    use = scored[scored["usable"]]
    gaps_lo, gaps_hi = {}, {}
    for model, sub in use.groupby("model"):
        agg = (sub.groupby(["anchor", "has_total_order"])["correct"]
               .agg(["sum", "count"]).reset_index())
        t = agg[agg["has_total_order"]]
        f = agg[~agg["has_total_order"]]
        if len(t) < 2 or len(f) < 2:
            gaps_lo[model] = gaps_hi[model] = np.nan
            continue
        it = rng.integers(0, len(t), size=(n_boot, len(t)))
        i_f = rng.integers(0, len(f), size=(n_boot, len(f)))
        gt = t["sum"].to_numpy()[it].sum(1) / t["count"].to_numpy()[it].sum(1)
        gf = f["sum"].to_numpy()[i_f].sum(1) / f["count"].to_numpy()[i_f].sum(1)
        gaps_lo[model] = float(np.quantile(gt - gf, 0.025))
        gaps_hi[model] = float(np.quantile(gt - gf, 0.975))
    wide["gap_ci_lo"] = pd.Series(gaps_lo)
    wide["gap_ci_hi"] = pd.Series(gaps_hi)
    return wide.sort_values("agreement_total", ascending=False)


def coverage_table(pairs):
    """Sanity check: how much of the possible pair space the humans actually decided."""
    return (pairs.groupby(["has_total_order", "status"], observed=True)
            .size().unstack(fill_value=0)
            .assign(total=lambda t: t.sum(axis=1)))
