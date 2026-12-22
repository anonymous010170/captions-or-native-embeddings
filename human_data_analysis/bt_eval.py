"""
Probabilistic (Bradley-Terry) analysis: uses the win COUNTS, not just the
direction, so a 7-0 pair carries more evidence than a 4-3 pair.

Two models of the same data:
  human BT   : each candidate gets a latent score s_i per anchor,
               P(i preferred to j) = sigmoid(s_i - s_j), fit by MLE on the counts.
  embedding  : s_i := -beta * d(anchor, i), one global scale beta per matrix,
               fit by MLE and evaluated on HELD-OUT anchors.

Both live in the same probability space, so they are compared by log-likelihood
per pair, Brier score, and a deviance ratio bounded by the human noise ceiling.

Companion to order_eval.py (order level) and pair_eval.py (binary pair level);
neither is modified or required to change.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit  # noqa: F401
from scipy import stats

from order_eval import _dist, _iid
from pair_eval import extract_pairs


# --------------------------------------------------------------------------- #
# 0. the count table every function below consumes
# --------------------------------------------------------------------------- #


def count_table(details, orders_df=None, min_judgments=1):
    """
    One row per compared pair, INCLUDING ties (a tie is p = 0.5, which is
    perfectly good evidence here - only the binary analysis had to drop it).

    Columns: anchor, i, j, n_ij (times i beat j), n_ji, n, p_ij, has_total_order
    """
    pairs = extract_pairs(details, orders_df=orders_df, keep_ties=True)
    pairs = pairs[pairs["status"].isin(["decided", "tied"])].copy()

    i = np.where(pairs["winner"].isna(), pairs["cand_a"], pairs["winner"])
    j = np.where(pairs["winner"].isna(), pairs["cand_b"], pairs["loser"])
    n_ij = np.where(pairs["winner"].isna(), pairs["n_winner"], pairs["n_winner"])
    n_ji = np.where(pairs["winner"].isna(), pairs["n_loser"], pairs["n_loser"])

    out = pd.DataFrame({
        "anchor": pairs["anchor"].values,
        "i": i, "j": j,
        "n_ij": n_ij.astype(int), "n_ji": n_ji.astype(int),
        "has_total_order": pairs["has_total_order"].values,
    })
    out["n"] = out["n_ij"] + out["n_ji"]
    out["p_ij"] = out["n_ij"] / out["n"]
    return out[out["n"] >= min_judgments].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 1. human Bradley-Terry scores, one fit per anchor
# --------------------------------------------------------------------------- #


def fit_bt_anchor(sub, prior_sd=2.0):
    """
    MLE of BT scores for one anchor. The Gaussian prior (ridge) is what keeps a
    candidate that won everything from running off to +inf -- with 4-item
    subsets that WILL happen, so it is not optional. Scores are centred.
    """
    cands = sorted(set(sub["i"]) | set(sub["j"]))
    idx = {c: k for k, c in enumerate(cands)}
    ii = sub["i"].map(idx).to_numpy()
    jj = sub["j"].map(idx).to_numpy()
    wij, wji = sub["n_ij"].to_numpy(float), sub["n_ji"].to_numpy(float)

    def nll(s):
        d = s[ii] - s[jj]
        # log sigmoid, numerically safe
        ll = wij * (-np.logaddexp(0, -d)) + wji * (-np.logaddexp(0, d))
        return -ll.sum() + 0.5 * np.sum(s ** 2) / prior_sd ** 2

    def grad(s):
        d = s[ii] - s[jj]
        p = expit(d)
        r = wij * (1 - p) - wji * p
        g = np.zeros_like(s)
        np.add.at(g, ii, -r)
        np.add.at(g, jj, r)
        return g + s / prior_sd ** 2

    res = minimize(nll, np.zeros(len(cands)), jac=grad, method="L-BFGS-B")
    s = res.x - res.x.mean()
    return pd.Series(s, index=cands), res


def bt_scores(counts, prior_sd=2.0):
    """
    Latent human similarity score per (anchor, candidate). Higher = judged
    closer to the anchor. Only comparable WITHIN an anchor.

    Works for cyclic and incomparable anchors too: BT does not require
    transitivity, it fits the best transitive scale and leaves the rest as
    residual. That is what lets this analysis use all 60 anchors at once.
    """
    rows = []
    for anchor, sub in counts.groupby("anchor", sort=False):
        s, _ = fit_bt_anchor(sub, prior_sd)
        for c, v in s.items():
            rows.append({"anchor": anchor, "candidate": c, "bt_score": v,
                         "has_total_order": bool(sub["has_total_order"].iloc[0])})
    return pd.DataFrame(rows)


def bt_fit_quality(counts, prior_sd=2.0):
    """
    Per anchor: how well does a transitive BT scale explain the counts?
    Low `pseudo_r2` = the humans were genuinely non-transitive there, which is
    a more graded statement than 'this anchor had a cycle'.
    """
    rows = []
    for anchor, sub in counts.groupby("anchor", sort=False):
        s, _ = fit_bt_anchor(sub, prior_sd)
        d = s[sub["i"]].to_numpy() - s[sub["j"]].to_numpy()
        ll = _ll(sub, expit(d))
        rows.append({
            "anchor": anchor,
            "has_total_order": bool(sub["has_total_order"].iloc[0]),
            "n_pairs": len(sub),
            "ll_bt": ll,
            "ll_null": _ll(sub, np.full(len(sub), 0.5)),
            "ll_sat": _ll(sub, sub["p_ij"].to_numpy()),
        })
    q = pd.DataFrame(rows)
    q["pseudo_r2"] = (q["ll_bt"] - q["ll_null"]) / (q["ll_sat"] - q["ll_null"])
    return q


# --------------------------------------------------------------------------- #
# 2. likelihood machinery
# --------------------------------------------------------------------------- #


def _ll(sub, p, eps=1e-12):
    """Binomial log-likelihood of predicted probabilities p against the counts."""
    p = np.clip(p, eps, 1 - eps)
    return float((sub["n_ij"].to_numpy() * np.log(p)
                  + sub["n_ji"].to_numpy() * np.log(1 - p)).sum())


def _model_gaps(counts, D, standardize="anchor"):
    """
    x = d(anchor, j) - d(anchor, i); positive means the model thinks i is closer.
    Standardising within anchor removes per-anchor differences in distance scale
    so that a single global beta is meaningful; 'global' z-scores over all pairs
    instead, 'none' uses raw cosine distances.

    NOTE: the gaps are SCALED but never centred. x = 0 has to mean "no
    preference"; subtracting a mean would shift the indifference point and,
    since every row is stored winner-first, would cancel the very signal being
    measured. The per-anchor scale is the spread of that anchor's distances
    over its own candidates, which is orientation-free.
    """
    x = np.full(len(counts), np.nan)
    for k, (a, i, j) in enumerate(zip(counts["anchor"], counts["i"], counts["j"])):
        try:
            di = _dist(D, _iid(a), _iid(i))
            dj = _dist(D, _iid(a), _iid(j))
        except (KeyError, IndexError):
            continue
        x[k] = dj - di
    x = pd.Series(x, index=counts.index)

    if standardize == "anchor":
        scale = {}
        for a, sub in counts.groupby("anchor", sort=False):
            cands = sorted(set(sub["i"]) | set(sub["j"]))
            ds = []
            for c in cands:
                try:
                    v = _dist(D, _iid(a), _iid(c))
                except (KeyError, IndexError):
                    continue
                if np.isfinite(v):
                    ds.append(v)
            s = np.std(ds) if len(ds) > 1 else np.nan
            scale[a] = s if (np.isfinite(s) and s > 0) else np.nan
        x = x / counts["anchor"].map(scale)
    elif standardize == "global":
        s = np.nanstd(x)
        x = x / (s if s > 0 else 1.0)
    return x


def _fit_beta(sub, x):
    """One scale parameter: P(i beats j) = sigmoid(beta * x)."""
    ok = np.isfinite(x)
    sub, x = sub[ok], x[ok].to_numpy()
    wij, wji = sub["n_ij"].to_numpy(float), sub["n_ji"].to_numpy(float)

    def nll(b):
        d = b[0] * x
        return -(wij * (-np.logaddexp(0, -d)) + wji * (-np.logaddexp(0, d))).sum()

    res = minimize(nll, [1.0], method="Nelder-Mead")
    return float(res.x[0])


# --------------------------------------------------------------------------- #
# 3. evaluate the embedding matrices
# --------------------------------------------------------------------------- #


def evaluate_bt(counts, matrices, n_folds=5, standardize="anchor",
                prior_sd=2.0, seed=0, group=None):
    """
    Cross-validated over ANCHORS: beta is fit on the training anchors and the
    likelihood is scored on held-out ones, so the fitted scale cannot inflate
    the result.

    Returned per model:
      beta                 : mean fitted scale (sign should be positive)
      ll_per_judgment      : held-out log-likelihood per human judgment
      brier                : mean (p_model - p_human)^2 over pairs
      deviance_r2          : (LL_model - LL_null) / (LL_sat - LL_null), the
                             fraction of explainable deviance captured. 1.0 means
                             matching the observed frequencies exactly, which is
                             unreachable because those frequencies contain noise
                             -- normalise by the split-half ceiling instead.
      spearman_bt          : per-anchor Spearman(BT score, -distance),
                             Fisher-z averaged. No link assumption, report as
                             the robustness check.
    """
    rng = np.random.default_rng(seed)
    anchors = counts["anchor"].unique()
    folds = {a: k for a, k in zip(rng.permutation(anchors),
                                  np.arange(len(anchors)) % n_folds)}
    counts = counts.copy()
    counts["fold"] = counts["anchor"].map(folds)

    bt = bt_scores(counts, prior_sd=prior_sd)
    bt_map = {(r.anchor, r.candidate): r.bt_score for r in bt.itertuples()}

    keys = ["model"] + ([group] if group else [])
    rows = []
    for name, D in matrices.items():
        x = _model_gaps(counts, D, standardize)
        p_hat = pd.Series(np.nan, index=counts.index)
        betas = []
        for k in range(n_folds):
            tr, te = counts["fold"] != k, counts["fold"] == k
            b = _fit_beta(counts[tr], x[tr])
            betas.append(b)
            p_hat[te] = expit(b * x[te])

        ok = p_hat.notna()
        sub, p = counts[ok], p_hat[ok].to_numpy()

        groups = [(None, sub, p)] if not group else [
            (g, sub[sub[group] == g], p[(sub[group] == g).to_numpy()])
            for g in sub[group].unique()]

        for gval, s_, p_ in groups:
            ll = _ll(s_, p_)
            ll0 = _ll(s_, np.full(len(s_), 0.5))
            lls = _ll(s_, s_["p_ij"].to_numpy())
            rho = _bt_spearman(s_, bt_map, matrices[name], standardize)
            rec = {"model": name,
                   "n_anchors": s_["anchor"].nunique(), "n_pairs": len(s_),
                   "beta": float(np.mean(betas)),
                   "ll_per_judgment": ll / s_["n"].sum(),
                   "brier": float(np.mean((p_ - s_["p_ij"].to_numpy()) ** 2)),
                   "deviance_r2": (ll - ll0) / (lls - ll0),
                   "spearman_bt": rho}
            if group:
                rec[group] = gval
            rows.append(rec)

    res = pd.DataFrame(rows)
    return res.sort_values("deviance_r2", ascending=False).reset_index(drop=True)[
        keys + [c for c in res.columns if c not in keys]]


def _bt_spearman(counts, bt_map, D, standardize):
    """Per-anchor Spearman(BT score, -distance), aggregated by Fisher z."""
    zs, ws = [], []
    for anchor, sub in counts.groupby("anchor", sort=False):
        cands = sorted(set(sub["i"]) | set(sub["j"]))
        s, d = [], []
        for c in cands:
            key = (anchor, c)
            if key not in bt_map:
                continue
            try:
                dist = _dist(D, _iid(anchor), _iid(c))
            except (KeyError, IndexError):
                continue
            if np.isfinite(dist):
                s.append(bt_map[key]); d.append(-dist)
        if len(s) >= 3:
            r = stats.spearmanr(s, d).statistic
            if np.isfinite(r):
                zs.append(np.arctanh(np.clip(r, -0.999, 0.999)))
                ws.append(len(s) - 3)
    if not zs:
        return np.nan
    return float(np.tanh(np.average(zs, weights=np.maximum(ws, 1))))


# --------------------------------------------------------------------------- #
# 4. the ceiling: what could any model achieve on this data?
# --------------------------------------------------------------------------- #


def split_half_ceiling(df, build_total_orders, n_reps=20, seed=0,
                       username_col="username", prior_sd=2.0):
    """
    Split annotators in half, fit BT on half A, predict half B's counts.
    This is the honest upper bound for `ll_per_judgment` and `brier`:
    no embedding should be expected to beat human-predicting-human.

    Pass build_total_orders in so this module stays import-light.
    """
    rng = np.random.default_rng(seed)
    users = np.asarray(df[username_col].unique(), dtype=object)
    out = []
    for _ in range(n_reps):
        u = rng.permutation(users)
        m = df[username_col].isin(u[: len(u) // 2])
        try:
            _, _, dA = build_total_orders(df[m])
            _, _, dB = build_total_orders(df[~m])
            cA, cB = count_table(dA), count_table(dB)
        except Exception:
            continue
        sA = bt_scores(cA, prior_sd=prior_sd)
        mA = {(r.anchor, r.candidate): r.bt_score for r in sA.itertuples()}
        keep, p = [], []
        for k, r in enumerate(cB.itertuples()):
            ki, kj = (r.anchor, r.i), (r.anchor, r.j)
            if ki in mA and kj in mA:
                keep.append(k); p.append(expit(mA[ki] - mA[kj]))
        if len(keep) < 20:
            continue
        sub = cB.iloc[keep]
        p = np.asarray(p)
        ll, ll0 = _ll(sub, p), _ll(sub, np.full(len(sub), 0.5))
        lls = _ll(sub, sub["p_ij"].to_numpy())
        out.append({"ll_per_judgment": ll / sub["n"].sum(),
                    "brier": float(np.mean((p - sub["p_ij"].to_numpy()) ** 2)),
                    "deviance_r2": (ll - ll0) / (lls - ll0),
                    "n_pairs": len(sub)})
    c = pd.DataFrame(out)
    return c.mean(numeric_only=True), c


def normalise_by_ceiling(res, ceiling):
    """Express each model as a fraction of the human-vs-human ceiling."""
    out = res.copy()
    out["pct_of_ceiling_deviance"] = out["deviance_r2"] / ceiling["deviance_r2"]
    out["pct_of_ceiling_brier"] = ceiling["brier"] / out["brier"]
    return out


# --------------------------------------------------------------------------- #
# 5. p-buckets (replaces margin bins, which are degenerate at n = 7)
# --------------------------------------------------------------------------- #


def agreement_by_p(counts, matrices, standardize="anchor", decimals=2):
    """
    Binary agreement split by the human preference probability itself.
    With n = 7 the natural levels are 4/7, 5/7, 6/7, 7/7; margins are odd
    numbers only, which is why margin bins collapse.

    `human_ceiling` is p itself: when only 4 of 7 judges prefer i, no predictor
    of the *true* preference can agree with the observed majority more than
    ~p of the time. Compare each model against that column, not against 1.0.
    """
    rows = []
    for name, D in matrices.items():
        x = _model_gaps(counts, D, standardize="none")
        ok = np.isfinite(x)
        sub = counts[ok].copy()
        sub["correct"] = np.where(sub["p_ij"] >= 0.5, x[ok] > 0, x[ok] < 0)
        sub["p_maj"] = np.maximum(sub["p_ij"], 1 - sub["p_ij"]).round(decimals)
        g = sub.groupby("p_maj")
        for pv, s_ in g:
            rows.append({"model": name, "p_majority": pv,
                         "agreement": s_["correct"].mean(),
                         "human_ceiling": pv,
                         "pct_of_ceiling": s_["correct"].mean() / pv,
                         "n_pairs": len(s_)})
    return pd.DataFrame(rows)
