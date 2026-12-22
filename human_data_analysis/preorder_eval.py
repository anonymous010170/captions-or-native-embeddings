"""
Total PREORDERS: same as a total order, but candidates the humans could not
separate are merged into one equivalence class, so the result is an ordered
sequence of classes, e.g. [[2], [3, 30], [44]] meaning 2 > {3 ~ 30} > 44.

This recovers anchors that failed only because of ties. Anchors with cycles are
NOT recovered -- a cycle is a real contradiction, not an indifference.

Scoring uses Kendall tau-b, which is built for exactly this: pairs the humans
tied are excluded from the concordant/discordant count and enter the tie
correction, so a model is neither rewarded nor punished for ordering a pair the
humans could not order.

Leaves total_orders.py / order_eval.py / pair_eval.py untouched.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from total_orders import _natkey, _unique_topological_sort, _sccs
from order_eval import _dist, _iid, _kendall_tau_b, _spearman, _dcg


# --------------------------------------------------------------------------- #
# 1. build the preorders
# --------------------------------------------------------------------------- #


def _classify(nodes, wins):
    decided, tied, uncompared = [], [], []
    for a, b in combinations(nodes, 2):
        ab, ba = wins.get((a, b), 0), wins.get((b, a), 0)
        if ab == 0 and ba == 0:
            uncompared.append((a, b))
        elif ab == ba:
            tied.append((a, b))
        elif ab > ba:
            decided.append((a, b))          # a beats b
        else:
            decided.append((b, a))
    return decided, tied, uncompared


def _closure(nodes, adj):
    """reach[u] = everything u is preferred over, directly or transitively."""
    reach = {}

    def dfs(u):
        if u in reach:
            return reach[u]
        reach[u] = set()                      # guards against cycles
        acc = set()
        for v in adj[u]:
            acc.add(v)
            acc |= dfs(v)
        reach[u] = acc
        return acc

    for n in nodes:
        dfs(n)
    return reach


def _components(nodes, tied):
    """Union-find over the tie graph."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in tied:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    comps = {}
    for n in nodes:
        comps.setdefault(find(n), []).append(n)
    return [sorted(v, key=_natkey) for v in comps.values()]


def build_total_preorders(details, orders_df=None, anchor_col="anchor"):
    """
    Returns (preorders, failures).

    preorders columns
      anchor, classes         : list of lists, best -> worst
      flat_order              : classes flattened (for display only)
      n_classes, n_candidates
      n_tied_pairs            : how many pairs were merged
      kind                    : 'strict' (no ties, identical to the old total
                                order) or 'preorder' (at least one class > 1)
      recovered               : True if this anchor had NO strict total order

    failures columns
      anchor, reason: 'cycle' | 'intransitive_indifference' | 'incomparable'
    """
    strict = set()
    if orders_df is not None and len(orders_df):
        strict = {str(a) for a in orders_df[anchor_col]}

    good, bad = [], []
    for anchor, d in details.items():
        nodes = sorted(d["candidates"], key=_natkey)
        decided, tied, uncompared = _classify(nodes, d["wins"])

        # Only ties that transitivity has NOT already resolved may be merged.
        # If a~b but a>c and c>b, the order a,c,b is forced and merging a with b
        # would both destroy information and contradict c. This is why an anchor
        # can have a strict total order despite containing a tie.
        strict_adj = {n: [] for n in nodes}
        for a, b in decided:
            strict_adj[a].append(b)

        # A cycle among the strict preferences is a contradiction no ordering
        # can represent, and it must be detected BEFORE anything to do with
        # ties: inside a cycle a node reaches itself, which would otherwise
        # trip the indifference guard below and mislabel the anchor.
        cyc = [sorted(c, key=_natkey) for c in _sccs(nodes, strict_adj) if len(c) > 1]
        if cyc:
            bad.append({"anchor": anchor, "reason": "cycle",
                        "n_candidates": len(nodes), "n_tied_pairs": len(tied),
                        "detail": cyc[:10],
                        "note": "strict preferences contain a cycle; not a tie problem"})
            continue

        reach = _closure(nodes, strict_adj)
        effective_ties = [(a, b) for a, b in tied
                          if b not in reach[a] and a not in reach[b]]

        classes = _components(nodes, effective_ties)
        cls_of = {n: k for k, c in enumerate(classes) for n in c}

        # (a) indifference must be transitive: nobody in a class may be ranked
        #     above anyone else in the same class, directly or transitively
        broken = [(a, b) for a in nodes for b in reach[a]
                  if a != b and cls_of[a] == cls_of[b]]
        if broken:
            bad.append({"anchor": anchor, "reason": "intransitive_indifference",
                        "n_candidates": len(nodes), "n_tied_pairs": len(tied),
                        "detail": broken[:10],
                        "note": "a~b, b~c but a>c: merging would contradict the data"})
            continue

        # (b) preference graph on the CLASSES
        ids = list(range(len(classes)))
        adj = {k: set() for k in ids}
        for a, b in decided:
            adj[cls_of[a]].add(cls_of[b])
        adj = {k: sorted(v) for k, v in adj.items()}

        order, status = _unique_topological_sort(ids, adj)
        if status == "cycle":
            cyc = [sorted((classes[k] for k in c), key=lambda x: _natkey(x[0]))
                   for c in _sccs(ids, adj) if len(c) > 1]
            bad.append({"anchor": anchor, "reason": "cycle",
                        "n_candidates": len(nodes), "n_tied_pairs": len(tied),
                        "detail": cyc[:10],
                        "note": "classes form a cycle; not an indifference problem"})
            continue
        if status == "ambiguous":
            bad.append({"anchor": anchor, "reason": "incomparable",
                        "n_candidates": len(nodes), "n_tied_pairs": len(tied),
                        "detail": uncompared[:10],
                        "note": "classes still not fully ordered, even transitively"})
            continue

        ordered = [classes[k] for k in order]
        good.append({
            "anchor": anchor,
            "classes": ordered,
            "flat_order": [c for cl in ordered for c in cl],
            "n_classes": len(ordered),
            "n_candidates": len(nodes),
            "n_tied_pairs": len(tied),
            "n_ties_merged": len(effective_ties),
            "n_ties_resolved_transitively": len(tied) - len(effective_ties),
            "kind": "strict" if all(len(c) == 1 for c in ordered) else "preorder",
            "recovered": str(anchor) not in strict,
        })

    pre = pd.DataFrame(good)
    fail = pd.DataFrame(bad)
    if len(pre):
        pre = pre.sort_values("anchor", key=lambda s: s.map(_natkey)).reset_index(drop=True)
    return pre, fail


def recovery_report(preorders, failures_old):
    """What the tie-merging bought you, in one small table."""
    rows = {
        "strict total orders (unchanged)": int((preorders["kind"] == "strict").sum()),
        "recovered by allowing ties": int(preorders["recovered"].sum()),
        "still failing": int(len(failures_old) - preorders["recovered"].sum()),
    }
    return pd.Series(rows, name="anchors")


# --------------------------------------------------------------------------- #
# 2. tie-aware scoring
# --------------------------------------------------------------------------- #


def _class_ranks(classes):
    """
    Average rank per class: [[2], [3, 30], [44]] -> 2:1, 3:2.5, 30:2.5, 44:4.
    Tied candidates MUST share a rank or tau-b cannot see the tie.
    """
    out, pos = {}, 1
    for cl in classes:
        r = pos + (len(cl) - 1) / 2
        for c in cl:
            out[c] = r
        pos += len(cl)
    return out


def score_anchor_preorder(classes, anchor, D, rank1_is_closest=True):
    rank_of = _class_ranks(classes)
    a = _iid(anchor)
    cands, hr, dist = [], [], []
    for cl in classes:
        for c in cl:
            ci = _iid(c)
            try:
                v = _dist(D, a, ci)
            except (KeyError, IndexError):
                v = np.nan
            if np.isfinite(v):
                cands.append(ci)
                hr.append(rank_of[c])
                dist.append(v)

    n = len(cands)
    out = {"n_candidates": sum(len(c) for c in classes), "n_usable": n,
           "n_dropped": sum(len(c) for c in classes) - n,
           "n_classes": len(classes)}
    if n < 2:
        return {**out, "kendall_tau_b": np.nan, "spearman": np.nan,
                "pairwise_agreement": np.nan, "n_concordant": 0, "n_discordant": 0,
                "n_human_tied_pairs": 0, "n_model_tied_pairs": 0,
                "n_pairs_excluded": 0, "top1_hit": np.nan, "ndcg": np.nan,
                "model_order": cands}

    hr = np.asarray(hr, float)
    ms = np.asarray(dist, float)
    if not rank1_is_closest:
        ms = -ms

    tau, conc, disc = _kendall_tau_b(hr, ms)
    rho = _spearman(hr, ms)
    n_pairs = n * (n - 1) // 2
    # a pair leaves conc/disc if EITHER side is tied; keep the two apart, since
    # model-side ties (identical distances) mean something quite different
    n_human_tied = int(sum(1 for i, j in combinations(range(n), 2) if hr[i] == hr[j]))
    n_model_tied = int(sum(1 for i, j in combinations(range(n), 2) if ms[i] == ms[j]))
    model_order = [cands[i] for i in np.argsort(ms, kind="mergesort")]

    # relevance is per CLASS, so tied candidates are equally relevant
    maxr = hr.max()
    rel = {c: (maxr - r + 1) for c, r in zip(cands, hr)}
    ndcg = _dcg([rel[c] for c in model_order]) / _dcg(sorted(rel.values(), reverse=True))

    top_class = {_iid(c) for c in classes[0]}
    return {**out,
            "kendall_tau_b": tau,
            "spearman": rho,
            "pairwise_agreement": (conc / (conc + disc)) if (conc + disc) else np.nan,
            "n_concordant": conc, "n_discordant": disc,
            "n_human_tied_pairs": n_human_tied,
            "n_model_tied_pairs": n_model_tied,
            "n_pairs_excluded": n_pairs - conc - disc,
            "top1_hit": float(model_order[0] in top_class),
            "ndcg": ndcg,
            "model_order": model_order}


def compare_preorders(preorders, matrices, anchor_col="anchor",
                      rank1_is_closest=True, only=None):
    """
    Same shape of output as compare_orders, so the two tables sit side by side.

    only : None (all anchors), 'strict', 'preorder', or 'recovered' -- handy for
           checking that adding the recovered anchors does not move the ranking.
    """
    sel = preorders
    if only == "strict":
        sel = sel[sel["kind"] == "strict"]
    elif only == "preorder":
        sel = sel[sel["kind"] == "preorder"]
    elif only == "recovered":
        sel = sel[sel["recovered"]]

    rows = []
    for name, D in matrices.items():
        for _, r in sel.iterrows():
            m = score_anchor_preorder(r["classes"], r[anchor_col], D, rank1_is_closest)
            m.update(model=name, anchor=r[anchor_col], kind=r["kind"],
                     recovered=r["recovered"], human_classes=r["classes"])
            rows.append(m)

    per_anchor = pd.DataFrame(rows)
    g = per_anchor.groupby("model", sort=False)
    summary = pd.DataFrame({
        "n_anchors": g.size(),
        "mean_kendall_tau_b": g["kendall_tau_b"].mean(),
        "median_kendall_tau_b": g["kendall_tau_b"].median(),
        "mean_spearman": g["spearman"].mean(),
        "mean_ndcg": g["ndcg"].mean(),
        "top1_accuracy": g["top1_hit"].mean(),
        "pooled_pairwise_agreement": g["n_concordant"].sum()
        / (g["n_concordant"].sum() + g["n_discordant"].sum()),
        "n_human_tied_pairs": g["n_human_tied_pairs"].sum(),
        "n_model_tied_pairs": g["n_model_tied_pairs"].sum(),
    }).sort_values("pooled_pairwise_agreement", ascending=False)

    return per_anchor.reset_index(drop=True), summary