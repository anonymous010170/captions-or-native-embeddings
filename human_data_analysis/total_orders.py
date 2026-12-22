"""
Build a total order over candidates for each anchor from partial rankings.

Pipeline
--------
1. Each row = one round: `user_order` is a ranking of 4 candidates (rank 1 = best).
   That gives C(4,2) = 6 pairwise comparisons.
2. Comparisons are pooled per anchor -> win matrix.
3. Preference graph: edge a -> b iff a beat b strictly more often than b beat a.
4. If the graph is acyclic AND its topological order is unique, that order is the
   total order for that anchor. Otherwise the anchor is reported as a failure with
   the reason(s).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from itertools import combinations

import pandas as pd

# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #


def _parse_order(cell, candidate_key="data_id"):
    """['data_id', ...] best -> worst, from a list-of-dicts (or its string repr)."""
    if isinstance(cell, str):
        cell = ast.literal_eval(cell)
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    items = sorted(cell, key=lambda d: int(d["rank"]))
    return [str(d[candidate_key]) for d in items]


# --------------------------------------------------------------------------- #
# graph helpers (no networkx dependency)
# --------------------------------------------------------------------------- #


def _natkey(x):
    """Sort ids numerically when they look like numbers ('2' before '30')."""
    s = str(x)
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s)


def _sccs(nodes, adj):
    """Kosaraju. Returns list of strongly connected components (lists of nodes)."""
    radj = {n: [] for n in nodes}
    for u in nodes:
        for v in adj[u]:
            radj[v].append(u)

    visited, order = set(), []
    for start in nodes:  # iterative DFS, post-order
        if start in visited:
            continue
        stack = [(start, iter(adj[start]))]
        visited.add(start)
        while stack:
            node, it = stack[-1]
            for nxt in it:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, iter(adj[nxt])))
                    break
            else:
                order.append(node)
                stack.pop()

    seen, comps = set(), []
    for node in reversed(order):
        if node in seen:
            continue
        comp, stack = [], [node]
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for prev in radj[cur]:
                if prev not in seen:
                    seen.add(prev)
                    stack.append(prev)
        comps.append(comp)
    return comps


def _unique_topological_sort(nodes, adj):
    """
    Kahn's algorithm with a uniqueness check.

    Returns (order, status) where status is one of
    'unique', 'ambiguous' (>1 source at some step), 'cycle'.
    """
    indeg = {n: 0 for n in nodes}
    for u in nodes:
        for v in adj[u]:
            indeg[v] += 1

    order, ambiguous = [], False
    available = sorted((n for n in nodes if indeg[n] == 0), key=_natkey)
    while available:
        if len(available) > 1:
            ambiguous = True
        cur = available.pop(0)
        order.append(cur)
        for v in adj[cur]:
            indeg[v] -= 1
            if indeg[v] == 0:
                available.append(v)
        available.sort(key=_natkey)

    if len(order) < len(nodes):
        return order, "cycle"
    return order, ("ambiguous" if ambiguous else "unique")


def _transitive_closure(nodes, adj):
    """reach[u] = set of nodes strictly below u (u preferred over them)."""
    reach = {}

    def dfs(u):
        if u in reach:
            return reach[u]
        reach[u] = set()  # guards against cycles
        acc = set()
        for v in adj[u]:
            acc.add(v)
            acc |= dfs(v)
        reach[u] = acc
        return acc

    for n in nodes:
        dfs(n)
    return reach


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_total_orders(
    df,
    anchor_col="anchor_id",
    order_col="user_order",
    candidate_key="data_id",
    round_to_anchor=None,
    round_col="round_id",
    require_direct_comparisons=False,
    max_reported_pairs=20,
    allowed_candidates=None,          # NEW: {anchor: set(ids)} or None = use everything
    include_unseen_candidates=True,   # NEW: allowed ids never compared still count as nodes
):
    """
    Parameters
    ----------
    df : DataFrame with one row per submitted round.
    anchor_col : column identifying the anchor. If it is missing from `df`,
        pass `round_to_anchor` (a dict / Series mapping round_id -> anchor).
    order_col : 'user_order' (use 'presented_order' only for sanity checks).
    require_direct_comparisons : if True, every pair of candidates must have been
        compared head-to-head with a strict winner. If False (default), pairs
        whose order follows transitively from other comparisons are accepted.
    max_reported_pairs : truncation for the pair lists in the failures table.

    Returns
    -------
    orders_df   : anchor, n_rounds, n_candidates, total_order (best->worst), ...
    failures_df : anchor, reason, cycles, tied_pairs, uncompared_pairs, ...
    details     : {anchor: {'wins':…, 'candidates':…, 'edges':…}} for inspection.
    """
    work = df.copy()

    if anchor_col not in work.columns:
        if round_to_anchor is None:
            raise KeyError(
                f"'{anchor_col}' not in df and no round_to_anchor mapping given. "
                "Provide the anchor per round."
            )
        work[anchor_col] = work[round_col].map(dict(round_to_anchor))
        if work[anchor_col].isna().any():
            missing = work.loc[work[anchor_col].isna(), round_col].unique().tolist()
            raise KeyError(f"no anchor for round_id(s): {missing}")

    # ---- 1. pairwise wins ------------------------------------------------- #
    wins = defaultdict(lambda: defaultdict(int))          # anchor -> (a,b) -> count
    candidates = defaultdict(set)                          # anchor -> {ids}
    n_rounds = defaultdict(int)
    n_comparisons = defaultdict(int)

    for _, row in work.iterrows():
        anchor = row[anchor_col]
        ranking = _parse_order(row[order_col], candidate_key)
        if allowed_candidates is not None:
            allowed = allowed_candidates.get(anchor, set())
            ranking = [c for c in ranking if c in allowed]   # keeps relative order
        if len(ranking) < 2:
            continue
        n_rounds[anchor] += 1
        candidates[anchor].update(ranking)
        for i, better in enumerate(ranking):
            for worse in ranking[i + 1:]:
                if better == worse:
                    continue
                wins[anchor][(better, worse)] += 1
                n_comparisons[anchor] += 1

    if allowed_candidates is not None and include_unseen_candidates:
        for anchor in work[anchor_col].unique():
            if anchor in allowed_candidates:
                candidates[anchor].update(allowed_candidates[anchor])

    # ---- 2. graph per anchor --------------------------------------------- #
    order_rows, failure_rows, details = [], [], {}

    for anchor in sorted(candidates, key=_natkey):
        nodes = sorted(candidates[anchor], key=_natkey)
        w = wins[anchor]
        adj = {n: [] for n in nodes}
        tied, uncompared, edges = [], [], []

        for a, b in combinations(nodes, 2):
            ab, ba = w.get((a, b), 0), w.get((b, a), 0)
            if ab == 0 and ba == 0:
                uncompared.append((a, b))
            elif ab > ba:
                adj[a].append(b)
                edges.append((a, b, ab, ba))
            elif ba > ab:
                adj[b].append(a)
                edges.append((b, a, ba, ab))
            else:
                tied.append((a, b, ab))          # equal number of wins each way

        details[anchor] = {
            "candidates": nodes,
            "wins": {k: v for k, v in w.items()},
            "edges": edges,
        }

        order, status = _unique_topological_sort(nodes, adj)

        # ---- 3. classify -------------------------------------------------- #
        reasons = []
        cycles = []
        if status == "cycle":
            cycles = [sorted(c, key=_natkey) for c in _sccs(nodes, adj) if len(c) > 1]
            reasons.append("cycle")

        undetermined = []
        if status != "cycle":
            reach = _transitive_closure(nodes, adj)
            for a, b in combinations(nodes, 2):
                if b not in reach[a] and a not in reach[b]:
                    undetermined.append((a, b))
            if undetermined:
                reasons.append("incomparable")

        if tied:
            reasons.append("tied_pair")
        if require_direct_comparisons and uncompared:
            reasons.append("missing_direct_comparison")

        ok = status == "unique" and not (require_direct_comparisons and uncompared)
        # a tie that did not break the unique order is only a warning
        if ok:
            order_rows.append(
                {
                    "anchor": anchor,
                    "n_rounds": n_rounds[anchor],
                    "n_candidates": len(nodes),
                    "n_comparisons": n_comparisons[anchor],
                    "total_order": order,                       # best -> worst
                    "rank_of": {c: i + 1 for i, c in enumerate(order)},
                    "n_transitive_only_pairs": len(uncompared),
                    "n_tied_pairs": len(tied),
                }
            )
        else:
            failure_rows.append(
                {
                    "anchor": anchor,
                    "n_rounds": n_rounds[anchor],
                    "n_candidates": len(nodes),
                    "n_comparisons": n_comparisons[anchor],
                    "reason": "+".join(reasons) if reasons else "ambiguous",
                    "n_cycles": len(cycles),
                    "cycles": cycles[:max_reported_pairs],
                    "n_incomparable_pairs": len(undetermined),
                    "incomparable_pairs": undetermined[:max_reported_pairs],
                    "n_tied_pairs": len(tied),
                    "tied_pairs": tied[:max_reported_pairs],
                    "n_uncompared_pairs": len(uncompared),
                    "uncompared_pairs": uncompared[:max_reported_pairs],
                    "partial_order": order,   # empty-ish / truncated when cyclic
                }
            )

    orders_df = pd.DataFrame(order_rows)
    failures_df = pd.DataFrame(failure_rows)
    return orders_df, failures_df, details


def win_matrix(details, anchor):
    """Square DataFrame of head-to-head wins for one anchor (rows beat columns)."""
    nodes = details[anchor]["candidates"]
    m = pd.DataFrame(0, index=nodes, columns=nodes, dtype=int)
    for (a, b), c in details[anchor]["wins"].items():
        m.loc[a, b] = c
    return m
