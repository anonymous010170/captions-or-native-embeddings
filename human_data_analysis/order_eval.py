"""
Compare human total orders (from build_total_orders) against embedding distance
matrices, and visualise the preference graph for a single anchor.

Convention assumed everywhere: in `total_order` the FIRST element is rank 1 =
the candidate the annotators judged closest / most similar to the anchor, so it
should have the SMALLEST distance in D[anchor, candidate]. If your rank 1 means
"least similar", pass rank1_is_closest=False.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# small utils
# --------------------------------------------------------------------------- #


def _iid(x):
    """Candidate / anchor ids are strings in the orders df but ints elsewhere."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return x


def _dist(D, i, j):
    """Works for numpy arrays and DataFrames (label-based for the latter)."""
    if isinstance(D, pd.DataFrame):
        return float(D.loc[i, j])
    return float(np.asarray(D)[i, j])


def _avg_ranks(values):
    """Ranks 1..n, ties get the average rank (needed for tau-b / spearman)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _kendall_tau_b(x, y):
    n = len(x)
    conc = disc = tx = ty = 0
    for i, j in combinations(range(n), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        s = np.sign(dx) * np.sign(dy)
        if dx == 0 and dy == 0:
            tx += 1
            ty += 1
        elif dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif s > 0:
            conc += 1
        else:
            disc += 1
    n0 = n * (n - 1) / 2
    denom = np.sqrt((n0 - tx) * (n0 - ty))
    tau = (conc - disc) / denom if denom > 0 else np.nan
    return tau, conc, disc


def _spearman(x, y):
    rx, ry = _avg_ranks(np.asarray(x, float)), _avg_ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _dcg(gains):
    gains = np.asarray(gains, float)
    return float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))


# --------------------------------------------------------------------------- #
# 1. human order vs. one distance matrix
# --------------------------------------------------------------------------- #


def score_anchor(order, anchor, D, rank1_is_closest=True):
    """
    Score one anchor's human total order against one distance matrix.
    `order` is the list of candidate ids, best -> worst.
    Returns a dict of metrics (np.nan-filled if too few usable candidates).
    """
    a = _iid(anchor)
    cands, dists = [], []
    for c in order:
        c = _iid(c)
        try:
            d = _dist(D, a, c)
        except (KeyError, IndexError):
            d = np.nan
        if np.isfinite(d):
            cands.append(c)
            dists.append(d)

    n = len(cands)
    out = {
        "n_candidates": len(order),
        "n_usable": n,
        "n_dropped": len(order) - n,
    }
    if n < 2:
        out.update(kendall_tau=np.nan, spearman=np.nan, pairwise_agreement=np.nan,
                   n_concordant=0, n_discordant=0, top1_hit=np.nan,
                   ndcg=np.nan, model_order=cands)
        return out

    human_rank = np.arange(1, n + 1, dtype=float)          # 1 = best
    model_score = np.asarray(dists, float)
    if not rank1_is_closest:
        model_score = -model_score
    # agreement <=> human rank increases as distance increases
    tau, conc, disc = _kendall_tau_b(human_rank, model_score)
    rho = _spearman(human_rank, model_score)

    model_order = [cands[i] for i in np.argsort(model_score, kind="mergesort")]
    # NDCG with exponentially decaying relevance from the human order
    rel = {c: n - i for i, c in enumerate(cands)}          # best gets n, worst 1
    ndcg = _dcg([rel[c] for c in model_order]) / _dcg([rel[c] for c in cands])

    out.update(
        kendall_tau=tau,
        spearman=rho,
        pairwise_agreement=(conc / (conc + disc)) if (conc + disc) else np.nan,
        n_concordant=conc,
        n_discordant=disc,
        top1_hit=float(model_order[0] == cands[0]),
        ndcg=ndcg,
        model_order=model_order,
    )
    return out


def compare_orders(
    orders_df,
    matrices,
    anchor_col="anchor",
    order_col="total_order",
    rank1_is_closest=True,
):
    """
    orders_df : the `orders` frame from build_total_orders (only anchors that got
                a total order are in there, which is what you asked for).
    matrices  : {'jina': D_jina, 'dino': D_dino, ...} numpy arrays or DataFrames.

    Returns (per_anchor, summary):
      per_anchor : long frame, one row per (model, anchor), with tau / rho /
                   pairwise agreement / ndcg / top1 and the model's own ordering.
      summary    : one row per model; `pooled_pairwise_agreement` is computed over
                   all pairs of all anchors at once (not a mean of means), which
                   is the number I'd lead with when anchors have different sizes.
    """
    rows = []
    for name, D in matrices.items():
        for _, r in orders_df.iterrows():
            m = score_anchor(r[order_col], r[anchor_col], D, rank1_is_closest)
            m["model"] = name
            m["anchor"] = r[anchor_col]
            m["human_order"] = list(r[order_col])
            rows.append(m)

    per_anchor = pd.DataFrame(rows)
    cols = ["model", "anchor", "n_candidates", "n_usable", "n_dropped",
            "kendall_tau", "spearman", "pairwise_agreement", "ndcg",
            "n_concordant", "n_discordant", "top1_hit", "human_order", "model_order"]
    per_anchor = per_anchor[cols]

    g = per_anchor.groupby("model", sort=False)
    summary = pd.DataFrame({
        "n_anchors": g.size(),
        "mean_kendall_tau": g["kendall_tau"].mean(),
        "median_kendall_tau": g["kendall_tau"].median(),
        "mean_spearman": g["spearman"].mean(),
        "mean_ndcg": g["ndcg"].mean(),
        "top1_accuracy": g["top1_hit"].mean(),
        "pooled_pairwise_agreement": g["n_concordant"].sum()
        / (g["n_concordant"].sum() + g["n_discordant"].sum()),
        "n_dropped_pairs_total": g["n_dropped"].sum(),
    }).sort_values("pooled_pairwise_agreement", ascending=False)

    return per_anchor.reset_index(drop=True), summary


def most_discordant_anchors(per_anchor, model, k=10):
    """Anchors where a given model disagrees most with the humans."""
    sub = per_anchor[per_anchor["model"] == model]
    return sub.nsmallest(k, "kendall_tau")[
        ["anchor", "kendall_tau", "pairwise_agreement", "human_order", "model_order"]
    ]


# --------------------------------------------------------------------------- #
# 2. picture of one anchor
# --------------------------------------------------------------------------- #


def _graph_pieces(details, anchor):
    """(nodes, edges, tied, uncompared) for one anchor, from build_total_orders."""
    if anchor not in details:                      # int vs str key mismatch
        match = [k for k in details if str(k) == str(anchor)]
        if not match:
            raise KeyError(f"anchor {anchor!r} not in details")
        anchor = match[0]
    d = details[anchor]
    nodes = list(d["candidates"])
    w = d["wins"]
    tied, uncompared = [], []
    for a, b in combinations(nodes, 2):
        ab, ba = w.get((a, b), 0), w.get((b, a), 0)
        if ab == 0 and ba == 0:
            uncompared.append((a, b))
        elif ab == ba:
            tied.append((a, b))
    return nodes, list(d["edges"]), tied, uncompared


def plot_anchor(
    anchor,
    details,
    sd=None,
    orders_df=None,
    failures_df=None,
    D=None,
    model_name="model",
    thumb=110,
    reduce_edges=True,
    figsize=(15, 9),
    show_uncompared=True,
    dont_draw_order=False,
    anchor_size=0.075,
    legend_fontsize=8,
    edge_label_fontsize=7,
    node_img_size=70,
    edge_rad=0.12,
    same_row_rad=0.25,
    strip_fontsize=15,
):
    """
    Draw one anchor: the preference graph on top (image nodes, left to right in
    ranked order), the ordered candidate images below it, column-aligned with
    the graph.

    anchor      : anchor id.
    details     : third return value of build_total_orders.
    sd          : StimuliDataset; images are taken from sd.no_bg_images.
    orders_df / failures_df : optional, used for the title and the ordering when
                  the anchor has a total order / to label the failure reason.
    D           : optional distance matrix; if given, a second image row shows
                  the model's ordering for visual comparison.
    dont_draw_order : if True, the human-order image strip is not drawn (the
                  order is still used to lay out the graph, and the anchor
                  thumbnail is still shown). The order status / failure reason
                  is moved into the figure title.
    anchor_size : width of the anchor thumbnail, as a fraction of figure width.
    legend_fontsize / edge_label_fontsize : font sizes of the graph legend and
                  of the "wins-losses" labels on the arcs.
    node_img_size : side of the image nodes in the graph, in points. Arrow
                  margins are derived from it so arrowheads stop at the frame.
    edge_rad    : curvature of the graph edges (0 = straight). Labels follow
                  the same curve (needs networkx >= 3.2; older versions fall
                  back to straight edges so labels stay on them).
    same_row_rad : curvature for edges joining two nodes on the same row of the
                  zigzag layout; they bend outward so they don't run under the
                  images in between.
    thumb       : max side of the strip thumbnails, in points; they shrink
                  automatically to fit the column width and row height.
    strip_fontsize : font size of the "#k  name" labels under the strip images.

    Candidates and the anchor are labelled with sd.names[id] when available
    (falls back to the id).

    Red thick edges = inside a cycle. Orange dashed = tied pair (no winner).
    Grey dotted = never compared head-to-head.
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    nodes, edges, tied, uncompared = _graph_pieces(details, anchor)

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for a, b, wab, wba in edges:
        G.add_edge(a, b, weight=wab - wba, label=f"{wab}-{wba}")

    cyclic_nodes, cycle_edges = set(), set()
    sccs = [c for c in nx.strongly_connected_components(G) if len(c) > 1]
    for c in sccs:
        cyclic_nodes |= set(c)
        cycle_edges |= {(u, v) for u, v in G.edges() if u in c and v in c}

    # ---- human order (total, or best effort for a failed anchor) ---------- #
    # Always computed: the graph layout below relies on it.
    human_order = None
    if orders_df is not None and len(orders_df):
        hit = orders_df[orders_df["anchor"].astype(str) == str(anchor)]
        if len(hit):
            human_order = list(hit.iloc[0]["total_order"])
    if human_order is None:
        if sccs:
            human_order = sorted(nodes, key=lambda n: -G.out_degree(n))   # copeland-ish
        else:
            human_order = list(nx.topological_sort(G))

    reason = "total order"
    if failures_df is not None and len(failures_df):
        hit = failures_df[failures_df["anchor"].astype(str) == str(anchor)]
        if len(hit):
            reason = hit.iloc[0]["reason"] + "  (order below is only indicative)"

    # ---- drawing edges: thin out with a transitive reduction -------------- #
    draw_G = G
    if reduce_edges and not sccs:
        draw_G = nx.transitive_reduction(G)
        for u, v in draw_G.edges():
            draw_G[u][v].update(G[u][v])

    # ---- figure layout ---------------------------------------------------- #
    n_img_rows = (not dont_draw_order) + (D is not None)
    fig = plt.figure(figsize=figsize)
    # graph on top (row 0), image strips below it (rows 1..n_img_rows).
    # Margins are set here (not with subplots_adjust at the end) so the strips
    # can measure their final size and fit the thumbnails to it.
    gs = fig.add_gridspec(1 + n_img_rows, 1, height_ratios=[2.6] + [1] * n_img_rows,
                          hspace=0.25, left=0.10, right=0.98, top=0.95, bottom=0.03)
    n_cols = max(len(nodes), 1)

    def img_of(i):
        if sd is None:
            return None
        return sd.no_bg_images.get(_iid(i))

    def name_of(i):
        if sd is None:
            return str(i)
        try:
            return str(sd.names[_iid(i)])
        except (KeyError, IndexError, TypeError, AttributeError):
            return str(i)

    def draw_strip(ax, ids, title, highlight=()):
        from matplotlib.transforms import blended_transform_factory
        ax.set_title(title, loc="center", fontsize=18)
        # same x range as the graph, so column k sits under graph column k
        ax.set_xlim(-0.6, n_cols - 0.4)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # fit thumbnails to the space available (in points): never wider than
        # a column, never taller than the row minus room for the name below
        bb = ax.get_position()
        fig_w, fig_h = fig.get_size_inches()
        col_pt = bb.width * fig_w * 72 / (n_cols + 0.2)
        row_pt = bb.height * fig_h * 72
        # "#k" and the name on two lines; shrink the font if the longest name
        # would spill into the next column (~0.6 em per character)
        longest = max([len(name_of(c)) for c in ids] + [4])
        fs = min(strip_fontsize, 0.95 * col_pt / (0.6 * longest))
        label_pt = fs * 2.6
        t = int(max(10, min(thumb, 0.88 * col_pt - 8, row_pt - label_pt - 14)))

        # x in data units (columns), y in axes fraction: images hang from the top
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        yc = 1 - (t / 2 + 5) / row_pt
        for k, cid in enumerate(ids):
            im = img_of(cid)
            if im is not None:
                ax.add_artist(AnnotationBbox(
                    OffsetImage(np.asarray(im.convert("RGBA").resize((t, t))),
                                zoom=1.0),
                    (k, yc), xycoords=trans, frameon=True,
                    bboxprops=dict(edgecolor="crimson" if cid in highlight else "0.7",
                                   linewidth=2.2 if cid in highlight else 0.8)))
            # name just under the image
            ax.annotate(f"#{k + 1}\n{name_of(cid)}", (k, yc), xycoords=trans,
                        xytext=(0, -(t / 2 + 7)), textcoords="offset points",
                        ha="center", va="top", fontsize=fs, linespacing=1.1)


    # ---- graph ------------------------------------------------------------ #
    axg = fig.add_subplot(gs[0])
    axg.axis("off")
    if sccs:
        pos = nx.spring_layout(G, seed=0, k=1.3)
        #axg.set_title(f"preference graph — {len(sccs)} cycle(s) in red", loc="left")
    else:
        rank = {c: i for i, c in enumerate(human_order)}
        pos = {n: (rank[n], 0.38 * ((-1) ** rank[n])) for n in nodes}
        # axg.set_title("preference graph (transitive reduction, left = preferred)"
        #               if reduce_edges else "preference graph (left = preferred)",
        #               loc="left")

    # Image nodes are square boxes of node_img_size points (+ frame padding).
    # networkx margins are circular, so use the half-diagonal of the box: this
    # keeps arrowheads outside the image whatever direction the edge comes from.
    half_diag = (node_img_size / 2 + 4) * 1.42
    margins = dict(min_source_margin=half_diag, min_target_margin=half_diag + 2)

    # Labels can follow curved edges only in networkx >= 3.2; otherwise draw
    # straight edges so labels (placed on the straight segment) sit on them.
    try:
        import inspect
        curved_labels = "connectionstyle" in inspect.signature(
            nx.draw_networkx_edge_labels).parameters
    except (TypeError, ValueError):
        curved_labels = False
    base_rad = edge_rad if curved_labels else 0.0

    def rad_of(u, v):
        """Curvature per edge. In the zigzag layout an edge between two nodes
        on the same row would run straight through the node(s) in between
        (hiding its label under an image), so bend it away from the other row."""
        if sccs or not curved_labels:
            return base_rad
        (x1, y1), (x2, y2) = pos[u], pos[v]
        if y1 == y2 and abs(x2 - x1) > 1:
            # arc3 bends to the right of the u->v direction for rad > 0
            return -np.sign(y1) * np.sign(x2 - x1) * same_row_rad
        return base_rad

    # group edges by curvature: networkx takes one connectionstyle per call
    def by_rad(edgelist):
        groups = {}
        for u, v in edgelist:
            groups.setdefault(round(float(rad_of(u, v)), 4), []).append((u, v))
        return groups

    normal = [e for e in draw_G.edges() if e not in cycle_edges]
    for r, el in by_rad(normal).items():
        widths = [1.0 + 0.9 * abs(draw_G[u][v].get("weight", 1)) for u, v in el]
        nx.draw_networkx_edges(draw_G, pos, ax=axg, edgelist=el, width=widths,
                               edge_color="0.35", arrowsize=18,
                               connectionstyle=f"arc3,rad={r}", **margins)
    for r, el in by_rad(cycle_edges).items():
        nx.draw_networkx_edges(G, pos, ax=axg, edgelist=el, width=3.0,
                               edge_color="crimson", arrowsize=22,
                               connectionstyle=f"arc3,rad={r}", **margins)
    if tied:
        nx.draw_networkx_edges(nx.Graph(tied), pos, ax=axg, edgelist=tied,
                               style="dashed", edge_color="darkorange", width=2.0,
                               arrows=False)
    if show_uncompared and uncompared:
        nx.draw_networkx_edges(nx.Graph(uncompared), pos, ax=axg, edgelist=uncompared,
                               style="dotted", edge_color="0.75", width=1.2,
                               arrows=False)

    labelled = [(u, v) for u, v, d in draw_G.edges(data=True) if "label" in d]
    for r, el in by_rad(labelled).items():
        label_kw = dict(connectionstyle=f"arc3,rad={r}") if curved_labels else {}
        nx.draw_networkx_edge_labels(
            draw_G, pos, ax=axg, font_size=edge_label_fontsize, label_pos=0.5,
            edge_labels={(u, v): draw_G[u][v]["label"] for u, v in el},
            **label_kw)

    for n in nodes:
        im = img_of(n)
        if im is None:
            nx.draw_networkx_nodes(G, pos, ax=axg, nodelist=[n], node_size=900,
                                   node_color="crimson" if n in cyclic_nodes else "#8ab4f8")
        else:
            axg.add_artist(AnnotationBbox(
                OffsetImage(np.asarray(im.convert("RGBA").resize((node_img_size, node_img_size)))),
                pos[n], frameon=True,
                bboxprops=dict(edgecolor="crimson" if n in cyclic_nodes else "0.6",
                               linewidth=2.5 if n in cyclic_nodes else 0.8)))
        # axg.text(pos[n][0], pos[n][1] - 0.28, name_of(n), ha="center", fontsize=8)

    axg.margins(0.15)
    if not sccs:
        # align graph columns with the strip columns below
        axg.set_xlim(-0.6, n_cols - 0.4)

    handles = [Line2D([], [], color="0.35", lw=2, label="a preferred to b"),
               Line2D([], [], color="crimson", lw=3, label="edge inside a cycle"),
               Line2D([], [], color="darkorange", lw=2, ls="--", label="tie (no winner)"),
               Line2D([], [], color="0.75", lw=1.2, ls=":", label="never compared")]
    # legend in the left margin, under the anchor, so it never covers a node
    axg.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.0, 0.0),
               fontsize=legend_fontsize, frameon=False, borderaxespad=0.2)

    anchor_img = img_of(anchor)
    if anchor_img is not None:
        axa = fig.add_axes([0.005, 0.98 - anchor_size * 1.4,
                            anchor_size, anchor_size * 1.4])
        axa.imshow(np.asarray(anchor_img.convert("RGBA")))
        axa.set_xticks([]); axa.set_yticks([])
        for sp in axa.spines.values():
            sp.set_edgecolor("black")
        axa.set_xlabel("Anchor", fontsize=25, labelpad=1)

    title = f"anchor {name_of(anchor)}   |   {len(nodes)} candidates"
    if dont_draw_order:
        title += f"   |   {reason}"
    # fig.suptitle(title, x=0.09, ha="left", fontsize=13)
    
    # ---- image strips, below the graph ----------------------------------- #
    row = 1
    if not dont_draw_order:
        ax0 = fig.add_subplot(gs[row])
        draw_strip(ax0, human_order, f"Total order",
                   highlight=cyclic_nodes)
        row += 1

    if D is not None:
        a = _iid(anchor)
        model_order = sorted(nodes, key=lambda c: _dist(D, a, _iid(c)))
        ax1 = fig.add_subplot(gs[row])
        draw_strip(ax1, model_order, f"{model_name} order (closest → farthest)")
    return fig