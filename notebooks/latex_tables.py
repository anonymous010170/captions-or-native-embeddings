import math
import re
from collections import defaultdict

import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PREFIX_RE = re.compile(r"^.*?captions_")                     # T2I_COCO_captions_, I2T_inverted_COCO_captions_, ...
_SUFFIX_RE = re.compile(r"(?:_cost_computed|_promptv\d+)+$")  # trailing run tags, in any order
_PROVIDER_RE = re.compile(r"^(?:ollama)[-_]")                 # serving-backend prefix


def clean_model_name(name):
    """Strip task/dataset prefix, run-tag suffixes and provider prefix."""
    name = str(name)
    name = _PREFIX_RE.sub("", name)
    name = _SUFFIX_RE.sub("", name)
    name = _PROVIDER_RE.sub("", name)
    return name


def latex_escape(s):
    """Escape characters that break LaTeX in text mode."""
    s = str(s)
    for char, repl in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]:
        s = s.replace(char, repl)
    return s


def _make_display_name(abbreviations, clean_names):
    """
    Build a label formatter used for row labels AND column headers.
    Abbreviations may be keyed by the raw or the cleaned name and are used
    verbatim (so they can contain LaTeX); everything else is escaped.
    """
    def display_name(raw):
        name = clean_model_name(raw) if clean_names else str(raw)
        if raw in abbreviations:
            return str(abbreviations[raw])
        if name in abbreviations:
            return str(abbreviations[name])
        return latex_escape(name)
    return display_name


# ---------------------------------------------------------------------------
# Delta table
# ---------------------------------------------------------------------------

def export_latex_delta_table(
    df,
    abbreviations=None,
    decimals=1,
    positive_color="good",
    negative_color="bad",
    clean_names=True,
):
    """
    Export a MultiIndex dataframe of deltas to a LaTeX table using nicematrix.
    Positive cells are bold and colored with positive_color, others with
    negative_color.

    Row index:
    level 0 = dense model
    level 1 = sparse model

    If clean_names is True, row labels and column headers such as
    'T2I_COCO_captions_ollama-qwen3.5-9b_cost_computed' become 'qwen3.5-9b'.
    """
    if abbreviations is None:
        abbreviations = {}
    display_name = _make_display_name(abbreviations, clean_names)

    cols = list(df.columns)
    colspec = "ll" + "r" * len(cols)

    # Color commands executed BEFORE the table draws
    code_before = [r"\CodeBefore"]
    table_body = []

    table_body.append(r"\toprule")
    header = "Dense & Sparse & " + " & ".join(display_name(c) for c in cols) + r" \\"
    table_body.append(header)
    table_body.append(r"\midrule")

    grouped = defaultdict(list)
    for (dense, sparse), row in df.iterrows():
        grouped[dense].append((sparse, row))

    row_idx = 2  # Row 1 is the header; data starts at row 2

    for dense, rows in grouped.items():
        dense_name = display_name(dense)

        for i, (sparse, row) in enumerate(rows):
            sparse_name = display_name(sparse)

            vals = []
            for j, v in enumerate(row):
                col_idx = j + 3  # Dense is col 1, Sparse is col 2

                if pd.isna(v):
                    vals.append("-")
                    continue

                value = f"{v:+.{decimals}f}"
                if v > 0:
                    code_before.append(
                        rf"  \cellcolor{{{positive_color}}}{{{row_idx}-{col_idx}}}"
                    )
                    vals.append(rf"\textbf{{{value}}}")
                else:
                    code_before.append(
                        rf"  \cellcolor{{{negative_color}}}{{{row_idx}-{col_idx}}}"
                    )
                    vals.append(value)

            dense_cell = rf"\Block{{{len(rows)}-1}}{{{dense_name}}}" if i == 0 else ""
            line = dense_cell + " & " + sparse_name + " & " + " & ".join(vals) + r" \\"
            table_body.append(line)
            row_idx += 1

        # Full \midrule so the line fully caps the colored backgrounds
        table_body.append(r"\midrule")

    # Remove final midrule so the bottomrule sits cleanly
    table_body.pop()
    code_before.append(r"\Body")

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{NiceTabular}}{{{colspec}}}[cell-space-limits=3pt]",
    ]
    # Exact order: \CodeBefore -> \Body -> contents
    lines.extend(code_before)
    lines.extend(table_body)
    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standard table
# ---------------------------------------------------------------------------

def export_latex_standard_table(
    df,
    abbreviations=None,
    decimals=3,
    drop_column=None,  # None, "dense", or "sparse"
    clean_names=True,
):
    """
    Export a dataframe (single or MultiIndex) to a LaTeX table using
    nicematrix. Bolds the top value in each column.

    Parameters
    ----------
    drop_column : str or None
        - None: keep both Dense and Sparse columns (default)
        - "dense": drop the Dense column, keep Sparse
        - "sparse": drop the Sparse column, keep Dense
    clean_names : bool
        If True, reduce row labels and column headers to the bare model name.
    """
    if abbreviations is None:
        abbreviations = {}
    if drop_column not in (None, "dense", "sparse"):
        raise ValueError('drop_column must be one of None, "dense", "sparse"')

    display_name = _make_display_name(abbreviations, clean_names)

    show_dense = drop_column != "dense"
    show_sparse = drop_column != "sparse"

    cols = list(df.columns)
    n_label_cols = int(show_dense) + int(show_sparse)
    colspec = "l" * n_label_cols + "r" * len(cols)

    # Top value per column
    col_top1 = {}
    for c in cols:
        s = df[c].dropna()
        col_top1[c] = s.max() if len(s) > 0 else None

    table_body = [r"\toprule"]

    header_labels = []
    if show_dense:
        header_labels.append("Dense")
    if show_sparse:
        header_labels.append("Sparse")
    header = " & ".join(header_labels + [display_name(c) for c in cols]) + r" \\"
    table_body.append(header)
    table_body.append(r"\midrule")

    # Handle single-level or multi-level indices
    grouped = defaultdict(list)
    for idx, row in df.iterrows():
        if not isinstance(idx, tuple):
            idx = (idx, None)
        dense = idx[0]
        sparse = idx[1] if len(idx) > 1 else None
        grouped[dense].append((sparse, row))

    def is_missing(x):
        return x is None or (not isinstance(x, str) and pd.isna(x)) or str(x) in ("None", "nan")

    for dense, rows in grouped.items():
        dense_name = display_name(dense)

        for i, (sparse, row) in enumerate(rows):
            sparse_name = "-" if is_missing(sparse) else display_name(sparse)

            vals = []
            for col_name in cols:
                v = row[col_name]
                if pd.isna(v):
                    vals.append("-")
                    continue

                value = f"{v:.{decimals}f}"
                top_val = col_top1[col_name]
                if top_val is not None and math.isclose(v, top_val, abs_tol=1e-9):
                    vals.append(rf"\textbf{{{value}}}")
                else:
                    vals.append(value)

            label_cells = []
            if show_dense:
                label_cells.append(
                    rf"\Block{{{len(rows)}-1}}{{{dense_name}}}" if i == 0 else ""
                )
            if show_sparse:
                label_cells.append(sparse_name)

            table_body.append(" & ".join(label_cells + vals) + r" \\")

        # Midrule between different dense models
        table_body.append(r"\midrule")

    # Remove final midrule so the bottomrule sits cleanly
    table_body.pop()

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{NiceTabular}}{{{colspec}}}[cell-space-limits=3pt]",
    ]
    lines.extend(table_body)
    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)



import math
import re
from collections import defaultdict

import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PREFIX_RE = re.compile(r"^.*?captions_")                     # T2I_COCO_captions_, I2T_inverted_COCO_captions_, ...
_SUFFIX_RE = re.compile(r"(?:_cost_computed|_promptv\d+)+$")  # trailing run tags, in any order
_PROVIDER_RE = re.compile(r"^(?:ollama)[-_]")                 # serving-backend prefix


def clean_model_name(name):
    """Strip task/dataset prefix, run-tag suffixes and provider prefix."""
    name = str(name)
    name = _PREFIX_RE.sub("", name)
    name = _SUFFIX_RE.sub("", name)
    name = _PROVIDER_RE.sub("", name)
    return name


def latex_escape(s):
    """Escape characters that break LaTeX in text mode."""
    s = str(s)
    for char, repl in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]:
        s = s.replace(char, repl)
    return s


def _make_display_name(abbreviations, clean_names):
    """
    Build a label formatter used for row labels AND column headers.
    Abbreviations may be keyed by the raw or the cleaned name and are used
    verbatim (so they can contain LaTeX); everything else is escaped.
    """
    def display_name(raw):
        name = clean_model_name(raw) if clean_names else str(raw)
        if raw in abbreviations:
            return str(abbreviations[raw])
        if name in abbreviations:
            return str(abbreviations[name])
        return latex_escape(name)
    return display_name


# ---------------------------------------------------------------------------
# Delta table
# ---------------------------------------------------------------------------

def export_latex_delta_table(
    df,
    abbreviations=None,
    decimals=1,
    positive_color="good",
    negative_color="bad",
    clean_names=True,
):
    """
    Export a MultiIndex dataframe of deltas to a LaTeX table using nicematrix.
    Positive cells are bold and colored with positive_color, others with
    negative_color.

    Row index:
    level 0 = dense model
    level 1 = sparse model

    If clean_names is True, row labels and column headers such as
    'T2I_COCO_captions_ollama-qwen3.5-9b_cost_computed' become 'qwen3.5-9b'.
    """
    if abbreviations is None:
        abbreviations = {}
    display_name = _make_display_name(abbreviations, clean_names)

    cols = list(df.columns)
    colspec = "ll" + "r" * len(cols)

    # Color commands executed BEFORE the table draws
    code_before = [r"\CodeBefore"]
    table_body = []

    table_body.append(r"\toprule")
    header = "Dense & Sparse & " + " & ".join(display_name(c) for c in cols) + r" \\"
    table_body.append(header)
    table_body.append(r"\midrule")

    grouped = defaultdict(list)
    for (dense, sparse), row in df.iterrows():
        grouped[dense].append((sparse, row))

    row_idx = 2  # Row 1 is the header; data starts at row 2

    for dense, rows in grouped.items():
        dense_name = display_name(dense)

        for i, (sparse, row) in enumerate(rows):
            sparse_name = display_name(sparse)

            vals = []
            for j, v in enumerate(row):
                col_idx = j + 3  # Dense is col 1, Sparse is col 2

                if pd.isna(v):
                    vals.append("-")
                    continue

                value = f"{v:+.{decimals}f}"
                if v > 0:
                    code_before.append(
                        rf"  \cellcolor{{{positive_color}}}{{{row_idx}-{col_idx}}}"
                    )
                    vals.append(rf"\textbf{{{value}}}")
                else:
                    code_before.append(
                        rf"  \cellcolor{{{negative_color}}}{{{row_idx}-{col_idx}}}"
                    )
                    vals.append(value)

            dense_cell = rf"\Block{{{len(rows)}-1}}{{{dense_name}}}" if i == 0 else ""
            line = dense_cell + " & " + sparse_name + " & " + " & ".join(vals) + r" \\"
            table_body.append(line)
            row_idx += 1

        # Full \midrule so the line fully caps the colored backgrounds
        table_body.append(r"\midrule")

    # Remove final midrule so the bottomrule sits cleanly
    table_body.pop()
    code_before.append(r"\Body")

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{NiceTabular}}{{{colspec}}}[cell-space-limits=3pt]",
    ]
    # Exact order: \CodeBefore -> \Body -> contents
    lines.extend(code_before)
    lines.extend(table_body)
    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standard table
# ---------------------------------------------------------------------------

def export_latex_standard_table(
    df,
    abbreviations=None,
    decimals=3,
    drop_column=None,  # None, "dense", or "sparse"
    clean_names=True,
):
    """
    Export a dataframe (single or MultiIndex) to a LaTeX table using
    nicematrix. Bolds the top value in each column.

    Parameters
    ----------
    drop_column : str or None
        - None: keep both Dense and Sparse columns (default)
        - "dense": drop the Dense column, keep Sparse
        - "sparse": drop the Sparse column, keep Dense
    clean_names : bool
        If True, reduce row labels and column headers to the bare model name.
    """
    if abbreviations is None:
        abbreviations = {}
    if drop_column not in (None, "dense", "sparse"):
        raise ValueError('drop_column must be one of None, "dense", "sparse"')

    display_name = _make_display_name(abbreviations, clean_names)

    show_dense = drop_column != "dense"
    show_sparse = drop_column != "sparse"

    cols = list(df.columns)
    n_label_cols = int(show_dense) + int(show_sparse)
    colspec = "l" * n_label_cols + "r" * len(cols)

    # Top value per column
    col_top1 = {}
    for c in cols:
        s = df[c].dropna()
        col_top1[c] = s.max() if len(s) > 0 else None

    table_body = [r"\toprule"]

    header_labels = []
    if show_dense:
        header_labels.append("Dense")
    if show_sparse:
        header_labels.append("Sparse")
    header = " & ".join(header_labels + [display_name(c) for c in cols]) + r" \\"
    table_body.append(header)
    table_body.append(r"\midrule")

    # Handle single-level or multi-level indices
    grouped = defaultdict(list)
    for idx, row in df.iterrows():
        if not isinstance(idx, tuple):
            idx = (idx, None)
        dense = idx[0]
        sparse = idx[1] if len(idx) > 1 else None
        grouped[dense].append((sparse, row))

    def is_missing(x):
        return x is None or (not isinstance(x, str) and pd.isna(x)) or str(x) in ("None", "nan")

    for dense, rows in grouped.items():
        dense_name = display_name(dense)

        for i, (sparse, row) in enumerate(rows):
            sparse_name = "-" if is_missing(sparse) else display_name(sparse)

            vals = []
            for col_name in cols:
                v = row[col_name]
                if pd.isna(v):
                    vals.append("-")
                    continue

                value = f"{v:.{decimals}f}"
                top_val = col_top1[col_name]
                if top_val is not None and math.isclose(v, top_val, abs_tol=1e-9):
                    vals.append(rf"\textbf{{{value}}}")
                else:
                    vals.append(value)

            label_cells = []
            if show_dense:
                label_cells.append(
                    rf"\Block{{{len(rows)}-1}}{{{dense_name}}}" if i == 0 else ""
                )
            if show_sparse:
                label_cells.append(sparse_name)

            table_body.append(" & ".join(label_cells + vals) + r" \\")

        # Midrule between different dense models
        table_body.append(r"\midrule")

    # Remove final midrule so the bottomrule sits cleanly
    table_body.pop()

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{NiceTabular}}{{{colspec}}}[cell-space-limits=3pt]",
    ]
    lines.extend(table_body)
    lines += [
        r"\bottomrule",
        r"\end{NiceTabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?\{([^{}]*)\}")


def _latex_to_plain(s):
    """Turn simple LaTeX like '\\ac{bge}' or '\\textbf{x}' into plain text."""
    s = str(s)
    prev = None
    while prev != s:          # unwrap nested commands
        prev = s
        s = _LATEX_CMD_RE.sub(r"\1", s)
    return s.replace(r"\_", "_").replace(r"\&", "&").replace(r"\%", "%")


def plot_comparison_heatmap(
    df,
    metric="nDCG@10",
    abbreviations=None,
    clean_names=True,
    title=None,
    ylabel="Dense Model",
    xlabel="",
    sort=True,
    figsize=(14, 8),
    fmt=".3f",
    cmap="viridis",
    savepath=None,
    show=True,
):
    """
    Heatmap of a model x VLM comparison dataframe.

    - clean_names: reduce labels like 'T2I_COCO_captions_gpt-4.1-mini' to 'gpt-4.1-mini'
    - abbreviations: same dict as the LaTeX tables; LaTeX such as '\\ac{bge}'
      is converted to plain text ('bge') for the plot
    - sort: order rows and columns by their mean (best first)
    - savepath: if given, the figure is saved there (e.g. 'heatmap.pdf')

    Returns the matplotlib Axes.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if abbreviations is None:
        abbreviations = {}

    def plot_label(raw):
        if isinstance(raw, tuple):
            return " / ".join(plot_label(r) for r in raw)
        name = clean_model_name(raw) if clean_names else str(raw)
        if raw in abbreviations:
            name = abbreviations[raw]
        elif name in abbreviations:
            name = abbreviations[name]
        return _latex_to_plain(name)

    data = df
    if sort:
        row_order = data.mean(axis=1).sort_values(ascending=False).index
        col_order = data.mean(axis=0).sort_values(ascending=False).index
        data = data.loc[row_order, col_order]

    data = data.copy()
    data.index = [plot_label(i) for i in data.index]
    data.columns = [plot_label(c) for c in data.columns]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        linewidths=0.5,
        cbar_kws={"label": metric},
        ax=ax,
    )

    ax.set_title(title if title is not None else f"{metric} Heatmap — Dense Retrieval")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
    if show:
        plt.show()
    return ax