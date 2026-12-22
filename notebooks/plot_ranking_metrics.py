import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from adjustText import adjust_text

from datetime import datetime

# used to filter the dataframe for plotting
def apply_filter(df, col, value):
    if value is None:
        return df
    if isinstance(value, (list, tuple, set)):
        return df[df[col].isin(value)]
    else:
        return df[df[col] == value]
def plot_ranking_metrics(
    df,
    dataset_name_filter = None,
    dense_model_filter = None,
    search_type_filter = None,
    corpus_type_filter = None,
    queries_type_filter = None,
    rerank_filter = None,
    ks=(1, 3, 5, 10, 100)):
    
    
    search_col="search_type"
    models_col="dense_model_used"
    sparse_models_col="sparse_model_used"
    reranker_col="reranker_model_used"
    corpus_media_col="corpus_media_type"
    queries_media_col ="queries_media_type"
    
    metrics = ["nDCG", "Recall", "Precision", "MAP"]
    df = apply_filter(df,"dataset_name",dataset_name_filter)

    # search type filter
    df = apply_filter(df, search_col, search_type_filter)
    
    # dense model filter
    df = apply_filter(df, models_col, dense_model_filter)

    
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    
    df = apply_filter(df, queries_media_col, queries_type_filter)

        

    # filter for a specific reranker or no reranker at all
    # if rerank_filter == "nan":
    #     df = df.loc[df[reranker_col].isna()]
    # elif rerank_filter is not None:
    #     df = df.loc[df[reranker_col] == rerank_filter]
    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]
        

    
    groups = df.groupby(["dataset_name",models_col, sparse_models_col,search_col,reranker_col,corpus_media_col,queries_media_col],dropna=False)
    
    # to map colros and sort descending ncdg@5
    group_scores = []
    for keys, group in groups:
        row = group.iloc[0]
        score = row.get("nDCG@5", np.nan)
        group_scores.append((keys, group, score))
    
    # Sort (optional but recommended)
    group_scores = sorted(group_scores, key=lambda x: x[2], reverse=True)
    
    # Normalize scores for colormap
    scores = [x[2] for x in group_scores if not np.isnan(x[2])]
    norm = mcolors.Normalize(vmin=min(scores), vmax=max(scores))
    cmap = cm.get_cmap("viridis")  # try also "plasma", "coolwarm" viridis


    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    axes = axes.flatten()

    plt.suptitle(f"Performance metrics of different embedding models on `{dataset_name_filter}` dataset", fontsize=14)

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
    
        for (dataset,model, sparse_model, search_type, reranker, corpus_media,query_media), group, score in group_scores:
    
            color = cmap(norm(score)) if not np.isnan(score) else "gray"
    
            label = f"{dataset} | {model} {'| '+sparse_model if not pd.isna(sparse_model) else ''} | {search_type} | {corpus_media} | {query_media} {'' if pd.isna(reranker) else f'|{reranker}'}"
    
            row = group.iloc[0]
    
            values = []
            for k in ks:
                col = f"{metric}@{k}"
                values.append(row[col] if col in group.columns else None)
    
            ax.plot(ks, values, marker="v", label=label, color=color)
    
        ax.set_title(f"{metric} vs k")
        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        #ax.legend()
        # print(metric)
        # if metric == 'Precision':
        #     print('log')
        #     ax.set_yscale("log")


    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=12
    )
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    
    fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="vertical", label="NDCG@5")
    #plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"plot_{timestamp}.png"
    plt.savefig("plots_metrics/"+filename, dpi=300, bbox_inches="tight") 
    plt.show()

def print_recall_at_k(
    df,
    k,
    dataset_name_filter=None,
    dense_model_filter=None,
    search_type_filter=None,
    corpus_type_filter = None,
    queries_type_filter = None,
    rerank_filter=None,
):
    search_col = "search_type"
    models_col = "dense_model_used"
    sparse_models_col = "sparse_model_used"
    reranker_col = "reranker_model_used"
    corpus_media_col = "corpus_media_type"
    queries_media_col = "queries_media_type"

    # Apply filters
    df = apply_filter(df, "dataset_name", dataset_name_filter)
    df = apply_filter(df, search_col, search_type_filter)
    df = apply_filter(df, models_col, dense_model_filter)
    
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    df = apply_filter(df, queries_media_col, queries_type_filter)

    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]

    groups = df.groupby(
        [
            "dataset_name",
            models_col,
            sparse_models_col,
            search_col,
            reranker_col,
            corpus_media_col,
            queries_media_col,
        ],
        dropna=False,
    )

    # Sort by nDCG@5 (same ordering as plots)
    group_scores = []
    for keys, group in groups:
        row = group.iloc[0]
        score = row.get("nDCG@5", np.nan)
        group_scores.append((keys, group, score))

    group_scores = sorted(group_scores, key=lambda x: x[2], reverse=True)

    recall_col = f"Recall@{k}"

    print(f"\n===== Recall@{k} =====\n")

    for (
        dataset,
        model,
        sparse_model,
        search_type,
        reranker,
        corpus_media,
        query_media,
    ), group, score in group_scores:

        row = group.iloc[0]

        recall = row.get(recall_col, None)

        print(
            f"dataset={dataset} | "
            f"dense={model} | "
            f"sparse={sparse_model if not pd.isna(sparse_model) else 'None'} | "
            f"search={search_type} | "
            f"corpus={corpus_media} | "
            f"query={query_media} | "
            f"reranker={reranker if not pd.isna(reranker) else 'None'}"
        )

        print(f"  {recall_col}: {recall}")
        print("-" * 120)


import pandas as pd
import numpy as np

def get_metric_table(
    df,
    metric="nDCG@10",
    dataset_name_filter=None,
    dense_model_filter=None,
    sparse_model_filter=None,
    search_type_filter=None,
    corpus_type_filter=None,
    queries_type_filter=None,
    rerank_filter=None,
    sort_desc=True,
):
    search_col = "search_type"
    models_col = "dense_model_used"
    sparse_models_col = "sparse_model_used"
    reranker_col = "reranker_model_used"
    corpus_media_col = "corpus_media_type"
    queries_media_col = "queries_media_type"

    # Apply filters
    df = apply_filter(df, "dataset_name", dataset_name_filter)
    df = apply_filter(df, search_col, search_type_filter)
    df = apply_filter(df, models_col, dense_model_filter)
    df = apply_filter(df, sparse_models_col, sparse_model_filter)
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    df = apply_filter(df, queries_media_col, queries_type_filter)

    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]

    if metric not in df.columns:
        raise ValueError(f"'{metric}' not found in dataframe.")
        

    group_cols = [
        "dataset_name",
        models_col,
        sparse_models_col,
        search_col,
        reranker_col,
        corpus_media_col,
        queries_media_col,
    ]

    # One row per configuration
    result = (
        df.groupby(group_cols, dropna=False)
        .first()
        .reset_index()[group_cols + [metric]]
    )

    result["dense_model_used"] = result["dense_model_used"].fillna("No dense")
    result["sparse_model_used"] = result["sparse_model_used"].fillna("No sparse")
    result["reranker_model_used"] = result["reranker_model_used"].fillna("No reranker")

        # Raw dataframe
    result_raw = result.reset_index(drop=True)

    # Normalized dataframe
    result_normalized = result.copy()
    result_normalized[metric] = (
        result_normalized.groupby("dataset_name")[metric]
        .transform(
            lambda x: (x - x.min()) / (x.max() - x.min())
            if x.max() != x.min()
            else 0
        )
    )

    if sort_desc:
        result_raw = result_raw.sort_values(metric, ascending=False)
        result_normalized = result_normalized.sort_values(metric, ascending=False)

    return (
        result_raw.reset_index(drop=True),
        result_normalized.reset_index(drop=True),
    )


def plot_single_metric(
    df,
    dataset_name_filter=None,
    dense_model_filter=None,
    search_type_filter=None,
    corpus_type_filter=None,
    queries_type_filter=None,
    rerank_filter=None,
    metric="nDCG",
    ks=(1, 3, 5, 10, 100)):

    search_col = "search_type"
    models_col = "dense_model_used"
    sparse_models_col = "sparse_model_used"
    reranker_col = "reranker_model_used"
    corpus_media_col = "corpus_media_type"
    queries_media_col = "queries_media_type"

    df = apply_filter(df, "dataset_name", dataset_name_filter)
    df = apply_filter(df, search_col, search_type_filter)
    df = apply_filter(df, models_col, dense_model_filter)
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    df = apply_filter(df, queries_media_col, queries_type_filter)

    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]

    groups = df.groupby(
        ["dataset_name", models_col, sparse_models_col, search_col,
         reranker_col, corpus_media_col, queries_media_col],
        dropna=False
    )

    group_list = [(keys, group) for keys, group in groups]

    # Build a stable color mapping based on sorted model name only
    unique_models = sorted({keys[1] for keys, _ in group_list if pd.notna(keys[1])})
    # cmap = cm.get_cmap("jet", max(len(unique_models), 1))
    # model_to_color = {model: cmap(i) for i, model in enumerate(unique_models)}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    model_to_color = {
        model: colors[i % len(colors)]
        for i, model in enumerate(unique_models)
    }

    # Sort plotting order by model name too, for consistent legend ordering
    group_list = sorted(group_list, key=lambda x: (str(x[0][1]), str(x[0][0])))

    fig, ax = plt.subplots(figsize=(10, 7))
    #plt.suptitle(f"{metric} of different embedding models on `{dataset_name_filter}` dataset", fontsize=14)
    legend_entries = []

    for (dataset, model, sparse_model, search_type, reranker, corpus_media, query_media), group in group_list:
        color = model_to_color.get(model, "gray")
        label = f"{model}"

        row = group.iloc[0]
        values = []
        for k in ks:
            col = f"{metric}@{k}"
            values.append(row[col] if col in group.columns else None)

        ax.plot(ks, values, marker="v", label=label, color=color)
        line, = ax.plot(ks, values, marker="v", label=label, color=color)

        metric10 = row[f"{metric}@10"]
        legend_entries.append((metric10, line, label))

    # ax.set_title(f"{metric} vs k")
    ax.set_xlabel("k")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)

    # sort by metric@10 (highest first)
    legend_entries.sort(key=lambda x: x[0], reverse=True)
    
    ax.legend(
        [line for _, line, _ in legend_entries],
        [label for _, _, label in legend_entries],
        loc="best",
        fontsize=9,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"plot_{timestamp}.png"
    plt.savefig("plots_metrics/" + filename, dpi=300, bbox_inches="tight")
    plt.show()


import math
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics(
    df,
    dataset_name_filter=None,
    dense_model_filter=None,
    search_type_filter=None,
    corpus_type_filter=None,
    queries_type_filter=None,
    rerank_filter=None,
    metrics=("nDCG", "Recall", "MRR"),
    ks=(1, 3, 5, 10, 100),
    filename = None
):
    search_col = "search_type"
    models_col = "dense_model_used"
    sparse_models_col = "sparse_model_used"
    reranker_col = "reranker_model_used"
    corpus_media_col = "corpus_media_type"
    queries_media_col = "queries_media_type"

    df = apply_filter(df, "dataset_name", dataset_name_filter)
    df = apply_filter(df, search_col, search_type_filter)
    df = apply_filter(df, models_col, dense_model_filter)
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    df = apply_filter(df, queries_media_col, queries_type_filter)

    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]

    groups = df.groupby(
        [
            "dataset_name",
            models_col,
            sparse_models_col,
            search_col,
            reranker_col,
            corpus_media_col,
            queries_media_col,
        ],
        dropna=False,
    )

    group_list = [(keys, group) for keys, group in groups]

    # Consistent colors by model
    unique_models = sorted(
        {keys[1] for keys, _ in group_list if pd.notna(keys[1])}
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    model_to_color = {
        model: colors[i % len(colors)]
        for i, model in enumerate(unique_models)
    }

    group_list = sorted(group_list, key=lambda x: (str(x[0][1]), str(x[0][0])))

    # Layout
    n_metrics = len(metrics)
    ncols = min(2, n_metrics)
    nrows = math.ceil(n_metrics / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7 * ncols, 5 * nrows),
        sharex=True,
    )

    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    legend_entries = {}

    for ax, metric in zip(axes, metrics):
        local_entries = []

        for (
            dataset,
            model,
            sparse_model,
            search_type,
            reranker,
            corpus_media,
            query_media,
        ), group in group_list:

            row = group.iloc[0]

            values = [
                row.get(f"{metric}@{k}", None)
                for k in ks
            ]

            color = model_to_color.get(model, "gray")
            line, = ax.plot(
                ks,
                values,
                marker="v",
                color=color,
                label=model,
            )

            metric10 = row.get(f"{metric}@10", float("-inf"))
            local_entries.append((metric10, line, model))

            # Keep one handle per model for the global legend
            if model not in legend_entries:
                legend_entries[model] = line

        ax.set_title(metric)
        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for ax in axes[n_metrics:]:
        ax.set_visible(False)

    # Sort legend by first metric@10
    first_metric = metrics[0]
    ranking = []

    for (dataset, model, *_), group in group_list:
        row = group.iloc[0]
        score = row.get(f"{first_metric}@10", float("-inf"))
        ranking.append((score, model))

    ranking.sort(reverse=True)

    ordered_models = []
    seen = set()
    for _, model in ranking:
        if model not in seen:
            ordered_models.append(model)
            seen.add(model)

    # fig.legend(
    #     [legend_entries[m] for m in ordered_models],
    #     ordered_models,
    #     loc="center left",
    #     bbox_to_anchor=(1.02, 0.5),
    #     fontsize=9,
    # )
    axes[0].legend(
        [legend_entries[m] for m in ordered_models],
        ordered_models,
        loc="best",
        fontsize=8,
        frameon=True,
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if filename is None:
        filename = f"plot_{timestamp}.png"
    plt.savefig("plots_metrics/" + filename, dpi=300, bbox_inches="tight")
    
    plt.show()

from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd


def plot_ndcg_vs_recall(
    df,
    dataset_name_filter=None,
    dense_model_filter=None,
    search_type_filter=None,
    corpus_type_filter=None,
    queries_type_filter=None,
    rerank_filter=None,
    ks=(1, 3, 5, 10, 100),
    filename=None,
):
    search_col = "search_type"
    models_col = "dense_model_used"
    sparse_models_col = "sparse_model_used"
    reranker_col = "reranker_model_used"
    corpus_media_col = "corpus_media_type"
    queries_media_col = "queries_media_type"

    # ---------------- Filters ----------------
    df = apply_filter(df, "dataset_name", dataset_name_filter)
    df = apply_filter(df, search_col, search_type_filter)
    df = apply_filter(df, models_col, dense_model_filter)
    df = apply_filter(df, corpus_media_col, corpus_type_filter)
    df = apply_filter(df, queries_media_col, queries_type_filter)

    if rerank_filter == "nan":
        df = df[df[reranker_col].isna()]
    elif rerank_filter is not None:
        if isinstance(rerank_filter, (list, tuple, set)):
            df = df[df[reranker_col].isin(rerank_filter)]
        else:
            df = df[df[reranker_col] == rerank_filter]

    groups = df.groupby(
        [
            "dataset_name",
            models_col,
            sparse_models_col,
            search_col,
            reranker_col,
            corpus_media_col,
            queries_media_col,
        ],
        dropna=False,
    )

    group_list = [(keys, group) for keys, group in groups]
    group_list.sort(key=lambda x: x[0][0])  # sort by dataset

    fig, ax = plt.subplots(figsize=(8, 6))

    # Matplotlib default colors (C0, C1, ...)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    texts = []
    

    for i, (
        (
            dataset,
            model,
            sparse_model,
            search_type,
            reranker,
            corpus_media,
            query_media,
        ),
        group,
    ) in enumerate(group_list):

        row = group.iloc[0]

        recalls = [row.get(f"Recall@{k}", None) for k in ks]
        ndcgs = [row.get(f"nDCG@{k}", None) for k in ks]

        color = colors[i % len(colors)]

        ax.plot(
            recalls,
            ndcgs,
            marker="o",
            linewidth=2,
            color=color,
            label=dataset,
        )

        for x, y, k in zip(recalls, ndcgs, ks):
            if pd.notna(x) and pd.notna(y):
                texts.append(
                    ax.text(
                        x,
                        y,
                        str(k),
                        fontsize=8,
                        color=color,
                        weight="bold",
                    )
                )

    ax.set_xlabel("Recall")
    ax.set_ylabel("nDCG")
    #ax.set_title("nDCG vs Recall")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Dataset", fontsize=9)

    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(
            arrowstyle="-",
            color="gray",
            lw=0.5,
            ),
    )
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if filename is None:
        filename = f"ndcg_vs_recall_{timestamp}.png"

    plt.savefig(
        "plots_metrics/" + filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()