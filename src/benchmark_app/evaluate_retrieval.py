from .retriever import Retriever

from common.paths import *
from common.utils import *
from common.types import *

import pandas as pd
from tqdm import tqdm
from datetime import datetime
from datetime import datetime, timezone
from beir.retrieval.evaluation import EvaluateRetrieval
import yaml

import logging
logger = logging.getLogger(__name__)



def get_queries_embeddings(retriever, cfg, dataset_name):

    queries_media_type: MediaType =  MediaType[cfg["queries_media_type"].upper()] 
    qids = list(retriever.queries.keys())
    queries = [retriever.queries[qid] for qid in qids]
    if queries_media_type == MediaType.AUDIO: 
        audio_dir = DATASETS / dataset_name / "audios"

        query_audios = []

        for qid in qids:
            matches = list(audio_dir.glob(f"{qid}.*"))

            if not matches:
                raise FileNotFoundError(f"No audio found for qid={qid}")

            if len(matches) > 1:
                raise ValueError(f"Multiple audio files found for qid={qid}: {matches}")

            query_audios.append(str(matches[0]))

        inputs = [DenseEmbeddingInput(audio,MediaType.AUDIO,prompt_type=PromptType.QUERY) for audio in query_audios]

        all_embeddings = retriever.embedder.embed_batch(
                                                        inputs_to_dense=inputs,
                                                        inputs_to_sparse=query_texts,
                                                    )


        query_inputs = query_audios



    elif queries_media_type == MediaType.IMAGE or queries_media_type == MediaType.TEXT:
        # for image texts will be filepaths
        inputs = [DenseEmbeddingInput(text,queries_media_type,prompt_type=PromptType.QUERY) for text in queries]
        all_embeddings = retriever.embedder.embed_batch(inputs)
        query_inputs = queries 
    else:
        raise ValueError(f"Unsupported MediaType {queries_media_type}")
    return all_embeddings, query_inputs


def evaluate_beir(
    retriever: Retriever,
    search_type: str,
    cfg,
    dataset_name : str,
    k_values: list[int] = [1, 3, 5, 10, 100],
) -> tuple[dict, pd.DataFrame]:
    """
    Evaluates retrieval metrics and top_k retrieval scores using the provided retriever with the provided search_type
    Returns a dict containing metrics, dataframe containing hits info
    """
    queries = retriever.queries
    qrels = retriever.qrels
    results = {}

    hits_rows: list[dict] = []
    qids = list(queries.keys())

    all_embeddings,query_inputs = get_queries_embeddings(retriever,cfg,dataset_name)

    for qid, emb_dict, query in tqdm(
        zip(qids, all_embeddings, query_inputs),
        total=len(qids),
        desc=f"Evaluating {retriever.collection_name} with {search_type}",
    ):

        hits = retriever._query_qdrant(query, emb_dict, search_type, max(k_values))

        results[qid] = {}

        # get with empty dict fallback for when a query has no relevant docs
        query_qrels = qrels.get(qid, {})

        for rank, (hit, score) in enumerate(hits, start=1):
            doc_id = hit.payload["doc_id"]
            score_f = float(score)
            results[qid][doc_id] = score_f

            hits_rows.append(
                {
                    "qid": qid,
                    "query": query,
                    "query_length_chars": len(query),
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": score_f,
                    # 1 if doc appears in qrels with any relevance grade, 0 otherwise
                    "relevant": int(doc_id in query_qrels),
                    # raw graded relevance (0 when not in qrels)
                    # for some beir datasets like uqora this will be equal to 
                    # the `relevant` field since its binary
                    "relevance_grade": query_qrels.get(doc_id, 0),
                }
            )


    evaluator = EvaluateRetrieval(retriever=None)
    ndcg, mean_ap, recall, precision = evaluator.evaluate(qrels, results, k_values=k_values)

    metrics = {
        "nDCG": ndcg,
        "MAP": mean_ap,
        "Recall": recall,
        "Precision": precision,
    }
    return metrics, pd.DataFrame(hits_rows)


def print_beir_results(metrics: dict):
    """ Prints metrics to the logger as a table for visualization """
    k_values = sorted({int(k.split("@")[1]) for k in next(iter(metrics.values())).keys()})

    col_w = 10
    header = f"{'Metric':<12}" + "".join(f"{'@'+str(k):>{col_w}}" for k in k_values)
    sep = "-" * len(header)
    logger.info(sep)
    logger.info(header)
    logger.info(sep)
    for metric_name, scores in metrics.items():
        sorted_scores = sorted(scores.items(), key=lambda x: int(x[0].split("@")[1]))
        row = f"{metric_name:<12}" + "".join(f"{v:>{col_w}.4f}" for _, v in sorted_scores)
        logger.info(row)
    logger.info(sep)



def beir_results_to_parquet(
    metrics: dict,
    hits_df: pd.DataFrame,
    config: str,
    dataset_name: str,
    search_type: str
) -> str:

    """ Saves:
    - metrics to a per run parquet file
    - hits info with scores and other run data to a per run parquet file 
    - experiment manifest with config and run info to a yaml file for reproducibility 
    """

    run_id = make_run_id(config, dataset_name, search_type)
    cfg = load_yaml_config(config)
    timestamp = datetime.now(timezone.utc).isoformat()


    run_metadata = {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset_name": dataset_name,
        "search_type": search_type,
    }

    config_block = cfg 

    # RUN TIME INFO, what was actually used for eval
    reranker_cfg = cfg.get("reranker", {})
    embedder_cfg = cfg.get("embedder", {})

    runtime = {
        "dense_model_used": None if search_type == "sparse" else embedder_cfg.get("dense"),
        "sparse_model_used": None if search_type == "dense" else embedder_cfg.get("sparse"),
        "reranker_model_used": reranker_cfg.get("model_name"),
        "pre_rerank_top_k": reranker_cfg.get("pre_rerank_top_k"),
        "corpus_media_type": cfg.get("corpus_media_type"),
        "queries_media_type": cfg.get("queries_media_type"),
    }

    flat_metrics = {
        f"{metric_name}@{k.split('@')[1]}": float(v)
        for metric_name, scores in metrics.items()
        for k, v in scores.items()
    }

    metrics_row = {
        **run_metadata,
        **runtime,
        **flat_metrics,
    }

    # save metrics
    metrics_path = METRICS / f"{run_id}.parquet"
    pd.DataFrame([metrics_row]).to_parquet(metrics_path, index=False)
    logger.info(f"Saved metrics to {metrics_path}")

    # save hits
    hits_out = hits_df.copy()
    hits_out["run_id"] = run_id
    hits_out["timestamp"] = timestamp
    hits_out["dataset_name"] = dataset_name
    hits_out["search_type"] = search_type

    hits_out["dense_emb_model"] = runtime["dense_model_used"]
    hits_out["sparse_emb_model"] = runtime["sparse_model_used"]
    hits_out["reranker_model"] = runtime["reranker_model_used"]
    hits_out["corpus_media_type"] = runtime["corpus_media_type"]
    hits_out["queries_media_type"] = runtime["queries_media_type"]

    hits_path = HITS / f"{run_id}.parquet"
    hits_out.to_parquet(hits_path, index=False)

    logger.info(f"Saved {len(hits_out)} hits to {hits_path}")

    # save experiment manifest yaml
    nested_metrics = {
        metric_name: {
            k.split("@")[1]: round(float(v), 6)
            for k, v in scores.items()
        }
        for metric_name, scores in metrics.items()
    }

    experiment_manifest = {
        "run_metadata": run_metadata,
        "config": config_block,
        "runtime": runtime,
        "metrics": nested_metrics,
    }

    yaml_path = HITS / f"{run_id}.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(
            experiment_manifest,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
    logger.info(f"Saved experiment manifest to {yaml_path}")
    return run_id

