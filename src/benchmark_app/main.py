from scipy.sparse import data
from .retriever import Retriever
from .embedder import Embedder
from .dataset_loaders import *
from .evaluate_retrieval import beir_results_to_parquet, evaluate_beir,print_beir_results
from text_retrieval.reranker import Reranker
from common.logging_setup import setup_logging
from common.paths import *
from common.utils import *
from common.types import *

import argparse
# transformers logger
import transformers
transformers.logging.set_verbosity_error()

# my own logger
import logging
logger = logging.getLogger(__name__)


def main():
    setup_logging()

    parser = argparse.ArgumentParser(description="Load data into qdrant, compute metrics or query")

    parser.add_argument("--config", type=str, required=True)

    #flag to embed and index all data into qdrant
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--search", choices=['all','dense','hybrid','sparse'],default='hybrid')
    parser.add_argument("--dataset", type=str,default='scifact')
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)

    dataset_name = args.dataset #cfg["retriever"]["dataset"]

    dense_emb_name = cfg["embedder"]["dense"]
    sparse_emb_name = cfg["embedder"]["sparse"]
    dense_vector_size = cfg["embedder"]["dense_vector_size"]
    corpus_media_type = MediaType[cfg["corpus_media_type"].upper()]
    queries_media_type = MediaType[cfg["queries_media_type"].upper()]

    if cfg["reranker"]["model_name"] is not None and (corpus_media_type != MediaType.TEXT or queries_media_type != MediaType.TEXT):
        raise ValueError("reranker can only be used for TEXT corpus and TEXT queries")
    if cfg["embedder"]["backend"] == "jina" and (corpus_media_type != MediaType.IMAGE or queries_media_type != MediaType.TEXT):
        raise ValueError("jina only supports image corpus and text queries")

    logger.info("=" * 80)
    logger.info(f"STARTING {'indexing+' if args.index else ''} evaluation run with {args.search} search on {args.dataset} dataset with configs: {cfg}")
    logger.info("=" * 80)

    collection_name = get_collection_name(
        dataset_name,
        dense_emb_name,
        sparse_emb_name,
        corpus_media_type,
        queries_media_type
    )

    ret = Retriever(
        collection_name=collection_name,
        embedder=Embedder(
            vector_size = dense_vector_size,
            backend= cfg["embedder"]["backend"],
            dense_name = dense_emb_name,
            sparse_name = sparse_emb_name,
            batch_size = cfg["embedder"]["batch_size"],
        ),
        reranker = Reranker(cfg["reranker"]["model_name"]) if cfg["reranker"]["model_name"] is not None else None,
        pre_rerank_top_k = cfg["reranker"]["pre_rerank_top_k"],
        batch_size = cfg["retriever"]["batch_size"],
    )

    if dataset_name == 'coco':
        load_coco_dataset(ret,DATASETS/"coco_val_images/val2017",corpus_media_type,queries_media_type)
    else:
        load_beir_dataset(ret,f'{DATASETS}/{dataset_name}/')



    if args.index:
        ret.embed_and_index_corpus(corpus_media_type)

    if args.search == 'all':
        search_types = ['dense','hybrid','sparse']
    else:
        search_types = [args.search]

    for search_type in search_types:
        metrics,hits_df = evaluate_beir(
            ret,
            search_type=search_type,
            cfg = cfg,
            dataset_name = dataset_name,
        )
        print_beir_results(metrics)

        beir_results_to_parquet(metrics = metrics,
                                hits_df=hits_df,
                                config=args.config,
                                dataset_name = dataset_name,
                                search_type = search_type,
                                )

    logger.info("=" * 80)
    logger.info("FINISHED RUN")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
