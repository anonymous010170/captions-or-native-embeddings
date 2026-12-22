
from benchmark_app.retriever import Retriever
from benchmark_app.embedder import Embedder
from benchmark_app.dataset_loaders import *

from text_retrieval.reranker import Reranker
from common.paths import *
from common.utils import *
from common.types import *

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

import argparse

from PIL import Image

import logging
logger = logging.getLogger(__name__)
import matplotlib.pyplot as plt
import math

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

def search_by_doc_id(ret:Retriever, target_doc_id:str,n_neighbors=4):
    

    # find point by doc_id
    
    points, _ = ret.client.scroll(
        collection_name=ret.collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=target_doc_id)
                )
            ]
        ),
        with_vectors=True,
        limit=1,
    )
    
    if not points:
        raise ValueError(f"doc_id={target_doc_id} not found")
    
    query_point = points[0]
    
    # Load query image

    # Get nearest neighbors
    
    results = ret.client.query_points(
        collection_name=ret.collection_name,
        query=query_point.vector["dense"],
        using="dense",
        limit=n_neighbors,
        with_payload=True,
    ).points
    
    # remove self
    # results = [
    #     r for r in results
    #     if r.payload["doc_id"] != target_doc_id
    # ][:n_neighbors]
    return results,query_point


def search_by_filepath(ret:Retriever, filepath:str,n_neighbors=4):
    input_to_emb = DenseEmbeddingInput(filepath,MediaType.IMAGE,prompt_type=PromptType.PASSAGE)
    emb_dict = ret.embedder.embed_batch(inputs_to_dense=[input_to_emb])[0]
    results = ret._query_qdrant(
        query=None,
        emb_dict=emb_dict,
        search_type="dense",
        top_k = n_neighbors,
        return_raw = True,
    )
    return results 

def show_close_images(query_filepath,results):

    query_img = Image.open(query_filepath).convert("RGB")
    images = []
        
    for hit in results:
        filename = hit.payload["filepath"]  # payload field
    
        if os.path.exists(filename):
            images.append(
                (
                    Image.open(filename).convert("RGB"),
                    hit.payload["doc_id"],
                    hit.score,
                )
            )
    
    # --------------------------------------------------
    # 4. Plot
    # --------------------------------------------------
    plt.figure(figsize=(6, 6))
    plt.imshow(query_img)
    plt.title(f"Query Image\n{query_img}")
    plt.axis("off")
    
    cols = 4
    rows = math.ceil(len(images) / cols)
    
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    
    axes = axes.flatten()
    
    for ax in axes:
        ax.axis("off")
    
    for ax, (img, doc_id, score) in zip(axes, images):
        ax.imshow(img)
        ax.set_title(
            f"{doc_id}\nscore={score:.3f}",
            fontsize=8,
        )
    
    plt.tight_layout()

def get_retriever(config,dataset_name):
    cfg = load_yaml_config(config)

    dense_emb_name = cfg["embedder"]["dense"]
    sparse_emb_name = cfg["embedder"]["sparse"]
    dense_vector_size = cfg["embedder"]["dense_vector_size"]
    corpus_media_type = MediaType[cfg["corpus_media_type"].upper()]
    queries_media_type = MediaType[cfg["queries_media_type"].upper()]

    if cfg["reranker"]["model_name"] is not None and (corpus_media_type != MediaType.TEXT or queries_media_type != MediaType.TEXT):
        raise ValueError("reranker can only be used for TEXT corpus and TEXT queries")
    if cfg["embedder"]["backend"] == "jina" and (corpus_media_type != MediaType.IMAGE or queries_media_type != MediaType.TEXT):
        raise ValueError("jina only supports image corpus and text queries")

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

    return ret

def modified_image_metrics(res1,res2,original_doc_id, k=None):
    res1 = sorted(res1,key=lambda x: x.score,reverse = True)
    res2 = sorted(res2,key=lambda x: x.score,reverse = True)
    if k is not None:
        res1 = res1[:k]
        res2 = res2[:k]

    set1 = {x.payload['doc_id'] for x in res1}
    set2 = {x.payload['doc_id'] for x in res2}
    intersect = set1 & set2
    union = set1 | set2
    metrics = {}
    metrics['iou'] = len(intersect)/len(union)

    metrics['hit_reciprocal_rank_res1'] = 0 
    for rank, x in enumerate(res1, start=1):
        if x.payload['doc_id'] == original_doc_id:
            metrics['hit_reciprocal_rank_res1'] = 1/rank 
            break


    metrics['hit_reciprocal_rank_res2'] = 0 
    for rank, x in enumerate(res2, start=1):
        if x.payload['doc_id'] == original_doc_id:
            metrics['hit_reciprocal_rank_res2'] = 1/rank 
            break

    metrics['hit_res_1'] = metrics['hit_reciprocal_rank_res1'] > 0 
    metrics['hit_res_2'] = metrics['hit_reciprocal_rank_res2'] > 0 




    return metrics

from statistics import mean

def mean_metrics(results):
    summary = {}

    for k, entries in results.items():
        summary[k] = {
            "mean_iou": mean(e["iou"] for e in entries),
            "mrr_res1": mean(e["hit_reciprocal_rank_res1"] for e in entries),
            "mrr_res2": mean(e["hit_reciprocal_rank_res2"] for e in entries),
            "hit_rate_res1": mean(e["hit_res_1"] for e in entries),
            "hit_rate_res2": mean(e["hit_res_2"] for e in entries),
            "n": len(entries),
        }

    return summary
from pathlib import Path
def eval_transformed_images(ret:Retriever,tformed_dir:str,ks=[1,2,3,5,10,20,30,50,75,100]):
    tformed_dir = Path(tformed_dir)
    all_metrics = dict()
    for img_path in tformed_dir.iterdir():
        if not(img_path.is_file() and img_path.suffix.lower() in image_extensions):
            continue
        original_doc_id = 'img_' + str(img_path.stem)
        res1,_ = search_by_doc_id(ret,original_doc_id,max(ks))
        res2 = search_by_filepath(ret,str(img_path),max(ks))
        for k in ks:
            if k in all_metrics:
                all_metrics[k].append(modified_image_metrics(res1,res2,original_doc_id,k))
            else:
                all_metrics[k]= [modified_image_metrics(res1,res2,original_doc_id,k)]


    return mean_metrics(all_metrics) 


        

def main():

    logger.warning("Only images supported")
    parser = argparse.ArgumentParser(description="Load data into qdrant, compute metrics or query")

    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dataset", type=str,default='scifact')

    args = parser.parse_args()

    ret = get_retriever(args.config,args.dataset)


    # doc_to_search = "img_000000000776"
    doc_to_search = "img_000000000885"



    # filepath = str(TRANSFORMED_DATASETS/ "coco_cv_transforms/000000000776.jpg")
    filepath = str(ROOT / "notebooks/swapped_gender.png")

    query_img = Image.open(filepath).convert("RGB")
    res = search_by_filepath(ret,filepath)

    show_close_images(query_img,res)
    plt.show()




if __name__ == "__main__":
    main()
