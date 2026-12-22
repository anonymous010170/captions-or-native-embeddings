from benchmark_app.dataset_loaders import *
from benchmark_app.retriever import Retriever
from common.paths import DATASETS

from image_retrieval.VLM_caption_COCO import save_beir_format
import argparse

def main():
    '''
    ASSUMES 1 DOC RELEVANT FOR EVERY QUERY, GENERALIZE IF NECESSARY
    '''
    parser = argparse.ArgumentParser(description=
                                     "Inverts a BEIR formatted dataset by swapping queries and corpus, also changes qrels to be inverted")
    parser.add_argument("--dataset-to-invert", type=str, required=True)
    args = parser.parse_args()
    dataset_path = DATASETS / args.dataset_to_invert
    inverted_dataset_path = DATASETS / ("inverted_"+args.dataset_to_invert)

    ret = Retriever(None,None,None,None)

    load_beir_dataset(ret,dataset_path)


    temp = {}

    for k, v in ret.queries.items():
        temp[k] = {"text": v}

    ret.queries = {}
    for k, v in ret.corpus.items():
        ret.queries[k] = v["text"]

    ret.corpus = temp

    inverted_qrels = {}

    for caption_id, rels in ret.qrels.items():

        image_id = next(iter(rels.keys()))

        if image_id not in inverted_qrels:
            inverted_qrels[image_id] = {}

        inverted_qrels[image_id][caption_id] = 1

    ret.qrels = inverted_qrels


    save_beir_format(ret,inverted_dataset_path)

if __name__ == "__main__":
    main()
