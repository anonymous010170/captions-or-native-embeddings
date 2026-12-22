from common.types import *

from beir.datasets.data_loader import GenericDataLoader
import os
import logging
logger = logging.getLogger(__name__)

# for beir
def load_beir_dataset(ret, data_path, split="test"):
    ret.corpus, ret.queries, ret.qrels = GenericDataLoader(data_folder=data_path).load(split=split)
# for coco
def load_coco_dataset(ret,
                      image_dir: str,
                      corpus_media_type:MediaType, 
                      queries_media_type:MediaType, 
                      split: str = "validation",):
    """
    Loads the phiyodr/coco2017 dataset from Hugging Face and binds 
    it to local image files using the exact grouped schema.
    """
    regular_coco = corpus_media_type == MediaType.IMAGE and queries_media_type == MediaType.TEXT
    inverted_coco = corpus_media_type == MediaType.TEXT and queries_media_type == MediaType.IMAGE

    if not (regular_coco or inverted_coco):
        logger.info(f"reg {regular_coco}, inverted {inverted_coco}")
        raise ValueError(f"load_coco_dataset only supports:\n - image corpus and text queries or vice versa")
    # huggingface 
    #
    from datasets import load_dataset

    print("IMAGE DIR ", image_dir)

    logger.info(f"Loading COCO dataset ({split}) from hugging face and pairing with local images in {image_dir}")
    hf_dataset = load_dataset("phiyodr/coco2017", split=split)

    ret.corpus = {}
    ret.queries = {}
    ret.qrels = {}

    for row in hf_dataset:
        # image filepath formatted to match MS-COCO
        image_id_str = str(row["image_id"]).zfill(12)
        image_filename = f"{image_id_str}.jpg"
        full_image_path = os.path.join(image_dir, image_filename)

        # Fallback to skip if image download failed
        if not os.path.exists(full_image_path):
            continue


        doc_id = f"img_{image_id_str}"
        if doc_id not in ret.corpus:
            ret.corpus[doc_id] = {
                "filepath": full_image_path,
                "title": ""
            }

        # each image can have more than 1 caption
        for caption_id, caption_text in zip(row["ids"], row["captions"]):
            query_id = f"query_{caption_id}"
            ret.queries[query_id] = caption_text
            ret.qrels[query_id] = {doc_id: 1}

    if inverted_coco:
        '''
        ASSUMES 1 DOC RELEVANT FOR EVERY QUERY, GENERALIZE IF NECESSARY
        '''
        # NOTE: swap corpus and queries
        temp = {}

        for k,v in ret.queries.items():
            temp[k] = {"text":v}
        ret.queries = {}
        for k,v in ret.corpus.items():
            ret.queries[k] = v["filepath"]
        ret.corpus = temp

        # NOTE: invert qrels to match corpus and query swap
        # inverted_qrels = {}
        # for k,v in ret.qrels.items():
        #     inverted_qrels[next(iter(v.keys()))] = {k:1}
        # ret.qrels = inverted_qrels
        #
        inverted_qrels = {}

        for caption_id, rels in ret.qrels.items():

            image_id = next(iter(rels.keys()))

            if image_id not in inverted_qrels:
                inverted_qrels[image_id] = {}

            inverted_qrels[image_id][caption_id] = 1

        ret.qrels = inverted_qrels


    logger.info(f"Loaded {len(ret.corpus)} images and {len(ret.queries)} captions successfully.")
