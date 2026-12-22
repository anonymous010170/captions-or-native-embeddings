from .embedder import Embedder
from text_retrieval.reranker import Reranker
from common.types import *

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SparseVectorParams,Prefetch,Fusion, FusionQuery, SparseVector
import uuid
from tqdm import tqdm
import os

import logging
logger = logging.getLogger(__name__)

class Retriever:

    def __init__(self, 
                 embedder:Embedder,
                 reranker:Reranker,
                 pre_rerank_top_k:int,
                 collection_name:str,
                 qdrant_host="localhost",
                 qdrant_port=6333,
                 batch_size = 256):
        self.embedder = embedder
        self.reranker = reranker

        # how many hits to retrieve before reranking
        # must be higher than final top_k 
        self.pre_rerank_top_k= pre_rerank_top_k
        
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port,timeout=300)
        #print(self.client.get_collections())
        self.corpus = None
        self.queries = None
        self.qrels = None
        self.collection_name = collection_name
        self.batch_size = batch_size # size of batch of documents ingested into qdrant at once, might be different from embedders batch size



    def embed_and_index_corpus(self, corpus_media_type:MediaType):
        '''
        Embeds the whole corpus (dense+sparse) of the dataset loaded into the retriever and ingests the corpus into QDrant
        TODO: Only works with textual corpus, add multimedia if necessary
        '''
        logger.info("Embedding and Indexing corpus into qdrant")

        # delete if already exists dont cache old embeddings, we want indexing to recreate everything
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)


        collection_kwargs = {
            "collection_name": self.collection_name,
            "vectors_config": {
                "dense": VectorParams(
                    size=self.embedder.dense_vector_size,
                    distance=Distance.COSINE,
                ),
            },
        }

        # only add sparse vectors for text media type
        # TODO: maybe also captions could have sparse vectors
        if corpus_media_type == MediaType.TEXT and self.embedder.sparse_model is not None:
            collection_kwargs["sparse_vectors_config"] = {
                "sparse": SparseVectorParams()
            }

        self.client.create_collection(**collection_kwargs)

        points = []
        doc_ids = list(self.corpus.keys())[:]# unique ids of corpus docs 
        for i in tqdm(range(0, len(doc_ids), self.batch_size),desc="Embedding documents and indexing into db"):
            batch_ids = doc_ids[i:i+self.batch_size]

            if corpus_media_type == MediaType.TEXT:

                # TODO: maybe also captions could have sparse vectors
                texts = [self.corpus[doc_id]["text"] for doc_id in batch_ids]
                inputs = [DenseEmbeddingInput(text,MediaType.TEXT,prompt_type=PromptType.PASSAGE) for text in texts]
                # list of dicts storing both dense and sparse embeddingds
                # the sparse embeddings are already in the "CSR" indices-values format
                embeddings = self.embedder.embed_batch(inputs_to_dense=inputs)

                points = []
                for doc_id,text, emb_dict in zip(batch_ids,texts,embeddings):
                    dense = emb_dict["dense"]
                    if self.embedder.sparse_model is not None:
                        sparse = emb_dict["sparse"]
                        points.append(
                            PointStruct(
                                id=str(uuid.uuid4()),
                                vector={
                                    "dense": dense,
                                    "sparse": sparse
                                },
                                payload={
                                    "doc_id": doc_id,
                                    "text": text
                                }
                            )
                        )
                    else:
                        points.append(
                            PointStruct(
                                id=str(uuid.uuid4()),
                                vector={
                                    "dense": dense,
                                },
                                payload={
                                    "doc_id": doc_id,
                                    "text": text 
                                }
                            )
                        )


            elif corpus_media_type == MediaType.IMAGE:
                filepaths = [self.corpus[doc_id]["filepath"] for doc_id in batch_ids]
                inputs = [DenseEmbeddingInput(filepath,MediaType.IMAGE,prompt_type=PromptType.PASSAGE) for filepath in filepaths]
                embeddings = self.embedder.embed_batch(inputs_to_dense=inputs)

                points = []
                for doc_id,filepath, emb_dict in zip(batch_ids,filepaths,embeddings):
                    # TODO: only dense embeddings for images, for text embeddings only captions could work
                    dense = emb_dict["dense"]
                    points.append(
                        PointStruct(
                            id=str(uuid.uuid4()),
                            vector={
                                "dense": dense,
                            },
                            payload={
                                "doc_id": doc_id,
                                "filepath": filepath 
                            }
                        )
                    )
            else:
                raise ValueError(f"{corpus_media_type} not supported")


            self.client.upsert(collection_name=self.collection_name, points=points, wait = False)



    def _query_qdrant(self, query:str ,emb_dict, search_type="dense", top_k=10, return_raw = False):
        '''
        Function to search the vector db for matching documents
        Args:
            query: text string used only if reranker is enabled
            emb_dict: dict containing dense and sparse embeddings, used for vector search
            search_type: "dense", "sparse" or "hybrid". For dense, sparse or RRF search
            top_k: how many of the top results to return
        Returns:
            list of tuples (hit,score). With hit containing the retreived point and score the corresponding retrieval score 
            (after reranking if enabled and considering RRF if using "hybrid search")
        '''

        initial_search_top_k = self.pre_rerank_top_k if self.reranker is not None else top_k
        if search_type == "dense":
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=emb_dict["dense"],
                using="dense",
                limit=initial_search_top_k,
                with_payload=True
            )

        elif search_type == "sparse":
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=SparseVector(
                    indices=emb_dict["sparse"]["indices"],
                    values=emb_dict["sparse"]["values"]
                ),
                using="sparse",
                limit=initial_search_top_k,
                with_payload=True
            )

        elif search_type == "hybrid":
            results = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    Prefetch(
                        query=emb_dict["dense"],
                        using="dense",
                        limit=initial_search_top_k,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=emb_dict["sparse"]["indices"],
                            values=emb_dict["sparse"]["values"]
                        ),
                        using="sparse",
                        limit=initial_search_top_k,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=initial_search_top_k,
                with_payload=True
            )

        else:
            raise ValueError(f"Invalid mode {search_type}")

        if return_raw:
            return results.points

        if self.reranker is not None:
            return self.reranker.rerank(query, results.points, top_k)
        else:
            return [(hit, hit.score) for hit in results.points]

