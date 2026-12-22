from PIL import Image
from audio_retrieval.gemini_embedder import GeminiMultimodalEmbedder
from text_retrieval.text_embedder import TextEmbedder 
from text_retrieval.sparse_embedder import SparseEmbedder 
from image_retrieval.image_text_embedder import ImageTextEmbedder
from common.types import *
from common.paths import *
from common.utils import *

import logging

logger = logging.getLogger(__name__)

class Embedder:
    def __init__(self,backend,vector_size,dense_name,sparse_name,batch_size=64):
        # embedding model
        
        print(backend)
        if backend == "google":
            self.dense_model =  GeminiMultimodalEmbedder(model_name=dense_name,batch_size = batch_size)
        elif backend in ["openclip","jinav4","jinav5","dinov2"]:
            self.dense_model = ImageTextEmbedder(backend,dense_name)
        else:
            self.dense_model =  TextEmbedder(backend = backend, dense_name=dense_name,batch_size=batch_size)

        if sparse_name is not None:
            self.sparse_model = SparseEmbedder(model_name=sparse_name,batch_size=batch_size)
        else:
            self.sparse_model = None

        self.dense_vector_size= vector_size 
        self.batch_size = batch_size




    def embed_batch(self,
                    inputs_to_dense: list[DenseEmbeddingInput],
                    inputs_to_sparse: list[str] | None = None,
                    )-> list[dict]:
        '''
        Embeds a batch of medias using dense and sparse model, 
        if the data is TEXT you can just pass the inputs_to_dense, if the data is some
        other type of media you need to pass str list inputs_to_sparse since sparse vectors
        are text only
            Args:
                inputs_to_dense: list of DenseEmbeddingInput, contains the media to embed using the dense embedder
                and also the data to embed using the sparse embedder if inputs_to_sparse is None
                inputs_to_sparse: list of str, contains the text to embed using the sparse embedder
            Returns:
                List of dicts containing both dense and sparse embeddings, sparse embeddings are alrady in indices/values CSR format
        '''
        if inputs_to_sparse is None:
            inputs_to_sparse= [
                            x.content
                            for x in inputs_to_dense 
                            if x.media_type == MediaType.TEXT
                            and isinstance(x.content, str)
                        ]

        # TODO: maybe not needed, duck typing already takes care of differences
        if isinstance(self.dense_model, TextEmbedder):
            dense_vecs = self.dense_model.embed_batch(inputs_to_dense)
        elif isinstance(self.dense_model, GeminiMultimodalEmbedder):
            dense_vecs = self.dense_model.embed_batch(inputs_to_dense)
        elif isinstance(self.dense_model, ImageTextEmbedder):
            dense_vecs = self.dense_model.embed_batch(inputs_to_dense)
        else:
            raise NotImplementedError("embedder not supported")

        if self.sparse_model is not None:
            sparse_vecs = self.sparse_model.embed_batch(inputs_to_sparse)
        else:
            sparse_vecs = [None] * len(dense_vecs)
        return [{"dense": d, "sparse": s} for d, s in zip(dense_vecs, sparse_vecs)]


# def embed(self,item:DenseEmbeddingInput):
#     return self.embed_batch([item])[0]
