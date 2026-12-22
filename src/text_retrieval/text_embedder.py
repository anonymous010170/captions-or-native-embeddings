from common.types import *
from common.paths import *
from common.utils import *
from common.utils import _call_exponential_backoff

import logging
import os
# cache is in langchain_classic module
from langchain_classic.storage import LocalFileStore
from langchain_classic.embeddings import CacheBackedEmbeddings

logger = logging.getLogger(__name__)

class TextEmbedder:
    def __init__(self, backend: str, dense_name: str = None, batch_size: int = 256):
        cache_dir = CACHE / "embeddings"
        self.backend = backend
        self.batch_size = batch_size
        if backend == "local":
            from sentence_transformers import SentenceTransformer
            device = get_device()
            base_model = SentenceTransformer(dense_name,device=device)
            self.model = base_model 
        elif backend == "openai":
            from langchain_openai import OpenAIEmbeddings
            # base model without the caching wrapper
            base_model = OpenAIEmbeddings(model=dense_name, api_key=os.environ["OPENAI_API_KEY"])
            store = LocalFileStore(cache_dir)
            self.model = CacheBackedEmbeddings.from_bytes_store(
                underlying_embeddings=base_model,
                document_embedding_cache=store,
                namespace=dense_name
            )
        else:
            raise ValueError("Invalid backend")


    def embed_batch(self, emb_inputs: list[DenseEmbeddingInput])-> list[list[float]]:
        ''' Embeds a batch of text documents using the dense model
            Args:
                emb_inputs: list of DenseEmbeddingInput, 
                it's expected that they are all with MediaType.TEXT and are all string
            Returns:
                List of dense embeddings (which are lists of floats)
        '''
        all_texts = all(item.media_type == MediaType.TEXT and isinstance(item.content, str) for item in emb_inputs)
        if not all_texts:
            raise ValueError("DenseEmbedder only supports text string inputs with TEXT MediaType")
        texts = [item.content for item in emb_inputs]

        if self.backend == "local":
            return self.model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True
            ).tolist()

        else:
            return _call_exponential_backoff(lambda: self.model.embed_documents(texts))

    # def embed(self, emb_input: DenseEmbeddingInput)-> list[float]:
    #     if emb_input.media_type != MediaType.TEXT or not isinstance(emb_input.content,str):
    #         raise ValueError(f"This embedder supports only text, you provided {emb_input.media_type} and {type(emb_input.content)}")
    #     text = emb_input.content
    #
    #     if self.backend == "local":
    #         return self.model.encode(text).tolist()
    #     else:
    #         # NOTE: I use embed_documents instead of embed_query because embed_query bypasses the cache lookup
    #         return _call_exponential_backoff(lambda: self.model.embed_documents([text])[0])
