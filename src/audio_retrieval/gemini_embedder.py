from common.paths import *
from common.utils import _call_exponential_backoff
from common.types import *

import hashlib
import json
import logging 
import os
from tqdm import tqdm
from google import genai
from langchain_classic.storage import LocalFileStore

from google.genai import types

logger = logging.getLogger(__name__)

class GeminiMultimodalEmbedder:
    """
    Multimodal embedder, for caching I use manual serialization/deserialiaztion as langchain cache only works with text embedding
    """
    def __init__(self, model_name: str = "models/gemini-embedding-2",batch_size = 100):
        cache_dir = CACHE / "multimodal_embeddings"
        self.store = LocalFileStore(str(cache_dir))
        self.model_name = model_name
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        if batch_size > 100:
            raise ValueError("Gemini API cannot embed batches bigger than 100, provide a smaller batch size")
        self.batch_size = batch_size

    def _get_content_hash(self, item: DenseEmbeddingInput) -> str:

        """
        Creates key for caching based on byte content of the file, not on the filename,
        useful for non-text data like audio
        If a filepath is passed as item read the file
        """

        # if item.media_type == MediaType.AUDIO and isinstance(item.content, (str, Path)):
        if item.media_type in (MediaType.AUDIO, MediaType.IMAGE) and isinstance(item.content, (str, Path)):
            with open(item.content, "rb") as f:
                data = f.read()
        elif item.media_type == MediaType.TEXT:
            if not isinstance(item.content, str):
                raise TypeError("Text input must be str")
            data = item.content.encode()
        elif isinstance(item.content, bytes):
            data = item.content
        else:
            raise TypeError(
                f"Unsupported content type: {type(item.content)}"
            )
        content_hash = hashlib.sha256(data).hexdigest()
        return f"{self.model_name}_{content_hash}"

    def embed_batch(
        self,
        inputs: list[DenseEmbeddingInput]
    ) -> list[list[float]]:


        results = [None] * len(inputs)
        missing_indices = []
        cache_keys = [self._get_content_hash(item) for item in inputs]

        cached_values = self.store.mget(cache_keys)
        for i, val in enumerate(cached_values):
            if val is not None:
                results[i] = json.loads(val.decode())
            else:
                missing_indices.append(i)

        if missing_indices:
            for start in tqdm(range(0, len(missing_indices), self.batch_size),desc="Requesting missing indices to be embedded"):
                batch_indices = missing_indices[start:start + self.batch_size]
                # use a lsit of contents to force batch
                # otherwise Gemini api does multimodal fusion
                content_list = []
                for idx in tqdm(batch_indices):
                    item = inputs[idx]

                    if item.media_type == MediaType.AUDIO:
                        if isinstance(item.content, (str, Path)):
                            file_ref = self.client.files.upload(file=str(item.content))
                            content = types.Content(
                                parts=[types.Part.from_uri(
                                    file_uri=file_ref.uri,
                                    mime_type="audio/wav"
                                )]
                            )

                        elif isinstance(item.content, bytes):
                            content = types.Content(
                                parts=[types.Part.from_bytes(
                                    data=item.content,
                                    mime_type="audio/wav"
                                )]
                            )
                        else:
                            raise TypeError("Audio input must be Path, str, or bytes")
                    elif item.media_type == MediaType.TEXT:
                        if not isinstance(item.content, str):
                            raise TypeError("Text input must be str")
                        content = types.Content(
                            parts=[types.Part.from_text(text=item.content)]
                        )
                    elif item.media_type == MediaType.IMAGE:
                        file_ref = self.client.files.upload(file=str(item.content))
                        content = types.Content(
                            parts=[
                                types.Part.from_uri(
                                    file_uri=file_ref.uri,
                                    mime_type="image/png"
                                )
                            ]
                        )
                    else:
                        raise ValueError(
                            f"Unsupported modality: {item.media_type}"
                        )

                    content_list.append(content)

                # geminiembedding2 accepts a list of contents and returns a list of Embeddings
                response = _call_exponential_backoff(
                    lambda: self.client.models.embed_content(
                        model=self.model_name,
                        contents=content_list,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT"
                        ),
                    ),
                    initial_delay=10
                )

                to_cache = []
                for i, emb_data in enumerate(response.embeddings):
                    actual_idx = batch_indices[i]
                    embedding = emb_data.values

                    results[actual_idx] = embedding
                    to_cache.append((
                        cache_keys[actual_idx],
                        json.dumps(embedding).encode()
                    ))

                if to_cache:
                    self.store.mset(to_cache)
        assert all(r is not None for r in results)
        return results


