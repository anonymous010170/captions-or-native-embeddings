from common.utils import *
from fastembed import SparseTextEmbedding
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
import torch.nn.functional as F

class SparseEmbedder:
    def __init__(self, model_name: str = None,
                 batch_size: int = 32):
        self.batch_size = batch_size
        self.device =  get_device()
        self.model_name = model_name

        if model_name == "Qdrant/bm25":
            self.model = SparseTextEmbedding(model_name=model_name)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()


    def _splade_vectors(self, texts: list[str]) -> list[dict]:
        """
        Encode texts with SPLADE.
        Applies ReLU(log(1 + logits)) and max pooling over token dim (instead of avg pool)
        to produce one sparse vector per text.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**encoded).logits          # (B, seq_len, vocab)

        # SPLADE activation: log-saturation after ReLU, then max-pool over tokens
        activated = torch.log1p(F.relu(logits))            # (B, seq_len, vocab)
        # mask padding tokens before max-pool
        attn_mask = encoded["attention_mask"].unsqueeze(-1) # (B, seq_len, 1)
        activated = activated * attn_mask
        vecs = activated.max(dim=1).values                  # (B, vocab)

        results = []
        for vec in vecs:
            # keep only non-zero entries for a sparse representation
            nonzero = vec.nonzero(as_tuple=True)[0]
            results.append({
                "indices": nonzero.cpu().tolist(),
                "values":  vec[nonzero].cpu().tolist(),
            })
        return results

    def embed(self, text: str) -> dict:
        if self.model_name == "Qdrant/bm25":
            encoded = next(self.model.embed(text))
            return {
                "indices": encoded.indices.tolist(),
                "values":  encoded.values.tolist(),
            }
        else:  # splade
            return self._splade_vectors([text])[0]

    def embed_batch(self, texts: list[str]) -> list[dict]:
        if self.model_name == "Qdrant/bm25":
            results = []
            for vec in self.model.embed(texts, batch_size=self.batch_size):
                results.append({
                    "indices": vec.indices.tolist(),
                    "values":  vec.values.tolist(),
                })
            return results
        else:  # splade — manual batching to avoid OOM
            results = []
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i: i + self.batch_size]
                results.extend(self._splade_vectors(chunk))
            return results
