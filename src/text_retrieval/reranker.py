from sentence_transformers import CrossEncoder
import torch

class Reranker:
    def __init__(self,model:str):
        if torch.cuda.is_available():
            device = "cuda" # NVIDIA
        elif torch.backends.mps.is_available():
            device = "mps"   # MAC 
        else:
            device = "cpu"
        self.reranker_name = model
        self.reranker = CrossEncoder(model,device=device)
        if device == "cuda":
            self.reranker.model.half()




    def rerank(self, query, hits, top_k, batch_size=200):
            pairs = [(query, hit.payload["text"]) for hit in hits]

            scores = []

            for i in range(0, len(pairs), batch_size):
                batch = pairs[i:i + batch_size]
                batch_scores = self.reranker.predict(batch)
                scores.extend(batch_scores)

            reranked = list(zip(hits, scores))

            reranked.sort(key=lambda x: x[1], reverse=True)

            return [(hit, score) for hit, score in reranked[:top_k]]

    # def rerank(self, query, hits, top_k):
    #     pairs = [(query, hit.payload["text"]) for hit in hits]
    #     scores = self.reranker.predict(pairs)
    #     #print(f"Score range: {min(scores):.3f} to {max(scores):.3f}")  # are scores all the same?
    #
    #     reranked = list(zip(hits, scores))
    #
    #
    #
    #     reranked.sort(key=lambda x: x[1], reverse=True)
    #     return [(hit, score) for hit, score in reranked[:top_k]]
