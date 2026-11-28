"""Batched embeddings. Model name/version is persisted with the index to prevent mixed-model comparisons."""
from __future__ import annotations
import hashlib, math

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbedder:
    def __init__(self, model_name="BAAI/bge-large-en-v1.5", dim=1024, batch_size=32):
        from sentence_transformers import SentenceTransformer
        self.model_name, self.dim, self.batch_size = model_name, dim, batch_size
        self.model = SentenceTransformer(model_name)
        assert self.model.get_sentence_embedding_dimension() == dim

    def embed_documents(self, texts): return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True).tolist()
    def embed_query(self, q): return self.model.encode([BGE_QUERY_PREFIX + q], normalize_embeddings=True)[0].tolist()


class HashEmbedder:
    """Deterministic bag-of-words embedder for offline tests ONLY - not a quality baseline."""
    def __init__(self, dim=256): self.model_name, self.dim = f"hash-bow-{dim}", dim
    def _v(self, t):
        v = [0.0] * self.dim
        for w in t.lower().split():
            v[int(hashlib.md5(w.strip('.,;:()').encode()).hexdigest(), 16) % self.dim] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1
        return [x / n for x in v]
    def embed_documents(self, texts): return [self._v(t) for t in texts]
    def embed_query(self, q): return self._v(q)
