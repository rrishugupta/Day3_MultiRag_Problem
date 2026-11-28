"""ChromaDB HNSW (cosine) index; each record keeps chunk_id, text, source metadata, practice_area."""
from __future__ import annotations
import chromadb
from src.schemas import Chunk


class VectorIndex:
    def __init__(self, embedder, path: str | None = None, name: str = "chunks"):
        self.embedder = embedder
        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        safe = f"{name}_{embedder.model_name}".replace("/", "_").replace("-", "_").replace(".", "_")[:60]
        try: client.delete_collection(safe)
        except Exception: pass
        self.col = client.create_collection(safe, metadata={"hnsw:space": "cosine", "embedding_model": embedder.model_name})

    def add(self, chunks: list[Chunk], batch=64):
        for i in range(0, len(chunks), batch):
            c = chunks[i:i + batch]
            self.col.add(
                ids=[x.chunk_id for x in c], documents=[x.text for x in c],
                embeddings=self.embedder.embed_documents([x.text for x in c]),
                metadatas=[{k: ("" if v is None else v) for k, v in vars(x.metadata).items()} for x in c])

    def search(self, query: str, practice_area: str | None = None, k: int = 8) -> list[dict]:
        r = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=k,
                           where={"practice_area": practice_area} if practice_area else None)
        return [{"chunk_id": i, "text": d, "metadata": m, "score": 1 - dist}
                for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
