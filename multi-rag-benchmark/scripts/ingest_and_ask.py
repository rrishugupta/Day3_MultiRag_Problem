"""Usage: python scripts/ingest_and_ask.py tax "When can I claim input tax credit?" [--offline]"""
import sys, glob
sys.path.insert(0, ".")
from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records
from src.indexing.vector_index import VectorIndex
from src.retrieval.standard import StandardRAG

area, q = sys.argv[1], sys.argv[2]
offline = "--offline" in sys.argv
cfg = load_config(area)
if offline:
    from src.embeddings.embedder import HashEmbedder; emb = HashEmbedder()
else:
    from src.embeddings.embedder import BGEEmbedder; emb = BGEEmbedder(cfg.embedding_model, cfg.embedding_dimensions)
chunks = [c for f in glob.glob("data/raw/**/*.md", recursive=True) for c in chunk_records(load_document(f), cfg.chunk_size, cfg.chunk_overlap)]
idx = VectorIndex(emb, path="data/parsed/chroma"); idx.add(chunks)
if "--retrieve-only" in sys.argv:
    for h in idx.search(q, area, cfg.top_k): print(round(h["score"], 3), h["chunk_id"], h["text"][:80])
else:
    from src.llm import ClaudeLLM
    r = StandardRAG(idx, ClaudeLLM(), cfg).answer(q, area); print(r["answer"]); print(r["metrics"])
