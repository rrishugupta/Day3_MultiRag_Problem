import sys, glob, json
sys.path.insert(0, ".")
from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records
from src.indexing.vector_index import VectorIndex
from src.retrieval.standard import StandardRAG
from src.evaluation.run_benchmark import run
cfg = load_config()
if "--offline" in sys.argv:
    from src.embeddings.embedder import HashEmbedder; emb = HashEmbedder()
else:
    from src.embeddings.embedder import BGEEmbedder; emb = BGEEmbedder(cfg.embedding_model, cfg.embedding_dimensions)
chunks = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f), cfg.chunk_size, cfg.chunk_overlap)]
idx = VectorIndex(emb); idx.add(chunks)
for hybrid in (False, True):
    print("hybrid" if hybrid else "dense", json.dumps(run(StandardRAG(idx, None, cfg, hybrid, chunks), cfg), indent=1))
