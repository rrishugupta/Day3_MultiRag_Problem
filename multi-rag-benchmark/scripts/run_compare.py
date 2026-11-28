"""Standard vs HyDE, same corpus/questions/LLM/prompt. Usage: python scripts/run_compare.py [top_k]"""
import sys, glob, json, dataclasses
sys.path.insert(0, ".")
from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records
from src.embeddings.embedder import BGEEmbedder
from src.indexing.vector_index import VectorIndex
from src.retrieval.standard import StandardRAG
from src.retrieval.hyde import HyDERAG
from src.evaluation.run_benchmark import run
from src.llm import ClaudeLLM

k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
cfg = dataclasses.replace(load_config(), top_k=k)
chunks = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f), cfg.chunk_size, cfg.chunk_overlap)]
idx = VectorIndex(BGEEmbedder(cfg.embedding_model, cfg.embedding_dimensions)); idx.add(chunks)
synth = ClaudeLLM(model="anthropic/claude-sonnet-5.5")
judge = ClaudeLLM(model="anthropic/claude-haiku-5.5", effort="low", max_tokens=3000)

from src.graph.store import KnowledgeGraph
from src.workflows.graph_rag import GraphRAG
want = sys.argv[2].split(",") if len(sys.argv) > 2 else ["standard", "hyde", "graph"]
engines = {"standard": lambda: StandardRAG(idx, synth, cfg), "hyde": lambda: HyDERAG(idx, synth, cfg),
           "graph": lambda: GraphRAG(idx, KnowledgeGraph.load("data/parsed/graph_facts.json"), chunks, synth, cfg)}
res = {}
for name, eng in ((n, engines[n]()) for n in want):
    res[name] = run(eng, cfg, generate=True, judge=judge, repeats=1)
    print(name, json.dumps(res[name], indent=1), flush=True)
