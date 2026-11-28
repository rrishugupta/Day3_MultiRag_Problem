"""Build data/parsed/graph_facts.json from the corpus (LLM extraction + provenance guard). Usage: python scripts/build_graph.py"""
import sys, glob, json, time
sys.path.insert(0, ".")
from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records
from src.graph.extract import extract_all
from src.graph.store import KnowledgeGraph
from src.llm import ClaudeLLM
cfg = load_config()
chunks = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f), cfg.chunk_size, cfg.chunk_overlap)]
llm = ClaudeLLM(model="anthropic/claude-haiku-5.5", effort="low", max_tokens=1500)
t = time.time(); facts = extract_all(chunks, llm); print(f"{len(chunks)} chunks -> {len(facts)} facts in {time.time()-t:.0f}s")
kg = KnowledgeGraph().add_facts(facts); kg.save("data/parsed/graph_facts.json")
print("nodes", kg.g.number_of_nodes(), "edges", kg.g.number_of_edges())
