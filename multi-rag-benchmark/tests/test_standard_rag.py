from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records, count_tokens
from src.embeddings.embedder import HashEmbedder
from src.indexing.vector_index import VectorIndex
from src.retrieval.fusion import rrf
from src.retrieval.standard import StandardRAG
from src.workflows.formatting import validate_token_footer
import glob

CHUNKS = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f))]

class FakeLLM:
    def generate(self, system, user): return {"text": "ICC needs supplier filing. [Source: x]\n\n---\n*Estimated Output Tokens: ~999 tokens*", "output_tokens": 12}

def test_provenance_and_clause_boundaries():
    assert all(c.metadata.page and (c.metadata.section or c.metadata.clause) for c in CHUNKS)
    core = [c for c in CHUNKS if "distractor" not in c.metadata.source_file]
    assert len({c.text.split("\n")[0] for c in core}) == len(core)  # clauses not merged
    assert all(c.text.count("\n") < 3 for c in CHUNKS)  # each chunk is one clause block
    assert all(c.chunk_id.startswith(c.metadata.document_id) for c in CHUNKS)

def test_oversized_clause_splits_with_overlap():
    from src.schemas import SourceMetadata
    md = SourceMetadata("d", "f", "tax", "act", page=1)
    cs = chunk_records([{"text": "word " * 1000, "metadata": md}], 600, 60)
    assert len(cs) > 1 and all(count_tokens(c.text) <= 610 for c in cs)

def test_rrf():
    a, b = [{"chunk_id": "x"}, {"chunk_id": "y"}], [{"chunk_id": "y"}, {"chunk_id": "z"}]
    assert rrf([a, b])[0]["chunk_id"] == "y"

def test_practice_area_filter_and_answer():
    cfg = load_config("tax"); idx = VectorIndex(HashEmbedder()); idx.add(CHUNKS)
    hits = idx.search("input tax credit supplier filed return", "tax", 3)
    assert hits and all(h["metadata"]["practice_area"] == "tax" for h in hits)
    assert "Section 1" in hits[0]["text"]
    for hybrid in (False, True):
        r = StandardRAG(idx, FakeLLM(), cfg, hybrid=hybrid, corpus=CHUNKS).answer("When is input tax credit allowed?", "tax")
        assert validate_token_footer(r["answer"]) and "999" not in r["answer"]
        assert r["metrics"]["actual_output_tokens"] == 12 and r["citations"]
