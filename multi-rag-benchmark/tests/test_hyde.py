import glob
from src.config import load_config
from src.ingestion.loader import load_document; from src.chunking.chunker import chunk_records
from src.embeddings.embedder import HashEmbedder; from src.indexing.vector_index import VectorIndex
from src.retrieval.hyde import HyDERAG, parse_hypotheses

CH = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f))]

class FakeLLM:
    def __init__(self): self.calls = []
    def generate(self, system, user):
        self.calls.append((system, user))
        if "hypothetical passages" in system:
            return {"text": "Section 999 of the Fictional Act allows credit if the vendor filed.\n###\nBusiness rule: purchases tax is refundable when supplier returns are filed.\n###\nException: no credit when supplier return is missing.\n###\nextra fourth", "output_tokens": 5}
        return {"text": "Answer [Source: doc]", "output_tokens": 3}

def test_parse_limits_to_n():
    assert len(parse_hypotheses("a\n###\nb\n###\nc\n###\nd", 3)) == 3

def test_hyde_never_leaks_hypotheses_into_answer_prompt():
    cfg = load_config("tax"); idx = VectorIndex(HashEmbedder()); idx.add(CH)
    llm = FakeLLM(); r = HyDERAG(idx, llm, cfg).answer("Can I claim credit if my vendor did not file?", "tax")
    synth_system, synth_user = llm.calls[-1]
    assert "Section 999" not in synth_user and "Fictional Act" not in synth_user
    assert len(r["trace"]["hypotheses"]) == 3 and len(r["trace"]["per_query_chunk_ids"]) == 4
    assert all(c["chunk_id"] in {x.chunk_id for x in CH} for c in r["citations"])
    assert r["engine"] == "hyde"

def test_hyde_respects_practice_area():
    cfg = load_config("grc"); idx = VectorIndex(HashEmbedder()); idx.add(CH)
    hits = HyDERAG(idx, FakeLLM(), cfg).retrieve("credit vendor", "grc")
    assert hits and all(h["metadata"]["practice_area"] == "grc" for h in hits)
