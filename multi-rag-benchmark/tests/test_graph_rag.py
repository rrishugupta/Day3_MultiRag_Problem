import glob
from src.config import load_config
from src.ingestion.loader import load_document; from src.chunking.chunker import chunk_records
from src.embeddings.embedder import HashEmbedder; from src.indexing.vector_index import VectorIndex
from src.graph.store import KnowledgeGraph
from src.workflows.graph_rag import GraphRAG
from src.workflows.formatting import validate_token_footer
CH = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f))]
def _kg():
    c6 = next(c for c in CH if "Clause 6" in c.text and "grc_synthetic_kyc" in c.metadata.source_file)
    c7 = next(c for c in CH if "Clause 7" in c.text and "grc_synthetic_kyc" in c.metadata.source_file)
    return KnowledgeGraph().add_facts([
        {"source": "Suspicious Transaction Report", "relation": "FILED_WITH", "target": "FIU", "source_chunk_id": c6.chunk_id, "evidence": "e"},
        {"source": "Failure to file STR", "relation": "ATTRACTS_PENALTY", "target": "Schedule A", "source_chunk_id": c7.chunk_id, "evidence": "e"},
        {"source": "Suspicious Transaction Report", "relation": "SUBJECT_OF", "target": "Failure to file STR", "source_chunk_id": c7.chunk_id, "evidence": "e"}]), c6, c7
class LLM:
    def generate(self, s, u): return {"text": "Penalty per Schedule A [doc_00000000/page_1/chunk_999]", "output_tokens": 7}
def test_graph_rag_workflow_end_to_end():
    kg, c6, c7 = _kg(); idx = VectorIndex(HashEmbedder()); idx.add(CH)
    r = GraphRAG(idx, kg, CH, LLM(), load_config("grc")).answer("What happens if the STR is not filed with the FIU?", "grc")
    assert validate_token_footer(r["answer"]) and "Evidence validation warning" in r["answer"]   # fabricated citation flagged
    assert {c6.chunk_id, c7.chunk_id} <= set(r["trace"]["graph_ids"]) and "Suspicious Transaction Report" in r["trace"]["entities"]
    assert [n["node"] for n in r["trace"]["nodes"]][0] == "expand" and r["trace"]["nodes"][-1]["node"] == "format_response"
def test_toggles_change_pipeline():
    kg, *_ = _kg(); idx = VectorIndex(HashEmbedder()); idx.add(CH)
    r = GraphRAG(idx, kg, CH, LLM(), load_config("grc"), toggles={"graph_search": False, "validation": False}).answer("STR FIU", "grc")
    assert not r["trace"]["graph_ids"] and "validate" not in [n["node"] for n in r["trace"]["nodes"]]
def test_bounded_retry_when_nothing_retrieved():
    kg, *_ = _kg(); idx = VectorIndex(HashEmbedder()); idx.add(CH)
    r = GraphRAG(idx, kg, CH, LLM(), load_config("grc"), toggles={"vector_search": False}).answer("zzz nothing", "grc")
    assert r["trace"]["retries"] == 1
