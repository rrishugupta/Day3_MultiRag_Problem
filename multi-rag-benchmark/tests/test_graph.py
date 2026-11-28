import glob, pytest
from src.ingestion.loader import load_document; from src.chunking.chunker import chunk_records
from src.graph.extract import extract_chunk, structural_facts
from src.graph.store import KnowledgeGraph
CH = [c for f in sorted(glob.glob("data/raw/*.md")) for c in chunk_records(load_document(f))]
class L:
    def generate(self, s, u):
        return {"text": '{"facts":[{"source":"Regulated entities","source_type":"Company","relation":"FILED_WITH","target":"FIU","target_type":"Authority","evidence":"file a suspicious transaction report with the Financial Intelligence Unit","confidence":0.9},'
                        '{"source":"X","relation":"INVENTS","target":"Y","evidence":"text that is not in the chunk"}]}'}
def test_provenance_guard_drops_unquoted_facts():
    c = next(c for c in CH if "Clause 6" in c.text)
    f = extract_chunk(c, L()); assert len(f) == 1 and f[0]["source_chunk_id"] == c.chunk_id
def test_edge_without_provenance_rejected_and_alias_resolved():
    kg = KnowledgeGraph().add_facts([{"source": "FIU", "relation": "R", "target": "A", "source_chunk_id": ""},
                                      {"source": "FIU", "relation": "R", "target": "ITC", "source_chunk_id": "c1", "evidence": "e"},
                                      {"source": "Financial Intelligence Unit", "relation": "S", "target": "B", "source_chunk_id": "c2", "evidence": "e"}])
    assert kg.g.number_of_edges() == 2 and "Financial Intelligence Unit" in kg.g and "FIU" not in kg.g and "Input Tax Credit" in kg.g
    assert "FIU" in kg.g.nodes["Financial Intelligence Unit"]["mentions"]   # original term stays auditable
def test_two_hop_traversal_with_provenance():
    kg = KnowledgeGraph().add_facts([{"source": "A", "relation": "R", "target": "B", "source_chunk_id": "c1", "evidence": "e"},
                                      {"source": "B", "relation": "R", "target": "C", "source_chunk_id": "c2", "evidence": "e"},
                                      {"source": "C", "relation": "R", "target": "D", "source_chunk_id": "c3", "evidence": "e"}])
    assert {f["source_chunk_id"] for f in kg.traverse(["A"], 2)} == {"c1", "c2"}
    assert {f["source_chunk_id"] for f in kg.traverse(["A"], 1)} == {"c1"}
def test_structural_facts_have_chunk_ids():
    assert all(f["source_chunk_id"] for f in structural_facts(CH))
