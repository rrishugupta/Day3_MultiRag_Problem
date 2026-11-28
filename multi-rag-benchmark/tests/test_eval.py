import json
from src.evaluation.metrics import *
from src.evaluation.run_benchmark import run
from src.config import load_config

def H(f, lab): return {"metadata": {"source_file": f, "section": lab, "clause": ""}}

def test_source_match_word_boundary():
    h = {"metadata": {"source_file": "a", "section": "", "clause": "Clause 11.1 MAC"}}
    assert not source_matches(h, "a|Clause 1") and source_matches(h, "a|Clause 11.1")
    h2 = {"metadata": {"source_file": "a", "section": "", "clause": "Clause 8.2 X"}}
    assert not source_matches(h2, "a|Clause 8")

def test_rcr():
    hits = [H("a", "Section 1. x")]
    assert retrieval_context_recall(hits, ["a|Section 1", "a|Section 2"]) == 0.5
    assert retrieval_context_recall(hits, []) is None

def test_faithfulness_and_latency():
    r = faithfulness("The cap is twenty percent of price. Invented penalty applies to everyone always.\n\n---\n*Estimated Output Tokens: ~5 tokens*", "cap is twenty percent", lambda c, e: "cap" in c)
    assert r["score"] == 0.5 and len(r["claims"]) == 2
    assert latency_summary([1, 2, 3, 4, 100])["p95_ms"] == 100

def test_questions_balanced_and_valid():
    qs = json.load(open("data/eval/questions.json"))
    assert {q["question_type"] for q in qs} >= {"direct_fact", "paraphrase", "multi_hop", "temporal", "unanswerable"}
    assert all((not q["answerable"]) == (not q["gold_sources"]) for q in qs)

def test_benchmark_runs_offline(tmp_path):
    import glob
    from src.ingestion.loader import load_document; from src.chunking.chunker import chunk_records
    from src.embeddings.embedder import HashEmbedder; from src.indexing.vector_index import VectorIndex; from src.retrieval.standard import StandardRAG
    cfg = load_config(); ch = [c for f in sorted(glob.glob("data/raw/**/*.md", recursive=True)) for c in chunk_records(load_document(f))]
    idx = VectorIndex(HashEmbedder()); idx.add(ch)
    s = run(StandardRAG(idx, None, cfg), cfg, out_dir=str(tmp_path), repeats=1)
    assert 0 <= s["mean_rcr"] <= 1 and list(tmp_path.iterdir())
