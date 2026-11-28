from src.workflows.formatting import *
from src.config import load_config
from src.schemas import GraphFact, SourceMetadata
from src.prompts.system import build_system_prompt
import pytest

def test_single_terminal_footer():
    r = append_token_estimate("## Answer\nText [Source: X, p.1]")
    assert validate_token_footer(r) and r.endswith("tokens*")
    assert r.count("Estimated Output Tokens") == 1

def test_existing_footer_replaced():
    r = append_token_estimate(append_token_estimate("hello world"))
    assert validate_token_footer(r)

def test_min_one_token():
    assert estimate_output_tokens("") == 1
    assert "~1 tokens" in append_token_estimate("")

def test_heavy_overhead():
    t = "x" * 400
    assert estimate_output_tokens(t) == 100 and estimate_output_tokens(t, True) == 113

def test_commas_accepted():
    assert validate_token_footer("a\n---\n*Estimated Output Tokens: ~1,234 tokens*")

def test_malformed_or_duplicate_rejected():
    assert not validate_token_footer("a")
    assert not validate_token_footer("a\n---\n*Estimated Output Tokens: ~5 tokens* trailing")

def test_citations_above_footer():
    r = append_token_estimate("Claim [Source: A]\n\n## Evidence gap\nNone")
    assert r.index("[Source: A]") < r.index("Estimated Output")

def test_node_and_telemetry():
    out = format_response({"answer": "abcd" * 10})
    assert out["estimated_output_tokens"] == 10 and validate_token_footer(out["formatted_answer"])
    assert token_telemetry(742, 701)["estimation_variance_percent"] == 5.85

def test_config_identical_and_fingerprint():
    assert load_config().fingerprint() == load_config().fingerprint()
    c = load_config("tax"); assert (c.chunk_size, c.chunk_overlap, c.hyde_passages, c.graph_hops, c.rrf_constant) == (600, 60, 3, 2, 60)

def test_edge_requires_provenance():
    with pytest.raises(ValueError): GraphFact("RBI", "ISSUES", "KYC", "")
    with pytest.raises(ValueError): SourceMetadata("d", "f", "bogus", "act")

def test_prompt_order():
    p = build_system_prompt("tax")
    assert p.index("# Role") < p.index("guardrails") < p.index("Token Estimation")
