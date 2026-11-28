"""Shared token-estimate post-processor used by Standard, HyDE and Graph RAG."""
from __future__ import annotations
import math, re

TOKEN_FOOTER_PATTERN = re.compile(r"\n---\n\*Estimated Output Tokens: ~[\d,]+ tokens\*\s*$")
ESTIMATION_METHOD = "characters_divided_by_4_plus_optional_12.5_percent"


def estimate_output_tokens(text: str, heavy_content: bool = False) -> int:
    base = len(text) / 4
    if heavy_content:
        base *= 1.125
    return max(1, math.ceil(base))


def append_token_estimate(answer: str, heavy_content: bool = False) -> str:
    clean = TOKEN_FOOTER_PATTERN.sub("", answer).rstrip()
    n = estimate_output_tokens(clean, heavy_content)
    return f"{clean}\n\n---\n*Estimated Output Tokens: ~{n:,} tokens*"


def validate_token_footer(response: str) -> bool:
    return len(TOKEN_FOOTER_PATTERN.findall(response)) == 1


def format_response(state: dict) -> dict:
    """LangGraph node: Synthesis -> Evidence Validation -> Format Response -> END."""
    raw, heavy = state["answer"], state.get("contains_heavy_content", False)
    return {
        "formatted_answer": append_token_estimate(raw, heavy),
        "estimated_output_tokens": estimate_output_tokens(TOKEN_FOOTER_PATTERN.sub("", raw).rstrip(), heavy),
    }


def token_telemetry(estimated: int, actual: int | None = None) -> dict:
    out = {"estimated_output_tokens": estimated, "actual_output_tokens": actual, "estimation_method": ESTIMATION_METHOD}
    if actual:
        var = estimated - actual
        out |= {"estimation_variance_tokens": var, "estimation_variance_percent": round(abs(var) / actual * 100, 2)}
    return out
