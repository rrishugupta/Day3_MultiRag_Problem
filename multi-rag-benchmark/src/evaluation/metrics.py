"""KPIs: Retrieval Context Recall, Faithfulness (claim-level, injectable judge), latency percentiles."""
from __future__ import annotations
import json, re, statistics


def source_matches(hit: dict, gold: str) -> bool:
    """gold = 'file|Section 2' - match on file and section/clause label prefix (word-boundary, so 'Clause 1' != 'Clause 11')."""
    f, label = gold.split("|", 1)
    md = hit["metadata"]
    lab = md.get("section") or md.get("clause") or ""
    return md["source_file"] == f and re.match(rf"^{re.escape(label)}\b(?!\.\d)", lab) is not None


def retrieval_context_recall(hits: list[dict], gold_sources: list[str]) -> float | None:
    """RCR = ground-truth facts whose gold source was retrieved / total. None for unanswerable questions."""
    if not gold_sources:
        return None
    return sum(any(source_matches(h, g) for h in hits) for g in gold_sources) / len(gold_sources)


def faithfulness(answer: str, evidence: str, judge) -> dict:
    """judge(claim, evidence) -> bool. Claims = non-heading sentences/bullets. Keeps claim-level detail."""
    body = answer.split("\n---\n")[0]
    claims = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n[-*]\s+", body) if len(c.split()) >= 5 and not c.lstrip().startswith("#")]
    detail = [{"claim": c, "supported": bool(judge(c, evidence))} for c in claims]
    score = sum(d["supported"] for d in detail) / len(detail) if detail else 1.0
    return {"score": score, "claims": detail}


def latency_summary(ms: list[float]) -> dict:
    s = sorted(ms)
    p95 = s[min(len(s) - 1, max(0, int(round(0.95 * len(s))) - 1))]
    return {"n": len(s), "median_ms": statistics.median(s), "p95_ms": p95}


def abstained(answer: str) -> bool:
    return bool(re.search(r"(do(es)? not|cannot|no (evidence|information)|not (establish|specif|contain|provide)|evidence gap)", answer, re.I))


FAITH_SYSTEM = ("You audit an answer against evidence. List each MATERIAL factual claim in the answer (statutory/clause facts, numbers, dates, "
                "obligations, penalties). Ignore headings, citations, formatting, hedges and statements that evidence is missing. "
                "For each, set supported=true only if the EVIDENCE text states it. Output ONLY a JSON array: "
                '[{"claim": "...", "supported": true|false}]. Output [] if there are no factual claims.')


def faithfulness_llm(answer: str, evidence: str, llm) -> dict:
    """Claim-level faithfulness with an LLM auditor; keeps per-claim detail. Score=1.0 when there are no factual claims."""
    body = answer.split("\n---\n")[0]
    raw = llm.generate(FAITH_SYSTEM, f"EVIDENCE:\n{evidence}\n\nANSWER:\n{body}")["text"]
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        claims = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return {"score": None, "claims": [], "error": "unparseable judge output"}
    score = sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else 1.0
    return {"score": score, "claims": claims}
