"""Entity/relation extraction with mandatory evidence: every fact must quote text that actually appears in its source chunk."""
from __future__ import annotations
import json, re
from concurrent.futures import ThreadPoolExecutor
from src.schemas import Chunk, GraphFact

ENTITY_TYPES = ["Regulation", "Authority", "Section", "Rule", "Company", "Agreement", "Clause", "Obligation", "Control", "Penalty", "Threshold", "Date", "Concept", "Document"]
SYSTEM = f"""You extract a knowledge graph from ONE regulatory/contract passage.
Return ONLY JSON: {{"facts":[{{"source":str,"source_type":str,"relation":str,"target":str,"target_type":str,"evidence":str,"confidence":0-1}}]}}
Rules: entity types from {ENTITY_TYPES}. relation is UPPER_SNAKE_CASE, e.g. REQUIRES, APPLIES_TO, ATTRACTS_PENALTY, SPECIFIED_IN, FILED_WITH,
CAPPED_AT, EFFECTIVE_FROM, TERMINATES_ON, CONDITIONAL_ON, SURVIVES_FOR, DISTRIBUTED_TO, DEFINED_AS. Use short noun-phrase entity names, reuse the same name for the same thing.
"evidence" MUST be an exact, verbatim quote (<=25 words) from the passage supporting the fact. Extract only facts the passage states; 2-6 facts; no invention."""


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).lower()


def extract_chunk(chunk: Chunk, llm) -> list[dict]:
    raw = llm.generate(SYSTEM, f"Passage ({chunk.chunk_id}):\n{chunk.text}")["text"]
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        facts = json.loads(m.group(0)).get("facts", []) if m else []
    except json.JSONDecodeError:
        return []
    out = []
    for f in facts:
        try:
            if not all(f.get(k) for k in ("source", "relation", "target", "evidence")): continue
            if _norm(f["evidence"]).strip(" .") not in _norm(chunk.text): continue  # provenance guard: unsupported facts are dropped
            GraphFact(f["source"], f["relation"], f["target"], chunk.chunk_id, f.get("confidence"))
            out.append({**f, "source_chunk_id": chunk.chunk_id})
        except (ValueError, TypeError):
            continue
    return out


def structural_facts(chunks: list[Chunk]) -> list[dict]:
    """Deterministic edges from metadata: clause PART_OF document, document ISSUED_BY authority. Evidence = the clause heading itself."""
    out = []
    for c in chunks:
        md = c.metadata; label = (md.section or md.clause or c.text.splitlines()[0]).strip()
        node = f"{md.source_file} - {label.split('.')[0].strip()}" if (md.section or md.clause) else label
        out.append(dict(source=node, source_type="Clause", relation="PART_OF", target=md.source_file, target_type="Document", evidence=label, confidence=1.0, source_chunk_id=c.chunk_id))
        if md.authority:
            out.append(dict(source=md.source_file, source_type="Document", relation="ISSUED_BY", target=md.authority, target_type="Authority", evidence=label, confidence=1.0, source_chunk_id=c.chunk_id))
    return out


def extract_all(chunks: list[Chunk], llm, workers: int = 8) -> list[dict]:
    with ThreadPoolExecutor(workers) as ex:
        per = list(ex.map(lambda c: extract_chunk(c, llm), chunks))
    return structural_facts(chunks) + [f for fs in per for f in fs]
