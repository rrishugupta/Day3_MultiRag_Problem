"""Graph retrieval: resolve entities -> seed k-hop traversal -> source chunks (graph facts always map back to real chunks)."""
from __future__ import annotations


def graph_chunks(kg, chunk_map: dict, query: str, practice_area: str, hops: int, seeds_override: list[str] | None = None,
                 allowed_nodes: set[str] | None = None, limit: int = 60):
    seeds = seeds_override or kg.resolve_entities(query)
    facts = kg.traverse(seeds, hops, allowed_nodes) if seeds else []
    score: dict[str, float] = {}
    for f in facts:
        c = chunk_map.get(f["source_chunk_id"])
        if c is None or c.metadata.practice_area != practice_area: continue
        score[f["source_chunk_id"]] = score.get(f["source_chunk_id"], 0) + 1 / f["hop"]  # nearer hops weigh more
    ranked = sorted(score, key=lambda k: -score[k])[:limit]
    hits = [{"chunk_id": cid, "text": chunk_map[cid].text, "metadata": vars(chunk_map[cid].metadata), "score": score[cid]} for cid in ranked]
    return seeds, facts, hits
