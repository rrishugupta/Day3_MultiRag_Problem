def rrf(ranked_lists: list[list[dict]], k: int = 60, key: str = "chunk_id") -> list[dict]:
    """Reciprocal Rank Fusion: score = sum 1/(k+rank)."""
    scores, items = {}, {}
    for lst in ranked_lists:
        for rank, it in enumerate(lst, 1):
            scores[it[key]] = scores.get(it[key], 0) + 1 / (k + rank)
            items.setdefault(it[key], it)
    return [{**items[i], "rrf_score": s} for i, s in sorted(scores.items(), key=lambda x: -x[1])]
