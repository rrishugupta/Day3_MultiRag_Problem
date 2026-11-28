"""Standard RAG: metadata filter -> dense (+optional BM25, RRF) retrieval -> synthesis -> cited answer."""
from __future__ import annotations
import time
from rank_bm25 import BM25Okapi
from src.prompts.system import build_system_prompt, build_user_turn
from src.retrieval.fusion import rrf
from src.workflows.formatting import append_token_estimate, estimate_output_tokens, token_telemetry, TOKEN_FOOTER_PATTERN


def format_evidence(hits: list[dict]) -> str:
    return "\n\n".join(f"[{h['chunk_id']}] ({h['metadata']['source_file']}, {h['metadata'].get('section') or h['metadata'].get('clause') or 'n/a'}, page {h['metadata']['page']})\n{h['text']}" for h in hits)


class StandardRAG:
    def __init__(self, index, llm, config, hybrid: bool = False, corpus: list | None = None):
        self.index, self.llm, self.cfg, self.hybrid = index, llm, config, hybrid
        self.corpus = corpus or []  # list[Chunk] for BM25
        self.bm25 = BM25Okapi([c.text.lower().split() for c in self.corpus]) if hybrid and self.corpus else None

    def retrieve(self, query, practice_area):
        dense = self.index.search(query, practice_area, self.cfg.top_k)
        if not self.bm25:
            return dense
        sc = self.bm25.get_scores(query.lower().split())
        ranked = sorted(((s, c) for s, c in zip(sc, self.corpus) if c.metadata.practice_area == practice_area), key=lambda x: -x[0])
        sparse = [{"chunk_id": c.chunk_id, "text": c.text, "metadata": vars(c.metadata), "score": float(s)} for s, c in ranked[: self.cfg.top_k] if s > 0]
        return rrf([dense, sparse], self.cfg.rrf_constant)[: self.cfg.top_k]

    def answer(self, query: str, practice_area: str) -> dict:
        t0 = time.perf_counter(); hits = self.retrieve(query, practice_area); t1 = time.perf_counter()
        gen = self.llm.generate(build_system_prompt(practice_area), build_user_turn(format_evidence(hits), query)); t2 = time.perf_counter()
        raw = TOKEN_FOOTER_PATTERN.sub("", gen["text"]).rstrip()  # footer is added by the shared post-processor, not trusted from the LLM
        est = estimate_output_tokens(raw)
        return {
            "engine": "standard", "hits": hits, "evidence": format_evidence(hits), "answer": append_token_estimate(raw),
            "citations": [{"chunk_id": h["chunk_id"], "source_file": h["metadata"]["source_file"], "page": h["metadata"]["page"]} for h in hits],
            "metrics": {"vector_retrieval_ms": (t1 - t0) * 1000, "llm_generation_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000,
                        "config": self.cfg.fingerprint(), **token_telemetry(est, gen.get("output_tokens"))},
        }
