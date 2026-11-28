"""Graph RAG as a LangGraph state machine:
expand -> search(vector + graph) -> fuse(RRF) -> [retry w/ +1 hop if empty] -> rerank -> synthesize -> validate -> format_response -> END"""
from __future__ import annotations
import re, time
from typing import TypedDict
from langgraph.graph import StateGraph, END
from src.prompts.system import build_system_prompt, build_user_turn
from src.retrieval.fusion import rrf
from src.retrieval.graph import graph_chunks
from src.retrieval.standard import format_evidence
from src.workflows.formatting import TOKEN_FOOTER_PATTERN, format_response as shared_format, token_telemetry

CHUNK_ID_RE = re.compile(r"doc_[0-9a-f]{8}/page_\d+/chunk_\d{3}")
DEFAULT_TOGGLES = {"vector_search": True, "graph_search": True, "rerank": True, "validation": True}
MAX_RETRIES = 1


class RAGState(TypedDict, total=False):
    query: str; practice_area: str; entities: list; hops: int; retries: int
    vector_results: list; graph_results: list; graph_facts: list; fused_results: list; reranked_results: list
    answer: str; formatted_answer: str; citations: list; metrics: dict; trace: list
    contains_heavy_content: bool; estimated_output_tokens: int; validation: dict; evidence: str; actual_tokens: int


class GraphRAG:
    def __init__(self, index, kg, chunks, llm, config, toggles: dict | None = None, seed_entities: list | None = None, allowed_nodes: set | None = None):
        self.index, self.kg, self.llm, self.cfg = index, kg, llm, config
        self.chunk_map = {c.chunk_id: c for c in chunks}
        self.toggles = {**DEFAULT_TOGGLES, **(toggles or {})}
        self.seed_entities, self.allowed_nodes = seed_entities, allowed_nodes
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------------
    def _timed(self, name, fn):
        def wrapped(state):
            t = time.perf_counter(); out = fn(state); ms = (time.perf_counter() - t) * 1000
            m = dict(state.get("metrics", {})); m[f"{name}_ms"] = m.get(f"{name}_ms", 0) + ms
            return {**out, "metrics": m, "trace": [*state.get("trace", []), {"node": name, "ms": round(ms, 1)}]}
        return wrapped

    def n_expand(self, s):
        ents = self.seed_entities or (self.kg.resolve_entities(s["query"]) if self.toggles["graph_search"] else [])
        return {"entities": ents, "hops": s.get("hops") or self.cfg.graph_hops, "retries": s.get("retries", 0)}

    def n_search(self, s):
        v = self.index.search(s["query"], s["practice_area"], self.cfg.top_k) if self.toggles["vector_search"] else []
        g, facts = [], []
        if self.toggles["graph_search"]:
            _, facts, g = graph_chunks(self.kg, self.chunk_map, s["query"], s["practice_area"], s["hops"], s["entities"], self.allowed_nodes)
            if g:  # order the graph neighbourhood by similarity to the question
                emb = self.index.embedder; q = emb.embed_query(s["query"]); ds = emb.embed_documents([h["text"] for h in g])
                sim = [sum(x * y for x, y in zip(q, d)) for d in ds]
                g = [h for _, h in sorted(zip(sim, g), key=lambda t: -t[0])]
        return {"vector_results": v, "graph_results": g, "graph_facts": facts}

    def n_fuse(self, s):
        lists = [l for l in (s["vector_results"], s["graph_results"]) if l]
        return {"fused_results": rrf(lists, self.cfg.rrf_constant) if lists else []}

    def n_rerank(self, s):
        # Rerank = RRF-score order (vector + graph evidence). No cross-encoder yet; the stage is toggleable on the canvas.
        return {"reranked_results": sorted(s["fused_results"], key=lambda h: -h["rrf_score"])[: self.cfg.top_k]}

    def n_skip_rerank(self, s):
        return {"reranked_results": s["fused_results"][: self.cfg.top_k]}

    def n_synthesize(self, s):
        hits = s["reranked_results"]; ev = format_evidence(hits)
        facts = "\n".join(f"- ({f['source']}) -[{f['relation']}]-> ({f['target']})  [{f['source_chunk_id']}]" for f in s["graph_facts"][:15])
        if facts: ev += "\n\n# Graph relations (each backed by the chunk id shown; use only together with the chunk text)\n" + facts
        out = self.llm.generate(build_system_prompt(s["practice_area"]), build_user_turn(ev, s["query"]))
        return {"answer": TOKEN_FOOTER_PATTERN.sub("", out["text"]).rstrip(), "evidence": ev, "actual_tokens": out.get("output_tokens"),
                "citations": [{"chunk_id": h["chunk_id"], "source_file": h["metadata"]["source_file"], "page": h["metadata"]["page"]} for h in hits]}

    def n_validate(self, s):
        allowed = {h["chunk_id"] for h in s["reranked_results"]}
        cited = set(CHUNK_ID_RE.findall(s["answer"])); bad = sorted(cited - allowed)
        ans = s["answer"]
        if bad:
            ans += "\n\n> **Evidence validation warning:** the answer cites chunk ids that were not retrieved: " + ", ".join(bad) + ". Treat those references as unsupported."
        return {"answer": ans, "validation": {"cited": sorted(cited), "unsupported_citations": bad, "ok": not bad}}

    def n_format(self, s):
        return shared_format(s)

    # ---- graph -------------------------------------------------------------
    def _route_after_fuse(self, s):
        if not s["fused_results"] and s["retries"] < MAX_RETRIES: return "retry"
        return "rerank" if self.toggles["rerank"] else "skip_rerank"

    def n_retry(self, s):
        return {"hops": s["hops"] + 1, "retries": s["retries"] + 1}

    def _build(self):
        g = StateGraph(RAGState); T = self._timed
        for name, fn in [("expand", self.n_expand), ("search", self.n_search), ("fuse", self.n_fuse), ("retry", self.n_retry), ("rerank", self.n_rerank),
                         ("skip_rerank", self.n_skip_rerank), ("synthesize", self.n_synthesize), ("validate", self.n_validate), ("format_response", self.n_format)]:
            g.add_node(name, T(name, fn))
        g.set_entry_point("expand"); g.add_edge("expand", "search"); g.add_edge("search", "fuse")
        g.add_conditional_edges("fuse", self._route_after_fuse, {"retry": "retry", "rerank": "rerank", "skip_rerank": "skip_rerank"})
        g.add_edge("retry", "search")
        for r in ("rerank", "skip_rerank"): g.add_edge(r, "synthesize")
        if self.toggles["validation"]:
            g.add_edge("synthesize", "validate"); g.add_edge("validate", "format_response")
        else:
            g.add_edge("synthesize", "format_response")
        g.add_edge("format_response", END)
        return g.compile()

    # ---- public (same contract as the other engines) ----------------------
    def retrieve(self, query, practice_area):
        s = self.n_expand({"query": query}); s = {**s, "query": query, "practice_area": practice_area}
        s.update(self.n_search(s)); s.update(self.n_fuse(s))
        return (self.n_rerank(s) if self.toggles["rerank"] else self.n_skip_rerank(s))["reranked_results"]

    def answer(self, query: str, practice_area: str) -> dict:
        t0 = time.perf_counter()
        st = self.graph.invoke({"query": query, "practice_area": practice_area, "metrics": {}, "trace": []})
        total = (time.perf_counter() - t0) * 1000
        m = st["metrics"]
        return {"engine": "graph", "answer": st["formatted_answer"], "evidence": st["evidence"], "hits": st["reranked_results"], "citations": st["citations"],
                "trace": {"entities": st["entities"], "hops_used": st["hops"], "retries": st["retries"], "graph_facts": st["graph_facts"], "nodes": st["trace"],
                          "validation": st.get("validation"), "toggles": self.toggles, "vector_ids": [h["chunk_id"] for h in st["vector_results"]],
                          "graph_ids": [h["chunk_id"] for h in st["graph_results"]], "fused_ids": [h["chunk_id"] for h in st["fused_results"]]},
                "metrics": {"vector_retrieval_ms": m.get("expand_ms", 0) + m.get("search_ms", 0) + m.get("fuse_ms", 0), "llm_generation_ms": m.get("synthesize_ms", 0),
                            "total_ms": total, "node_ms": {k: round(v, 1) for k, v in m.items()}, "config": self.cfg.fingerprint(),
                            **token_telemetry(st["estimated_output_tokens"], st.get("actual_tokens"))}}
