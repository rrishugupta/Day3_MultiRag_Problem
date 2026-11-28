"""Multi-Hypothesis HyDE. Hypotheses are retrieval aids ONLY: they are embedded, never shown to the answer prompt, never cited."""
from __future__ import annotations
import re, time
from src.retrieval.fusion import rrf
from src.retrieval.standard import StandardRAG
from src.prompts.system import build_system_prompt, build_user_turn
from src.workflows.formatting import append_token_estimate, estimate_output_tokens, token_telemetry, TOKEN_FOOTER_PATTERN

HYDE_SYSTEM = ("You write short hypothetical passages that a regulatory/contract document might contain, used ONLY to improve search. "
               "They are not evidence and may be wrong. Write exactly {n} passages, each from a clearly different angle "
               "(e.g. statutory wording, operational/business wording, exceptions or consequences). "
               "Separate passages with a line containing only ###. No numbering, no commentary.")


def parse_hypotheses(text: str, n: int) -> list[str]:
    parts = [p.strip() for p in re.split(r"^\s*###\s*$", TOKEN_FOOTER_PATTERN.sub("", text), flags=re.M) if p.strip()]
    return parts[:n]


class HyDERAG(StandardRAG):
    def __init__(self, index, llm, config, hypothesis_llm=None):
        super().__init__(index, llm, config)
        self.hyp_llm = hypothesis_llm or llm
        self.last_trace: dict = {}

    def generate_hypotheses(self, query, practice_area) -> list[str]:
        out = self.hyp_llm.generate(HYDE_SYSTEM.format(n=self.cfg.hyde_passages), f"Practice area: {practice_area}\nQuestion: {query}")
        return parse_hypotheses(out["text"], self.cfg.hyde_passages)

    def retrieve(self, query, practice_area):
        t0 = time.perf_counter()
        hyps = self.generate_hypotheses(query, practice_area); t1 = time.perf_counter()
        lists = [self.index.search(q, practice_area, self.cfg.top_k) for q in [query, *hyps]]  # original question always included
        fused = rrf(lists, self.cfg.rrf_constant)[: self.cfg.top_k]; t2 = time.perf_counter()
        self.last_trace = {"hypotheses": hyps, "per_query_chunk_ids": [[h["chunk_id"] for h in l] for l in lists],
                           "fused_chunk_ids": [h["chunk_id"] for h in fused],
                           "query_expansion_ms": (t1 - t0) * 1000, "retrieval_fusion_ms": (t2 - t1) * 1000}
        return fused  # real corpus chunks only

    def answer(self, query, practice_area):
        r = super().answer(query, practice_area)  # synthesis sees only retrieved corpus chunks
        r["engine"] = "hyde"; r["trace"] = self.last_trace
        r["metrics"].update({k: self.last_trace[k] for k in ("query_expansion_ms", "retrieval_fusion_ms")})
        return r
