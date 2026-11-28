"""NetworkX knowledge graph. Every edge carries source_chunk_id + evidence; k-hop traversal returns facts with provenance."""
from __future__ import annotations
import json
import networkx as nx
from pathlib import Path
from src.graph.normalize import Normalizer


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph(); self.norm = Normalizer()

    @staticmethod
    def _qualify(name: str, typ: str | None, doc: str) -> str:
        """Clause/Section/Rule numbers are document-local: 'Clause 6' in two documents must NOT become one node."""
        import re
        if typ in ("Clause", "Section", "Rule") and re.match(r"(Clause|Section|Rule|Article)\s+[\w.]+", name) and " - " not in name and "[" not in name:
            return f"{name} [{doc}]"
        return name

    def add_facts(self, facts: list[dict]):
        for f in facts:
            if not f.get("source_chunk_id"): continue  # an edge without provenance can never support an answer
            doc = f["source_chunk_id"].split("/")[0]
            s, t = self._qualify(self.norm.resolve(f["source"]), f.get("source_type"), doc), self._qualify(self.norm.resolve(f["target"]), f.get("target_type"), doc)
            for n, ty, raw in ((s, f.get("source_type", "Concept"), f["source"]), (t, f.get("target_type", "Concept"), f["target"])):
                if n not in self.g: self.g.add_node(n, type=ty, mentions=set())
                self.g.nodes[n]["mentions"].add(raw)
            self.g.add_edge(s, t, relation=f["relation"].upper(), source_chunk_id=f["source_chunk_id"], evidence=f.get("evidence", ""), confidence=f.get("confidence"))
        return self

    def save(self, path):
        data = {"facts": [{"source": u, "source_type": self.g.nodes[u]["type"], "target": v, "target_type": self.g.nodes[v]["type"], **d} for u, v, d in self.g.edges(data=True)]}
        Path(path).write_text(json.dumps(data, indent=1))

    def link_mentions(self):
        """Link composite entities (e.g. 'Failure to file a suspicious transaction report') to the dictionary-canonical entity they contain.
        Each MENTIONS edge reuses a source chunk of the composite and quotes the composite's name as evidence, so provenance is preserved."""
        import re
        phrases = {}
        for alias, canon in self.norm.canonical.items():
            if canon in self.g and " " in alias.strip() and len(alias) >= 8: phrases[alias] = canon
        added = 0
        for n in list(self.g.nodes):
            if self.g.nodes[n]["type"] in ("Clause", "Section", "Rule", "Document") or n in phrases.values(): continue
            low = n.lower()
            for alias, canon in phrases.items():
                if canon != n and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
                    edges = list(self.g.in_edges(n, data=True)) + list(self.g.out_edges(n, data=True))
                    if edges and not self.g.has_edge(n, canon):
                        self.g.add_edge(n, canon, relation="MENTIONS", source_chunk_id=edges[0][2]["source_chunk_id"], evidence=n, confidence=0.8); added += 1
        return added

    @classmethod
    def load(cls, path):
        kg = cls().add_facts(json.loads(Path(path).read_text())["facts"]); kg.link_mentions(); return kg

    def resolve_entities(self, text: str) -> list[str]:
        """Entities whose canonical name or alias appears in the text (word-boundary, case-insensitive)."""
        import re
        low, found = text.lower(), []
        for n in self.g.nodes:
            names = {n, *self.g.nodes[n]["mentions"]} | {a for a, c in self.norm.canonical.items() if c == n}
            if any(len(x) > 2 and re.search(rf"(?<!\w){re.escape(x.lower())}(?!\w)", low) for x in names):
                found.append(n)
        return found

    def traverse(self, seeds: list[str], hops: int = 2, allowed_nodes: set[str] | None = None) -> list[dict]:
        """BFS over undirected neighbourhood up to `hops`; returns edge facts (with provenance) and hop distance."""
        seen, frontier, out = set(seeds), set(seeds), []
        for h in range(1, hops + 1):
            nxt = set()
            for n in frontier:
                if n not in self.g: continue
                for u, v, d in list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True)):
                    if allowed_nodes is not None and (u not in allowed_nodes or v not in allowed_nodes): continue
                    out.append({"source": u, "relation": d["relation"], "target": v, "hop": h, "source_chunk_id": d["source_chunk_id"], "evidence": d["evidence"]})
                    nxt |= {u, v} - seen
            seen |= nxt; frontier = nxt
        uniq = {(f["source"], f["relation"], f["target"], f["source_chunk_id"]): f for f in sorted(out, key=lambda x: -x["hop"])}
        return sorted(uniq.values(), key=lambda x: x["hop"])
