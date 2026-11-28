import sys, glob, json, dataclasses, os, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import streamlit as st
from src.config import load_config
from src.ingestion.loader import load_document
from src.chunking.chunker import chunk_records
from src.indexing.vector_index import VectorIndex
from src.retrieval.standard import StandardRAG
from src.retrieval.hyde import HyDERAG

st.set_page_config(page_title="PwC India Multi-RAG Benchmark", layout="wide")
ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def get_index(chunk_size, overlap):
    from src.embeddings.embedder import BGEEmbedder
    cfg = load_config()
    chunks = [c for f in sorted(glob.glob(str(ROOT / "data/raw/**/*.md"), recursive=True)) for c in chunk_records(load_document(f), chunk_size, overlap)]
    idx = VectorIndex(BGEEmbedder(cfg.embedding_model, cfg.embedding_dimensions)); idx.add(chunks)
    return idx, chunks


@st.cache_resource
def get_kg():
    from src.graph.store import KnowledgeGraph
    return KnowledgeGraph.load(ROOT / "data/parsed/graph_facts.json")


def get_llm():
    from src.llm import ClaudeLLM
    return ClaudeLLM(model="anthropic/claude-sonnet-5.5" if os.environ.get("OPENROUTER_API_KEY") else None)


with st.sidebar:
    st.header("Hyperparameters")
    base = load_config()
    chunk_size = st.number_input("Chunk size (tokens)", 100, 2000, base.chunk_size, 50)
    overlap = st.number_input("Chunk overlap", 0, 500, base.chunk_overlap, 10)
    hyde_n = st.number_input("HyDE passages N", 1, 6, base.hyde_passages)
    hops = st.number_input("Graph hop radius", 1, 4, base.graph_hops)
    rrf_c = st.number_input("RRF constant", 1, 200, base.rrf_constant)
    top_k = st.number_input("Top-k", 1, 20, 5)
cfg = dataclasses.replace(base, chunk_size=chunk_size, chunk_overlap=overlap, hyde_passages=hyde_n, graph_hops=hops, rrf_constant=rrf_c, top_k=top_k)

tabs = st.tabs(["1 Ingestion & Chat", "2 Knowledge Graph", "3 LangGraph Workflow", "4 Hyperparameters & KPIs", "5 Comparative Analysis"])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    area = c1.selectbox("Practice area", ["tax", "grc", "deals"], format_func=lambda x: {"tax": "Tax", "grc": "GRC", "deals": "Deals"}[x])
    engine = c2.selectbox("Engine", ["Standard", "HyDE", "Graph"])
    hybrid = c3.checkbox("Hybrid BM25 + dense (Standard)")
    with st.spinner("Loading embedding model and index (first run only)..."):
        idx, chunks = get_index(chunk_size, overlap)
    up = st.file_uploader("Add PDF / DOCX / MD / TXT to the corpus", type=["pdf", "docx", "md", "txt"], accept_multiple_files=True)
    if up and st.button("Ingest uploads"):
        for f in up:
            p = Path(tempfile.mkdtemp()) / f"{area}_{f.name}"; p.write_bytes(f.getvalue())
            new = chunk_records(load_document(p, area), chunk_size, overlap); idx.add(new); chunks.extend(new)
            st.success(f"{f.name}: {len(new)} chunks indexed with page/clause provenance")
    st.caption(f"{len(chunks)} chunks indexed - embedding model BAAI/bge-large-en-v1.5")
    q = st.text_area("Question", "Can a unit with a different PAN receive ISD credit?")
    if st.button("Ask", type="primary"):
        if True:
            try:
                if engine == "Standard": eng = StandardRAG(idx, get_llm(), cfg, hybrid, chunks)
                elif engine == "HyDE": eng = HyDERAG(idx, get_llm(), cfg)
                else:
                    from src.workflows.graph_rag import GraphRAG
                    sel = st.session_state.get("kg_selected", []) if st.session_state.get("use_subgraph") else None
                    eng = GraphRAG(idx, get_kg(), chunks, get_llm(), cfg, toggles=st.session_state.get("toggles"),
                                   seed_entities=sel or None, allowed_nodes=None)
                with st.spinner("Retrieving and generating..."):
                    r = eng.answer(q, area)
                st.session_state["last"] = r
                st.session_state.setdefault("history", []).append({"engine": engine, "q": q, **r["metrics"]})
            except Exception as e:
                st.error(f"{type(e).__name__}: {str(e)[:300]}")
    r = st.session_state.get("last")
    if r:
        st.markdown(r["answer"])
        with st.expander("Retrieval trace"):
            if r.get("engine") == "graph":
                t = r["trace"]; st.write(f"**Resolved entities:** {t['entities'] or 'none'}  |  hops used: {t['hops_used']}  |  retries: {t['retries']}")
                st.write("**Graph facts traversed (each backed by a source chunk):**"); st.dataframe(t["graph_facts"], width="stretch")
                st.write("**Result lists:**"); st.json({"vector": t["vector_ids"], "graph": t["graph_ids"], "fused": t["fused_ids"]})
                st.write("**Evidence validation:**"); st.json(t["validation"]); st.write("**Node timings:**"); st.dataframe(t["nodes"])
            elif r.get("trace"):
                st.write("**HyDE hypotheses (retrieval aids only, never evidence):**")
                for h in r["trace"]["hypotheses"]: st.info(h)
            st.write("**Citations (real corpus chunks):**"); st.dataframe(r["citations"])
            st.json(r["metrics"])

with tabs[1]:
    import plotly.graph_objects as go, networkx as nx, numpy as np
    kg = get_kg(); cmap = {c.chunk_id: c for c in chunks}
    st.subheader("Interactive knowledge graph (spherical layout)")
    f1, f2, f3 = st.columns(3)
    g_area = f1.selectbox("Practice area", ["tax", "grc", "deals"], key="g_area")
    structural = f1.checkbox("Show structural edges (PART_OF / ISSUED_BY)", False)
    rels_all = sorted({d["relation"] for _, _, d in kg.g.edges(data=True)})
    sel_rels = f2.multiselect("Relationship types", rels_all, default=[r for r in rels_all if r not in ("PART_OF", "ISSUED_BY")][:12])
    types_all = sorted({d["type"] for _, d in kg.g.nodes(data=True)})
    sel_types = f3.multiselect("Node types", types_all, default=[t for t in types_all if t not in ("Document",)])
    edges = [(u, v, d) for u, v, d in kg.g.edges(data=True) if cmap.get(d["source_chunk_id"]) is not None and cmap[d["source_chunk_id"]].metadata.practice_area == g_area
             and (d["relation"] in sel_rels or (structural and d["relation"] in ("PART_OF", "ISSUED_BY")))
             and kg.g.nodes[u]["type"] in sel_types + (["Document"] if structural else []) and kg.g.nodes[v]["type"] in sel_types + (["Document"] if structural else [])]
    sub = nx.Graph(); [sub.add_edge(u, v) for u, v, _ in edges]
    if sub.number_of_nodes() == 0:
        st.warning("No edges match these filters.")
    else:
        pos = nx.spring_layout(sub, dim=3, seed=cfg.random_seed)
        P = np.array([pos[n] for n in sub.nodes]); P = P - P.mean(0); P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)  # project onto a sphere
        pos = {n: P[i] for i, n in enumerate(sub.nodes)}
        pick = st.multiselect("Select nodes (highlight; optionally use as retrieval context)", sorted(sub.nodes), key="kg_selected")
        palette = ["#2b6cb0", "#c05621", "#2f855a", "#805ad5", "#b83280", "#718096", "#975a16", "#2c7a7b"]
        tcol = {t: palette[i % len(palette)] for i, t in enumerate(types_all)}
        deg = dict(sub.degree); nodes = list(sub.nodes)
        use_webgl = st.checkbox("Use WebGL 3D renderer (turn on only if your browser supports WebGL)", False)
        hover = [f"{n} ({kg.g.nodes[n]['type']}) - aliases: {', '.join(sorted(kg.g.nodes[n]['mentions']))[:80]}" for n in nodes]
        colors = ["#e53e3e" if n in pick else tcol.get(kg.g.nodes[n]["type"], "#718096") for n in nodes]
        if use_webgl:
            ex, ey, ez = [], [], []
            for u, v, _ in edges: ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]; ez += [pos[u][2], pos[v][2], None]
            fig = go.Figure([go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="#a0aec0", width=2), hoverinfo="none"),
                             go.Scatter3d(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], z=[pos[n][2] for n in nodes], mode="markers+text",
                                          text=[n[:28] if (n in pick or deg[n] > 3) else "" for n in nodes], hovertext=hover, hoverinfo="text",
                                          marker=dict(size=[14 if n in pick else 5 + min(deg[n], 6) for n in nodes], color=colors, opacity=0.9))])
            fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)))
        else:  # SVG renderer: rotate the sphere, orthographic-project to 2D, shade by depth. No WebGL needed.
            r1, r2 = st.columns(2)
            az = np.radians(r1.slider("Rotate (azimuth)", 0, 360, 30)); el = np.radians(r2.slider("Tilt (elevation)", -90, 90, 20))
            Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
            xy = {n: Rx @ Rz @ np.asarray(pos[n]) for n in nodes}  # x,z = screen plane; y = depth (positive = towards viewer)
            ex, ey = [], []
            for u, v, _ in edges: ex += [xy[u][0], xy[v][0], None]; ey += [xy[u][2], xy[v][2], None]
            depth = np.array([xy[n][1] for n in nodes]); front = (depth + 1) / 2
            fig = go.Figure([go.Scatter(x=[1.1 * np.cos(t) for t in np.linspace(0, 6.3, 120)], y=[1.1 * np.sin(t) for t in np.linspace(0, 6.3, 120)], mode="lines",
                                        line=dict(color="#e2e8f0", width=1), hoverinfo="none"),
                             go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(113,128,150,0.35)", width=1), hoverinfo="none"),
                             go.Scatter(x=[xy[n][0] for n in nodes], y=[xy[n][2] for n in nodes], mode="markers+text", textposition="top center",
                                        text=[n[:28] if (n in pick or (deg[n] > 3 and depth[i] > 0)) else "" for i, n in enumerate(nodes)], hovertext=hover, hoverinfo="text",
                                        marker=dict(size=[(15 if n in pick else 6 + min(deg[n], 6)) * (0.6 + 0.6 * front[i]) for i, n in enumerate(nodes)], color=colors,
                                                    opacity=[0.25 + 0.75 * f for f in front], line=dict(width=0.5, color="white")))])
            fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, plot_bgcolor="white",
                              xaxis=dict(visible=False, range=[-1.25, 1.25], scaleanchor="y"), yaxis=dict(visible=False, range=[-1.25, 1.25]))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{sub.number_of_nodes()} entities, {len(edges)} source-backed relations. Node colours = entity type: " + ", ".join(f"{t}" for t in types_all))
        st.checkbox("Use selected nodes as retrieval context for the Graph engine (Tab 1)", key="use_subgraph")
        st.markdown("**Inspect provenance behind an edge**")
        labels = [f"{u} -[{d['relation']}]-> {v}" for u, v, d in edges if not pick or u in pick or v in pick]
        if labels:
            k = st.selectbox("Edge", range(len(labels)), format_func=lambda i: labels[i])
            u, v, d = [e for e in edges if not pick or e[0] in pick or e[1] in pick][k]
            c = cmap[d["source_chunk_id"]]
            st.write(f"**Evidence quote:** \"{d['evidence']}\"  \n**Source chunk:** `{d['source_chunk_id']}` - {c.metadata.source_file}, page {c.metadata.page}  \n**Confidence:** {d.get('confidence')}")
            st.info(c.text)
        st.dataframe([{"source": u, "relation": d["relation"], "target": v, "source_chunk_id": d["source_chunk_id"], "evidence": d["evidence"]} for u, v, d in edges], width="stretch")

with tabs[2]:
    st.subheader("LangGraph workflow canvas")
    tg = st.session_state.setdefault("toggles", {"vector_search": True, "graph_search": True, "rerank": True, "validation": True})
    c = st.columns(4)
    for col, (k, lab) in zip(c, [("vector_search", "Vector search"), ("graph_search", "Graph search (k-hop)"), ("rerank", "Rerank"), ("validation", "Evidence validation")]):
        tg[k] = col.checkbox(lab, tg[k], key=f"tg_{k}")
    last = {n["node"]: n["ms"] for n in (st.session_state.get("last") or {}).get("trace", {}).get("nodes", [])} if (st.session_state.get("last") or {}).get("engine") == "graph" else {}
    def node(n, label, on=True):
        ms = f"\\n{last[n]} ms" if n in last else ""
        return f'{n} [label="{label}{ms}" style=filled fillcolor="{"#c6f6d5" if on else "#e2e8f0"}" {"" if on else "fontcolor=gray"}]'
    dot = "digraph G { rankdir=LR; node [shape=box fontname=Helvetica]; " + "; ".join([
        node("expand", "Query / entity\\nexpansion"), node("search", "Hybrid search\\nvector" + (" + graph" if tg["graph_search"] else "") + ("" if tg["vector_search"] else " (vector off)")),
        node("fuse", "RRF fusion"), node("retry", "Retry +1 hop\\n(max 1)"), node("rerank", "Rerank", tg["rerank"]), node("synthesize", "Synthesis"),
        node("validate", "Evidence\\nvalidation", tg["validation"]), node("format_response", "Format response\\n+ token footer")]) + \
        "; expand -> search -> fuse; fuse -> retry [style=dashed label=\"empty\"]; retry -> search [style=dashed]; fuse -> " + ("rerank" if tg["rerank"] else "synthesize") + \
        ("; rerank -> synthesize" if tg["rerank"] else "") + "; synthesize -> " + ("validate -> format_response" if tg["validation"] else "format_response") + " }"
    st.graphviz_chart(dot)
    st.caption("Green = active node. Node timings appear after a Graph run in Tab 1. Toggles apply to the next Graph query and are logged with the run.")
    st.markdown("**Exact pipeline configuration (logged per run)**"); st.json({"nodes_enabled": tg, "hyperparameters": dataclasses.asdict(cfg), "fingerprint": cfg.fingerprint()})
    if st.button("Log this pipeline configuration"):
        with open(ROOT / "data/eval/pipeline_configs.jsonl", "a") as fh: fh.write(json.dumps({"toggles": tg, "config": dataclasses.asdict(cfg), "fp": cfg.fingerprint()}) + "\n")
        st.success("Logged to data/eval/pipeline_configs.jsonl")

with tabs[3]:
    st.subheader("Active configuration")
    st.json({**dataclasses.asdict(cfg), "fingerprint": cfg.fingerprint()})
    hist = st.session_state.get("history", [])
    if hist:
        st.subheader("Per-request telemetry (this session)"); st.dataframe(hist)
    else:
        st.caption("Ask a question in Tab 1 to see latency and token telemetry.")

with tabs[4]:
    st.subheader("Standard vs HyDE - same corpus, questions, synthesis LLM and prompt")
    runs = []
    for f in sorted(glob.glob(str(ROOT / "data/eval/results/*.json")), key=os.path.getmtime, reverse=True):
        d = json.load(open(f)); runs.append((f, d["summary"], d["rows"]))
    full = [r for r in runs if "abstention_rate_on_unanswerable" in r[1] and r[1].get("mean_faithfulness") is not None]  # runs that include generation + judged faithfulness
    latest = {}
    for f, s_, rows in full:
        latest.setdefault(s_["engine"], (f, s_, rows))
    names = {"StandardRAG": "Standard", "HyDERAG": "HyDE", "GraphRAG": "Graph"}
    if not latest:
        st.info("No full benchmark (retrieval + generation + faithfulness) saved yet. Run: python scripts/run_compare.py 5")
    else:
        cols = st.columns(len(latest))
        for col, (eng, (f, s_, rows)) in zip(cols, latest.items()):
            with col:
                st.markdown(f"### {names.get(eng, eng)}")
                st.metric("Retrieval context recall", f"{s_['mean_rcr']:.2f}")
                st.metric("Faithfulness (claim-level)", f"{s_['mean_faithfulness']:.2f}")
                st.metric("Abstains on unanswerable", f"{s_['abstention_rate_on_unanswerable']:.0%}")
                tot = sorted(r["metrics"]["total_ms"] for r in rows)
                st.metric("End-to-end latency median / p95 (ms)", f"{tot[len(tot)//2]:.0f} / {tot[min(len(tot)-1, int(len(tot)*0.95))]:.0f}")
                st.caption(f"config {s_['config_fingerprint']} - {s_['run_at'][:19]}Z - {s_['embedding_model']}")
        st.markdown("**Recall by question type**")
        types = sorted({t for _, (_, s_, _) in latest.items() for t in s_["rcr_by_type"]})
        st.bar_chart({names.get(e, e): {t: s_["rcr_by_type"].get(t, 0) for t in types} for e, (_, s_, _) in latest.items()})
        st.markdown("**Per question**")
        table = {}
        for eng, (_, _, rows) in latest.items():
            for r in rows:
                t = table.setdefault(r["question_id"], {"question": r["question_id"], "type": r["question_type"]})
                n = names.get(eng, eng)
                t[f"{n} recall"] = r["rcr"]; t[f"{n} faithfulness"] = r.get("faithfulness"); t[f"{n} abstained"] = r.get("abstained")
                t[f"{n} ms"] = round(r["metrics"]["total_ms"])
        st.dataframe(list(table.values()), width="stretch")
        st.markdown("**Retrieval failures (gold clause not retrieved)**")
        for eng, (_, s_, _) in latest.items(): st.write(f"{names.get(eng, eng)}: {', '.join(s_['failures']) or 'none'}")
        if len(latest) < 2:
            st.warning("Only one engine has a full run so far - the other is still running or not run yet.")
        st.caption("Small labeled set (13 questions) on a synthetic corpus: treat differences as indicative, not statistically significant. Graph RAG not built yet.")
    with st.expander("Retrieval-only sweeps (no LLM) - all saved runs"):
        st.dataframe([{"file": Path(f).name, "engine": s_["engine"], "mean_rcr": round(s_["mean_rcr"], 3), "median_ms": round(s_["retrieval_latency"]["median_ms"]),
                       "p95_ms": round(s_["retrieval_latency"]["p95_ms"]), "config": s_["config_fingerprint"]} for f, s_, _ in runs], width="stretch")
