"""Run an engine over the labeled set; persist per-question results + config fingerprint."""
from __future__ import annotations
import json, time, statistics
from datetime import datetime, timezone
from pathlib import Path
from src.evaluation.metrics import retrieval_context_recall, latency_summary, abstained, faithfulness_llm
from src.retrieval.standard import format_evidence


def run(engine, cfg, questions_path="data/eval/questions.json", out_dir="data/eval/results", generate=False, judge=None, repeats=3):
    qs = json.loads(Path(questions_path).read_text())
    rows = []
    for q in qs:
        if generate:  # one pass: recall/latency are measured on the exact retrieval the answer was built from
            r = engine.answer(q["question"], q["practice_area"])
            hits, lat = r["hits"], [r["metrics"]["vector_retrieval_ms"]]
        else:
            lat = []
            for _ in range(repeats):
                t = time.perf_counter(); hits = engine.retrieve(q["question"], q["practice_area"]); lat.append((time.perf_counter() - t) * 1000)
        row = {"question_id": q["question_id"], "question_type": q["question_type"], "retrieved": [h["chunk_id"] for h in hits],
               "rcr": retrieval_context_recall(hits, q["gold_sources"]), "retrieval_ms": statistics.median(lat)}
        if generate:
            row["answer"], row["metrics"] = r["answer"], r["metrics"]
            if not q["answerable"]:
                row["abstained"] = abstained(r["answer"])
            elif judge:
                f = faithfulness_llm(r["answer"], r["evidence"], judge)  # judged against the evidence the answer actually used
                row["faithfulness_claims"] = f["claims"]
                if f["score"] is not None: row["faithfulness"] = f["score"]
        rows.append(row)
    rcrs = [r["rcr"] for r in rows if r["rcr"] is not None]
    by_type = {}
    for r in rows:
        if r["rcr"] is not None: by_type.setdefault(r["question_type"], []).append(r["rcr"])
    summary = {"engine": type(engine).__name__, "config_fingerprint": cfg.fingerprint(), "embedding_model": engine.index.embedder.model_name,
               "run_at": datetime.now(timezone.utc).isoformat(), "mean_rcr": sum(rcrs) / len(rcrs),
               "rcr_by_type": {k: sum(v) / len(v) for k, v in by_type.items()},
               "retrieval_latency": latency_summary([r["retrieval_ms"] for r in rows]),
               "failures": [r["question_id"] for r in rows if r["rcr"] is not None and r["rcr"] < 1]}
    if generate:
        un = [r for r in rows if "abstained" in r]
        summary["abstention_rate_on_unanswerable"] = sum(r["abstained"] for r in un) / len(un)
        fs = [r["faithfulness"] for r in rows if "faithfulness" in r]
        if fs: summary["mean_faithfulness"] = sum(fs) / len(fs)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, f"{summary['engine']}_{summary['config_fingerprint']}_{int(time.time())}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    return summary
