"""Clause-aware chunking: clause blocks are never merged; oversized clauses split with overlap."""
from __future__ import annotations
from dataclasses import replace
from src.schemas import Chunk


def count_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.33))  # heuristic; swap in the bge tokenizer for exact counts


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    step_w = max(1, int(size / 1.33))
    ov_w = int(overlap / 1.33)
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + step_w]))
        if i + step_w >= len(words):
            break
        i += max(1, step_w - ov_w)
    return out


def chunk_records(records: list[dict], chunk_size: int = 600, chunk_overlap: int = 60) -> list[Chunk]:
    chunks, counters = [], {}
    for r in records:
        md = r["metadata"]
        pieces = [r["text"]] if count_tokens(r["text"]) <= chunk_size else _split_words(r["text"], chunk_size, chunk_overlap)
        for p in pieces:
            n = counters.get(md.document_id, 0); counters[md.document_id] = n + 1
            chunks.append(Chunk(chunk_id=f"{md.document_id}/page_{md.page}/chunk_{n:03d}", text=p, metadata=replace(md)))
    return chunks
