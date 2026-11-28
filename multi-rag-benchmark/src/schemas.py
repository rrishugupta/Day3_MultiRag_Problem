"""Provenance-preserving document and chunk schemas."""
from __future__ import annotations
from dataclasses import dataclass, field

PRACTICE_AREAS = ("tax", "grc", "deals")


@dataclass
class SourceMetadata:
    document_id: str
    source_file: str
    practice_area: str  # tax|grc|deals
    document_type: str  # notification|circular|act|spa|sop
    authority: str = ""
    effective_date: str = ""
    page: int | None = None
    section: str = ""
    clause: str = ""

    def __post_init__(self):
        if self.practice_area not in PRACTICE_AREAS:
            raise ValueError(f"invalid practice_area: {self.practice_area}")


@dataclass
class Chunk:
    chunk_id: str  # e.g. doc_004/page_12/chunk_087
    text: str
    metadata: SourceMetadata
    entity_ids: list[str] = field(default_factory=list)


@dataclass
class GraphFact:
    """A graph edge. Must carry source evidence or it cannot support an answer."""
    source: str
    relation: str
    target: str
    source_chunk_id: str
    confidence: float | None = None

    def __post_init__(self):
        if not self.source_chunk_id:
            raise ValueError("graph edge requires source_chunk_id provenance")
