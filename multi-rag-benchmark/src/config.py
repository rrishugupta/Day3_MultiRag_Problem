"""Central configuration: one object initializes all three pipelines identically."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@dataclass(frozen=True)
class RAGConfig:
    chunk_size: int = 600
    chunk_overlap: int = 60
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_dimensions: int = 1024
    hyde_passages: int = 3
    graph_hops: int = 2
    rrf_constant: int = 60
    top_k: int = 8
    random_seed: int = 42
    practice_area: str | None = None

    def fingerprint(self) -> str:
        """Stable hash to record alongside every experiment's scores."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def load_config(practice_area: str | None = None) -> RAGConfig:
    data = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    if practice_area:
        data.update(yaml.safe_load((CONFIG_DIR / f"{practice_area}.yaml").read_text()))
    return RAGConfig(**data)
