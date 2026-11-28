"""Deterministic alias -> canonical entity resolution. Originals stay auditable via the alias table + source mentions."""
from __future__ import annotations
import re, yaml
from pathlib import Path

ALIAS_FILE = Path(__file__).resolve().parent.parent.parent / "configs" / "aliases.yaml"


def _key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^(the)\s+", "", s.strip().lower())).strip(" .,;:")


class Normalizer:
    def __init__(self, path: Path = ALIAS_FILE):
        raw = yaml.safe_load(path.read_text()) or {}
        self.canonical = {}
        for canon, aliases in raw.items():
            for a in [canon, *aliases]:
                self.canonical[_key(a)] = canon
        self.mentions: dict[str, set[str]] = {}

    def resolve(self, mention: str) -> str:
        canon = self.canonical.get(_key(mention), re.sub(r"\s+", " ", mention.strip()))
        self.mentions.setdefault(canon, set()).add(mention.strip())
        return canon
