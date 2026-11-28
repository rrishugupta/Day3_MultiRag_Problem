"""Load md/txt/docx/pdf into section-level records that keep page/section/clause provenance."""
from __future__ import annotations
import hashlib, re
from pathlib import Path
from src.schemas import SourceMetadata

CLAUSE_RE = re.compile(r"^(Section|Clause|Rule|Article)\s+[\w.]+\.?\s*", re.I)
PRACTICE_BY_PREFIX = {"tax": "tax", "grc": "grc", "deals": "deals"}


def doc_id(path: Path) -> str:
    return "doc_" + hashlib.sha1(path.name.encode()).hexdigest()[:8]


def _header_meta(text: str) -> dict:
    meta = {}
    m = re.search(r"authority:\s*(.*?)\s*\|\s*document_type:\s*(\w+)\s*\|\s*effective_date:\s*([\d-]+)", text)
    if m:
        meta = dict(authority=m[1], document_type=m[2], effective_date=m[3])
    return meta


def _pages(path: Path) -> list[str]:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return [path.read_text(encoding="utf-8")]
    if ext == ".docx":
        import docx
        return ["\n\n".join(p.text for p in docx.Document(str(path)).paragraphs)]
    if ext == ".pdf":
        from pypdf import PdfReader
        return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    raise ValueError(f"unsupported file type: {ext}")


def load_document(path: str | Path, practice_area: str | None = None) -> list[dict]:
    """Return [{text, metadata: SourceMetadata}] - one record per clause block."""
    path = Path(path)
    practice_area = practice_area or next((v for k, v in PRACTICE_BY_PREFIX.items() if path.name.startswith(k)), None)
    if practice_area is None:
        raise ValueError(f"cannot infer practice_area for {path.name}")
    out = []
    for page_no, page in enumerate(_pages(path), 1):
        hm = _header_meta(page)
        blocks, cur = [], []
        for line in page.splitlines():
            if CLAUSE_RE.match(line) and cur:
                blocks.append("\n".join(cur)); cur = []
            if not line.startswith("#") and not line.startswith("authority:"):
                cur.append(line)
            elif line.startswith("#") and not cur:
                continue
        if cur: blocks.append("\n".join(cur))
        for b in filter(str.strip, blocks):
            first = b.strip().splitlines()[0]
            m = CLAUSE_RE.match(first)
            label = first.strip() if m else ""
            kind = (m[1].lower() if m else "")
            md = SourceMetadata(
                document_id=doc_id(path), source_file=path.name, practice_area=practice_area,
                document_type=hm.get("document_type", "sop"), authority=hm.get("authority", ""),
                effective_date=hm.get("effective_date", ""), page=page_no,
                section=label if kind in ("section", "article") else "",
                clause=label if kind in ("clause", "rule") else "")
            out.append({"text": b.strip(), "metadata": md})
    return out
