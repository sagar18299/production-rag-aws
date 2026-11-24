"""Multi-format document loaders (PDF, Markdown, TXT, CSV, HTML, JSON)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pypdf import PdfReader

from prod_rag.models.schemas import RawDocument


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract normalized plain text from supported file formats."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())

    text = content.decode("utf-8", errors="replace")

    if suffix in (".html", ".htm"):
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())

    if suffix == ".csv":
        reader_csv = csv.DictReader(io.StringIO(text))
        rows = [", ".join(f"{k}: {v}" for k, v in row.items() if v) for row in reader_csv]
        return "\n".join(rows)

    if suffix == ".json":
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2)

    return text.strip()


def load_file(
    file_path: Path,
    *,
    tenant_id: str,
    access_roles: list[str] | None = None,
    doc_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RawDocument:
    """Load a single file from disk into a RawDocument."""
    raw_bytes = file_path.read_bytes()
    text = extract_text_from_bytes(file_path.name, raw_bytes)
    resolved_doc_id = doc_id or file_path.stem
    return RawDocument(
        doc_id=resolved_doc_id,
        source=file_path.name,
        content=text,
        tenant_id=tenant_id,
        access_roles=access_roles or ["engineering"],
        metadata={"file_ext": file_path.suffix.lower(), **(metadata or {})},
    )


def load_directory(
    directory: Path,
    *,
    tenant_id: str,
    access_roles: list[str] | None = None,
) -> list[RawDocument]:
    """Recursively load all supported documents from a directory."""
    supported = {".md", ".txt", ".pdf", ".csv", ".html", ".htm", ".json"}
    docs: list[RawDocument] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            docs.append(load_file(path, tenant_id=tenant_id, access_roles=access_roles))
    return docs
