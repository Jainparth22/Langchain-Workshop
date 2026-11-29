"""Turn an uploaded file (bytes) into a list of text segments."""

from __future__ import annotations

import csv
import io
from pathlib import PurePosixPath, PureWindowsPath

SUPPORTED = (".pdf", ".docx", ".csv", ".txt", ".md", ".markdown")


class UnsupportedDocument(ValueError):
    """The file type is not supported or the file could not be read."""


def safe_name(filename: str | None) -> str:
    """Keep only the file's own name: no folders, no control characters."""
    name = PureWindowsPath(PurePosixPath(filename or "").name).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    return name[-120:] or "document"


def _pdf(data: bytes) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return [{"text": page.extract_text() or "", "page": number} for number, page in enumerate(reader.pages, 1)]


def _docx(data: bytes) -> list[dict]:
    import docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        parts += [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
    return [{"text": "\n".join(parts), "page": None}]


def _csv(data: bytes) -> list[dict]:
    """One line per row, each value labelled with its column; 20 rows per segment."""
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace"))))
    lines = ["; ".join(f"{k}: {v}" for k, v in row.items() if k) for row in rows]
    return [{"text": "\n".join(lines[i:i + 20]), "page": None} for i in range(0, len(lines), 20)]


def _text(data: bytes) -> list[dict]:
    return [{"text": data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n"), "page": None}]


_LOADERS = {".pdf": _pdf, ".docx": _docx, ".csv": _csv, ".txt": _text, ".md": _text, ".markdown": _text}


def load_bytes(data: bytes, filename: str) -> list[dict]:
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix not in _LOADERS:
        raise UnsupportedDocument(f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED)}")
    try:
        segments = _LOADERS[suffix](data)
    except Exception as exc:
        raise UnsupportedDocument(f"Could not read this {suffix} file.") from exc
    segments = [s for s in segments if s["text"].strip()]
    if not segments:
        raise UnsupportedDocument("No text found in the file (scanned PDFs are not supported).")
    return segments
