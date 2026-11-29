"""Split documents into chunks.

Text is first cut at section headings, and each chunk remembers the document
title and its heading ("Acme Annual Report > BALANCE SHEET"). Both are searched
together with the chunk, so a bare row such as "EBITDA 1,480" still says which
company and which statement it belongs to.

Strategies: recursive (default), sentence, semantic.
"""

from __future__ import annotations

import re

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings

_HEADING = re.compile(r"^(?:#{1,4}\s+(?P<md>.+)|(?P<caps>[A-Z][A-Z0-9 &/()'.,\-–—]{5,90}?)(?:\s*\([^)]{0,60}\))?)$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def content_type(text: str) -> str:
    """'tabular' when many lines look like rows of figures."""
    lines = [line for line in text.splitlines() if line.strip()]
    rows = [line for line in lines if len(re.findall(r"\$?\d[\d,.]*%?", line)) >= 2 or line.count("|") >= 2]
    return "tabular" if lines and len(rows) / len(lines) >= 0.4 else "narrative"


def split_sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        # "EBITDA        756        667" is a table row in capitals, not a heading
        table_row = re.search(r"\S\s{3,}\S", line.strip()) or len(re.findall(r"\d[\d,.]*", line)) >= 3
        if match and (match.group("md") or (not table_row and sum(c.isalpha() for c in line) >= 4)):
            sections.append(((match.group("md") or match.group("caps")).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(title, "\n".join(body).strip()) for title, body in sections if "\n".join(body).strip()]


def document_title(segments: list[dict]) -> str:
    """The first line of the document, when it is short enough to be a title."""
    first = next((line.strip().lstrip("# ") for s in segments for line in s["text"].splitlines() if line.strip()), "")
    return first if len(first) <= 120 and not first.endswith((".", ":", ";", ",")) else ""


def _recursive(text: str, size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=min(overlap, size // 2), separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_text(text)


def _pack(units: list[str], size: int) -> list[str]:
    """Join whole units into chunks no longer than `size` where possible."""
    chunks, current = [], ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            current = ""
        current = f"{current} {unit}".strip()
    return chunks + ([current] if current else [])


def _sentences(text: str) -> list[str]:
    return [s.strip() for line in text.splitlines() for s in _SENTENCE_END.split(line) if s.strip()]


def _semantic(text: str, size: int, embed) -> list[str]:
    """Start a new chunk where neighbouring sentences are least alike."""
    sentences = _sentences(text)
    if len(sentences) < 3:
        return _pack(sentences, size)
    vectors = embed(sentences)
    similarity = np.sum(vectors[:-1] * vectors[1:], axis=1)
    cut = np.percentile(similarity, 20)
    groups, current = [], [sentences[0]]
    for sentence, score in zip(sentences[1:], similarity):
        if score <= cut:
            groups.append(current)
            current = []
        current.append(sentence)
    groups.append(current)
    return [chunk for group in groups for chunk in _pack(group, size)]


def chunk_segments(segments: list[dict], settings: Settings, embed=None, strategy: str | None = None) -> list[dict]:
    strategy = strategy or settings.chunking_strategy
    chunks: list[dict] = []
    title = document_title(segments)
    for segment in segments:
        for section, body in split_sections(segment["text"]):
            kind = content_type(body)
            size = settings.chunk_size_tabular if kind == "tabular" else settings.chunk_size_narrative
            if strategy == "sentence":
                pieces = _pack(_sentences(body), size)
            elif strategy == "semantic":
                if embed is None:
                    raise ValueError("semantic chunking needs an embedding function")
                pieces = _semantic(body, size, embed)
            elif strategy == "recursive":
                pieces = _recursive(body, size, settings.chunk_overlap)
            else:
                raise ValueError(f"Unknown chunking strategy: {strategy}")
            chunks += [{"text": piece, "section": " > ".join(p for p in (title, section) if p) or None, "page": segment.get("page"), "type": kind}
                       for piece in pieces if piece.strip()]
    return chunks
