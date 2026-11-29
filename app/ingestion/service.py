"""Load → chunk → embed → store."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from app.core.config import Settings
from app.ingestion.chunker import chunk_segments
from app.ingestion.loaders import SUPPORTED, UnsupportedDocument, load_bytes, safe_name
from app.retrieval.hybrid import search_text


class IngestionService:
    def __init__(self, settings: Settings, db, embedder):
        self.settings, self.db, self.embedder = settings, db, embedder

    def ingest(self, owner: str, data: bytes, filename: str) -> dict:
        start = time.monotonic()
        name = safe_name(filename)
        digest = hashlib.sha256(data).hexdigest()
        existing = self.db.find_document(owner, digest)
        if existing:
            return {"status": "already_indexed", "document_id": existing["id"], "file": existing["name"],
                    "chunks": existing["chunk_count"], "elapsed_s": round(time.monotonic() - start, 2),
                    "strategy": existing["strategy"]}

        chunks = chunk_segments(load_bytes(data, name), self.settings, embed=self.embedder)
        if not chunks:
            raise UnsupportedDocument("No text found in the file.")
        if len(chunks) > self.settings.max_chunks_per_document:
            raise UnsupportedDocument("The document is too large to index.")
        vectors = self.embedder([search_text(c) for c in chunks])
        for chunk, vector in zip(chunks, vectors):
            chunk["vector"] = vector.tobytes()
        doc_id = self.db.add_document(owner, name, digest, self.settings.chunking_strategy, chunks)
        return {"status": "indexed", "document_id": doc_id, "file": name, "chunks": len(chunks),
                "elapsed_s": round(time.monotonic() - start, 2), "strategy": self.settings.chunking_strategy}

    def ingest_folder(self, owner: str, folder: str) -> list[dict]:
        """Index a folder chosen by the server's configuration, never by the caller."""
        root = Path(folder).resolve()
        if not root.is_dir():
            return []
        results = []
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.is_symlink() or path.suffix.lower() not in SUPPORTED:
                continue
            if path.stat().st_size > self.settings.max_upload_mb * 1024 * 1024:
                results.append({"status": "skipped", "file": path.name, "reason": "too large"})
                continue
            try:
                results.append(self.ingest(owner, path.read_bytes(), path.name))
            except UnsupportedDocument as exc:
                results.append({"status": "skipped", "file": path.name, "reason": str(exc)})
        return results
