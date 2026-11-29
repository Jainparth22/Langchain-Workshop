"""Hybrid search: BM25 (words) + FAISS (meaning), fused by rank, then reranked.

One KnowledgeBase object is shared by ingestion and chat. It keeps an in-memory
index per owner and rebuilds it when that owner's corpus version changes, so a
new or deleted document is visible on the very next question.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOPWORDS = set("a an and are as at be by for from how in is it its of on or that the to was were what which with".split())  # noqa: SIM905

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
MAX_SECTION_CHARS = 2400


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def rrf(rankings: list[list[int]], weights: list[float], k: int = 60) -> list[tuple[int, float]]:
    """Weighted Reciprocal Rank Fusion: score = sum of weight / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def join_overlapping(pieces: list[str], longest: int = 200) -> str:
    """Join neighbouring chunks, dropping the text they share."""
    joined = pieces[0]
    for piece in pieces[1:]:
        shared = next((n for n in range(min(longest, len(piece), len(joined)), 11, -1)
                       if joined.endswith(piece[:n])), 0)
        joined += piece[shared:] if shared else "\n" + piece
    return joined


def whole_sections(results: list[dict], chunks: list[dict]) -> list[dict]:
    """Small-to-big: swap each matched chunk for its full section, if that is short enough.

    Matching is more precise on small chunks, but a table split in two is useless
    to the model when only one half arrives.
    """
    sections: dict[tuple, list[dict]] = {}
    for chunk in chunks:
        sections.setdefault((chunk["document_id"], chunk["section"]), []).append(chunk)
    expanded, seen = [], set()
    for result in results:
        siblings = sections[(result["document_id"], result["section"])]
        text = join_overlapping([c["text"] for c in sorted(siblings, key=lambda c: c["ordinal"])])
        if len(text) <= MAX_SECTION_CHARS:
            result = {**result, "id": siblings[0]["id"], "text": text}
        if result["id"] not in seen:
            seen.add(result["id"])
            expanded.append(result)
    return expanded


@dataclass
class _Index:
    version: int
    chunks: list[dict]
    tokens: list[set]
    bm25: BM25Okapi
    faiss: faiss.Index


def search_text(chunk: dict) -> str:
    """What gets embedded and keyword-indexed: heading plus body."""
    return f"{chunk['section']}\n{chunk['text']}" if chunk.get("section") else chunk["text"]


class KnowledgeBase:
    def __init__(self, db, embedder, reranker, top_k: int = 10, alpha: float = 0.6):
        self.db, self.embedder, self.reranker = db, embedder, reranker
        self.top_k, self.alpha = top_k, alpha
        self._indexes: dict[str, _Index] = {}
        self._lock = threading.Lock()

    def _index(self, owner: str) -> _Index | None:
        version = self.db.corpus_version(owner)
        with self._lock:
            index = self._indexes.get(owner)
            if index is None or index.version != version:
                chunks = self.db.load_chunks(owner)
                if not chunks:
                    self._indexes.pop(owner, None)
                    return None
                matrix = np.stack([np.frombuffer(c.pop("vector"), dtype="float32") for c in chunks])
                dense = faiss.IndexFlatIP(matrix.shape[1])  # exact; vectors are unit length, so IP = cosine
                dense.add(matrix)
                tokens = [tokenize(search_text(c)) or ["_"] for c in chunks]
                index = _Index(version, chunks, [set(t) for t in tokens], BM25Okapi(tokens), dense)
                self._indexes[owner] = index
            return index

    def search(self, owner: str, query: str, top_n: int = 5, mode: str = "hybrid_rerank",
               expand: bool = False) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        index = self._index(owner)
        if index is None:
            return []
        k = min(max(self.top_k, top_n), len(index.chunks))

        dense_ids: list[int] = []
        if mode != "bm25":
            _, ids = index.faiss.search(self.embedder([query]), k)
            dense_ids = [int(i) for i in ids[0] if i >= 0]

        bm25_ids: list[int] = []
        if mode != "dense":
            words = set(tokenize(query))
            scores = index.bm25.get_scores(list(words))
            matching = [i for i in range(len(index.chunks)) if words & index.tokens[i]]
            bm25_ids = sorted(matching, key=lambda i: scores[i], reverse=True)[:k]

        alpha = {"bm25": 0.0, "dense": 1.0}.get(mode, self.alpha)
        fused = rrf([dense_ids, bm25_ids], [alpha, 1 - alpha])
        # copies: the shared index must never be modified by a request
        results = [{**index.chunks[i], "rrf_score": round(score, 6)} for i, score in fused]

        if mode == "hybrid_rerank" and self.reranker and results:
            scores = self.reranker(query, [search_text(c) for c in results])
            for chunk, score in zip(results, scores):
                chunk["rerank_score"] = round(score, 4)
            results.sort(key=lambda c: c["rerank_score"], reverse=True)
        if expand:
            results = whole_sections(results, index.chunks)
        return results[:top_n]
