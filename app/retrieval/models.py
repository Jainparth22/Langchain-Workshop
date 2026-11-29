"""Local embedding model and cross-encoder. Loaded on first use."""

from __future__ import annotations

import hashlib
import threading

import numpy as np


class SentenceEmbedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.name, self.device = model_name, device
        self._model = None
        self._lock = threading.Lock()

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name, device=self.device)
        vectors = self._model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.name, self.device = model_name, device
        self._model = None
        self._lock = threading.Lock()

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.name, device=self.device)
        return [float(s) for s in self._model.predict([(query, t) for t in texts], show_progress_bar=False)]


class CachedEmbedder:
    """Stores each text's vector in SQLite so it is computed only once."""

    def __init__(self, embedder, db):
        self.embedder, self.db = embedder, db
        self.name = embedder.name
        self.hits = self.misses = 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha256(f"{self.name}\x00{t}".encode()).hexdigest() for t in texts]
        cached = self.db.get_embeddings(keys)
        missing = {k: t for k, t in zip(keys, texts) if k not in cached}
        self.hits += sum(k in cached for k in keys)
        self.misses += len(missing)
        if missing:
            fresh = self.embedder(list(missing.values()))
            new = [(k, np.asarray(v, dtype="float32").tobytes()) for k, v in zip(missing, fresh)]
            self.db.put_embeddings(new)
            cached.update(dict(new))
        return np.stack([np.frombuffer(cached[k], dtype="float32") for k in keys])
