"""Offline retrieval benchmark: BM25 vs dense vs hybrid vs hybrid + reranker.

    python -m scripts.eval_retrieval            (no API key, no language model)
    python -m scripts.eval_retrieval --questions data/eval/heldout_questions.json

heldout_questions.json holds reworded questions written after the retrieval code
was finished and before it was run on them. Do not tune against them.

A question counts as found at rank r if the r-th passage comes from the right
company's report and contains one of the expected texts.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from app.core.config import Settings
from app.ingestion.service import IngestionService
from app.retrieval.hybrid import MODES, KnowledgeBase
from app.retrieval.models import CachedEmbedder, CrossEncoderReranker, SentenceEmbedder
from app.storage.db import Database


def evaluate(settings: Settings, embedder, reranker, questions: list[dict]) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        db = Database(str(Path(folder) / "eval.db"))
        cached = CachedEmbedder(embedder, db)
        ingestion = IngestionService(settings, db, cached)
        chunks = sum(r.get("chunks", 0) for r in ingestion.ingest_folder("eval", settings.sample_dir))
        knowledge_base = KnowledgeBase(db, cached, reranker, settings.retriever_top_k, settings.hybrid_alpha)
        rows = {}
        for mode in MODES:
            ranks, started = [], time.perf_counter()
            for item in questions:
                found = knowledge_base.search("eval", item["question"], top_n=5, mode=mode)
                rank = next((i for i, c in enumerate(found, 1)
                             if c["source"].startswith(item["source"]) and any(e in c["text"] for e in item["evidence"])), 0)
                ranks.append(rank)
            total = len(questions)
            rows[mode] = {
                "hit@1": round(sum(r == 1 for r in ranks) / total, 3),
                "hit@3": round(sum(0 < r <= 3 for r in ranks) / total, 3),
                "hit@5": round(sum(r > 0 for r in ranks) / total, 3),
                "mrr@5": round(sum(1 / r for r in ranks if r) / total, 3),
                "ms_per_query": round((time.perf_counter() - started) * 1000 / total, 1),
                "missed": [q["question"] for q, r in zip(questions, ranks) if not r],
            }
        return {"chunks": chunks, "questions": len(questions), "modes": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default=None, choices=["recursive", "sentence", "semantic"])
    parser.add_argument("--questions", default="data/eval/questions.json")
    args = parser.parse_args()
    overrides = {"chunking_strategy": args.strategy} if args.strategy else {}
    settings = Settings(**overrides)
    embedder = SentenceEmbedder(settings.embedding_model, settings.device)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.device)
    embedder(["warm up"]), reranker("warm up", ["warm up"])
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = evaluate(settings, embedder, reranker, questions)

    print(f"strategy={settings.chunking_strategy} chunks={report['chunks']} questions={report['questions']}")
    print(f"{'mode':<15}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'mrr@5':>7}{'ms/query':>10}")
    for mode, r in report["modes"].items():
        print(f"{mode:<15}{r['hit@1']:>7}{r['hit@3']:>7}{r['hit@5']:>7}{r['mrr@5']:>7}{r['ms_per_query']:>10}")
    for mode, r in report["modes"].items():
        if r["missed"]:
            print(f"missed by {mode}: {r['missed']}")


if __name__ == "__main__":
    main()
