"""RAGAS scoring with the configured model as judge. Optional dependency:

    pip install -r requirements-eval.txt
"""

from __future__ import annotations

import logging
import math

logger = logging.getLogger(__name__)

THRESHOLDS = {"faithfulness": 0.85, "answer_relevancy": 0.80, "context_precision": 0.75, "context_recall": 0.70}


class EvaluationUnavailable(RuntimeError):
    pass


def _judge(settings):
    if settings.groq_api_key:
        from langchain_groq import ChatGroq

        return ChatGroq(model=settings.groq_fast_model, api_key=settings.groq_api_key, temperature=0, max_retries=6,
                        max_tokens=4096, reasoning_effort="low" if "gpt-oss" in settings.groq_fast_model else None)
    if settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)
    raise EvaluationUnavailable("Evaluation needs GROQ_API_KEY or OPENAI_API_KEY.")


def summarise(rows: list[dict]) -> dict:
    """Average each metric, ignoring samples the judge could not score."""
    metrics, status = {}, {}
    for name, threshold in THRESHOLDS.items():
        values = [r[name] for r in rows if isinstance(r.get(name), (int, float)) and not math.isnan(r[name])]
        metrics[name] = round(sum(values) / len(values), 4) if values else None
        status[name] = "NOT_SCORED" if not values else "PASS" if metrics[name] >= threshold else "FAIL"
    return {"metrics": metrics, "threshold_status": status, "sample_count": len(rows),
            "per_sample": [{k: (None if isinstance(r.get(k), float) and math.isnan(r[k]) else r.get(k))
                            for k in THRESHOLDS} for r in rows],
            "overall_pass": all(v == "PASS" for v in status.values())}


def run_ragas(samples: list[dict], settings, embedder) -> dict:
    judge = _judge(settings)
    try:
        from langchain_core.embeddings import Embeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
        from ragas.run_config import RunConfig
    except ImportError as exc:
        raise EvaluationUnavailable("RAGAS is not installed: pip install -r requirements-eval.txt") from exc

    class Local(Embeddings):
        def embed_documents(self, texts):
            return embedder(list(texts)).tolist()

        def embed_query(self, text):
            return embedder([text])[0].tolist()

    dataset = EvaluationDataset.from_list([
        {"user_input": s["question"], "reference": s["ground_truth"], "response": s["generated_answer"],
         "retrieved_contexts": s["retrieved_contexts"]} for s in samples])
    names = {"faithfulness": "faithfulness", "answer_relevancy": "answer_relevancy",
             "llm_context_precision_with_reference": "context_precision", "context_recall": "context_recall"}
    try:
        result = evaluate(
            dataset,
            # strictness=1: Groq returns one completion per request
            metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(),
                     LLMContextRecall()],
            llm=LangchainLLMWrapper(judge), embeddings=LangchainEmbeddingsWrapper(Local()),
            run_config=RunConfig(max_workers=1, timeout=180), show_progress=False)
        rows = [{names.get(k, k): v for k, v in row.items()}
                for row in result.to_pandas().to_dict(orient="records")]
    except Exception as exc:
        logger.error("RAGAS run failed", exc_info=exc)
        raise EvaluationUnavailable(f"RAGAS run failed ({type(exc).__name__}).") from exc
    return summarise(rows)
