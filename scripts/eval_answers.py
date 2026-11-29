"""Live end-to-end check against the configured language model (uses your quota).

    python -m scripts.eval_answers [--ragas]

Runs a few questions through the whole agent graph and checks that each answer
contains the expected figure. Pauses between questions for free-tier limits.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from app.api.main import create_app
from app.core.config import Settings
from app.evaluation.ragas_eval import run_ragas
from app.guardrails.output_guard import DISCLAIMER

CASES = [
    {"question": "What was TechNova's total revenue in FY2024?", "expect": ["4,820", "4.82"],
     "reference": "TechNova's FY2024 revenue was $4.82 billion."},
    {"question": "By what percentage did Northwind's net income grow in FY2024?", "expect": ["15.8", "16"],
     "reference": "Northwind's net income grew about 15.8%, from $373 million to $432 million."},
    {"question": "Which company had the higher EBITDA margin, TechNova or Northwind?", "expect": ["TechNova"],
     "reference": "TechNova, with 30.7% against Northwind's 24.0%."},
    {"question": "When do Northwind's senior notes mature, and how large are they?", "expect": ["2026"],
     "reference": "$600 million of senior notes mature in March 2026."},
    {"question": "What is TechNova's parental leave policy?", "expect": ["not", "no "],
     "reference": "The documents do not describe a parental leave policy."},
]


def ragas_sample(case: dict, result: dict) -> dict:
    """Give the judge the same evidence the model had, and only the model's own words."""
    evidence = [f"{s['source']} | {s['section'] or ''}\n{s['snippet']}" for s in result["sources"]]
    if result["calculations"]:
        evidence.append("Calculator results:\n" + "\n".join(result["calculations"]))
    return {"question": case["question"], "ground_truth": case["reference"],
            "generated_answer": result["answer"].replace(DISCLAIMER, "").strip(), "retrieved_contexts": evidence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ragas", action="store_true", help="also score the answers with RAGAS")
    parser.add_argument("--pause", type=float, default=30.0)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(db_path=str(Path(folder) / "eval.db"), answer_cache_enabled=False)
        state = create_app(settings).state
        if not state.llm.available:
            raise SystemExit("No language model configured. Put GROQ_API_KEY in .env.")
        state.ingestion.ingest_folder("eval", settings.sample_dir)

        samples, passed = [], 0
        for number, case in enumerate(CASES):
            if number:
                time.sleep(args.pause)
            result = state.chat.ask("eval", case["question"])
            ok = any(e.lower() in result["answer"].lower() for e in case["expect"])
            passed += ok
            print(json.dumps({"question": case["question"], "contains_expected": ok, "status": result["status"],
                              "critic": result["critic_verdict"], "revisions": result["revision_count"],
                              "tools": [c.split(" = ")[0] for c in result["calculations"]],
                              "tokens": result["tokens"], "ms": result["total_latency_ms"],
                              "warnings": result["warnings"], "answer": result["answer"][:300]}, indent=1))
            samples.append(ragas_sample(case, result))
        print(f"\n{passed}/{len(CASES)} answers contain the expected text")
        if args.ragas:
            print(json.dumps(run_ragas(samples[:4], settings, state.embedder), indent=1))


if __name__ == "__main__":
    main()
