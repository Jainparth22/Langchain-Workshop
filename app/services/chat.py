"""One chat turn: ownership check → cache → agent graph → save history."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import Counter

from app.core.config import Settings
from app.guardrails.output_guard import DISCLAIMER
from app.retrieval.hybrid import MAX_SECTION_CHARS

logger = logging.getLogger(__name__)


class SessionNotFound(LookupError):
    pass


class ChatService:
    def __init__(self, settings: Settings, db, llm, graph):
        self.settings, self.db, self.llm, self.graph = settings, db, llm, graph
        self.stats: Counter = Counter()

    def check_session(self, owner: str, session_id: str) -> None:
        """A session id that belongs to someone else behaves as if it did not exist."""
        if self.db.session_owner(session_id) not in (None, owner):
            raise SessionNotFound(session_id)

    def _cache_key(self, corpus: str, question: str, history: list[dict]) -> str:
        s = self.settings
        material = [corpus, self.db.corpus_version(corpus), " ".join(question.lower().split()),
                    [(m["role"], m["content"]) for m in history], self.llm.signature(),
                    s.retriever_top_k, s.hybrid_alpha, s.max_revisions, s.reranker_enabled]
        return hashlib.sha256(json.dumps(material).encode()).hexdigest()

    def run(self, owner: str, question: str, session_id: str | None = None, corpus: str | None = None):
        """`owner` owns the chat; `corpus` owns the documents (the same, except in demo mode).

        Yield {"type": "step", ...} for each agent step, then one {"type": "result", ...}."""
        corpus = corpus or owner
        started = time.monotonic()
        correlation_id = uuid.uuid4().hex[:12]
        session_id = session_id or str(uuid.uuid4())
        self.check_session(owner, session_id)
        history = [{"role": m["role"], "content": m["content"]}
                   for m in self.db.get_history(owner, session_id, turns=self.settings.history_turns)]

        key = self._cache_key(corpus, question, history)
        result = (self.db.get_answer(key, self.settings.answer_cache_ttl_seconds)
                  if self.settings.answer_cache_enabled else None)
        if result:
            result.update(cached=True, tokens=0)
            yield {"type": "step", "node": "answer_cache", "summary": "hit: no model was called", "ms": 0}
        else:
            state: dict = {}
            initial = {"owner": corpus, "question": question, "history": history, "trace": [], "llm_calls": []}
            for mode, data in self.graph.stream(initial, stream_mode=["updates", "values"]):
                if mode == "values":
                    state = data
                    continue
                for update in data.values():
                    for step in (update or {}).get("trace", []):
                        yield {"type": "step", **step}
            result = self._result(state)
            # only answers that passed every check are reused
            if self.settings.answer_cache_enabled and result["status"] == "verified":
                self.db.put_answer(key, corpus, result)

        result.update(session_id=session_id, correlation_id=correlation_id,
                      total_latency_ms=round((time.monotonic() - started) * 1000, 1))
        blocked = result["status"] == "blocked"
        self.db.add_turn(
            owner, session_id, "[question blocked by the input guard]" if blocked else question, result["answer"],
            {k: result[k] for k in ("status", "warnings", "sources", "calculations", "cached")})

        self.stats.update({"requests": 1, f"status_{result['status']}": 1,
                           "cache_hits": int(result["cached"]), "llm_tokens": result["tokens"]})
        # ids and numbers only: questions and answers are never logged
        logger.info("chat_complete", extra={"data": {
            "correlation_id": correlation_id, "status": result["status"], "cached": result["cached"],
            "tokens": result["tokens"], "latency_ms": result["total_latency_ms"],
            "revisions": result["revision_count"], "passages": result["docs_retrieved"]}})
        yield {"type": "result", **result}

    def _result(self, state: dict) -> dict:
        status = state["status"]
        critique = state.get("critique", {})
        calls = state.get("llm_calls", [])
        sources = [
            {"n": number, "source": s["source"], "section": s.get("section"), "page": s.get("page"),
             "snippet": s["text"][:MAX_SECTION_CHARS], "rrf_score": s.get("rrf_score"), "rerank_score": s.get("rerank_score")}
            for number, s in enumerate(state.get("sources", []), 1)]
        answer = state["answer"]
        if status not in ("blocked", "no_evidence", "error"):
            answer = f"{answer}\n\n{DISCLAIMER}"
        return {
            "answer": answer, "status": status, "output_safe": status == "verified",
            "query_tier": state.get("tier", 0), "standalone_question": state.get("standalone_question"),
            "critic_verdict": critique.get("verdict", "NOT_RUN"),
            "faithfulness_score": critique.get("faithfulness_score"),
            "docs_retrieved": len(sources), "revision_count": state.get("revisions", 0),
            "sources": sources, "calculations": state.get("calculations", []),
            "warnings": state.get("warnings", []), "trace": state.get("trace", []),
            "tokens": sum(c["tokens"] for c in calls),
            "llm_provider": ", ".join(dict.fromkeys(c["provider"] for c in calls)) or "none",
            "cached": False,
        }

    def ask(self, owner: str, question: str, session_id: str | None = None, corpus: str | None = None) -> dict:
        for event in self.run(owner, question, session_id, corpus):
            if event["type"] == "result":
                return {k: v for k, v in event.items() if k != "type"}
        raise RuntimeError("the pipeline produced no result")
