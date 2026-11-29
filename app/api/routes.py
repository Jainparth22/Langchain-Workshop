"""HTTP endpoints. Handlers are plain `def`, so FastAPI runs the blocking
model and database work in a thread pool and the server stays responsive."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.security import corpus_of, limit_demo_chats, require_key, require_owner
from app.evaluation.ragas_eval import EvaluationUnavailable, run_ragas
from app.ingestion.loaders import UnsupportedDocument
from app.services.chat import SessionNotFound

logger = logging.getLogger(__name__)
router = APIRouter()

SESSION_ID = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    session_id: str | None = Field(None, pattern=SESSION_ID)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_n: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid_rerank", pattern="^(bm25|dense|hybrid|hybrid_rerank)$")


class EvalSample(BaseModel):
    question: str = Field(max_length=2000)
    ground_truth: str = Field(max_length=4000)
    generated_answer: str = Field(max_length=8000)
    retrieved_contexts: list[str] = Field(max_length=10)


class EvalRequest(BaseModel):
    samples: list[EvalSample] = Field(min_length=1, max_length=5)


def _services(request: Request):
    return request.app.state


def _checked_session(request: Request, owner: str, session_id: str | None) -> None:
    if session_id:
        try:
            _services(request).chat.check_session(owner, session_id)
        except SessionNotFound:
            raise HTTPException(404, "Session not found.")


@router.get("/health", tags=["Health"])
def health(request: Request) -> dict:
    state = _services(request)
    return {"status": "healthy", "service": state.settings.app_name, "version": state.settings.app_version,
            "llm_configured": state.llm.providers, "demo": state.settings.demo_mode}


@router.get("/stats", tags=["Health"])
def stats(request: Request, owner: str = Depends(require_key)) -> dict:
    state = _services(request)
    return {"since_start": dict(state.chat.stats),
            "embedding_cache": {"hits": state.embedder.hits, "misses": state.embedder.misses},
            "documents": len(state.db.list_documents(corpus_of(owner)))}


@router.post("/chat", tags=["Chat"])
def chat(body: ChatRequest, request: Request, owner: str = Depends(limit_demo_chats)) -> dict:
    _checked_session(request, owner, body.session_id)
    return _services(request).chat.ask(owner, body.query, body.session_id, corpus_of(owner))


@router.post("/chat/stream", tags=["Chat"])
def chat_stream(body: ChatRequest, request: Request, owner: str = Depends(limit_demo_chats)):
    """Server-sent events: one per agent step, then the result."""
    _checked_session(request, owner, body.session_id)

    def events():
        try:
            for event in _services(request).chat.run(owner, body.query, body.session_id, corpus_of(owner)):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception:
            logger.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The request failed.'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/search", tags=["Retrieval"])
def search(body: SearchRequest, request: Request, owner: str = Depends(require_owner)) -> dict:
    """Retrieval only: no language model is called."""
    found = _services(request).knowledge_base.search(corpus_of(owner), body.query, body.top_n, body.mode)
    return {"mode": body.mode, "results": found}


@router.get("/documents", tags=["Documents"])
def list_documents(request: Request, owner: str = Depends(require_owner)) -> dict:
    return {"documents": _services(request).db.list_documents(corpus_of(owner))}


@router.delete("/documents/{document_id}", tags=["Documents"])
def delete_document(document_id: str, request: Request, owner: str = Depends(require_key)) -> dict:
    if not _services(request).db.delete_document(owner, document_id):
        raise HTTPException(404, "Document not found.")
    return {"status": "deleted", "document_id": document_id}


@router.post("/ingest/file", tags=["Documents"])
def ingest_file(request: Request, file: UploadFile = File(...), owner: str = Depends(require_key)) -> dict:  # noqa: B008
    state = _services(request)
    limit = state.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {state.settings.max_upload_mb} MB.")
    try:
        return state.ingestion.ingest(owner, data, file.filename or "")
    except UnsupportedDocument as exc:
        raise HTTPException(400, str(exc))


@router.post("/ingest/directory", tags=["Documents"])
def ingest_directory(request: Request, owner: str = Depends(require_key)) -> dict:
    """Index the server's inbox folder (INBOX_DIR). Callers cannot choose a path."""
    state = _services(request)
    return {"results": state.ingestion.ingest_folder(owner, state.settings.inbox_dir)}


@router.post("/ingest/samples", tags=["Documents"])
def ingest_samples(request: Request, owner: str = Depends(require_key)) -> dict:
    """Index the bundled sample reports (fictional companies)."""
    state = _services(request)
    return {"results": state.ingestion.ingest_folder(owner, str(Path(state.settings.sample_dir)))}


@router.get("/sessions", tags=["Sessions"])
def list_sessions(request: Request, owner: str = Depends(require_owner)) -> dict:
    sessions = _services(request).db.list_sessions(owner)
    return {"sessions": sessions, "count": len(sessions)}


@router.post("/sessions/new", tags=["Sessions"])
def new_session(request: Request, owner: str = Depends(require_owner)) -> dict:
    return {"session_id": _services(request).db.create_session(owner), "status": "created"}


@router.get("/sessions/{session_id}/history", tags=["Sessions"])
def history(session_id: str, request: Request, limit: int = Query(50, ge=1, le=200),
            owner: str = Depends(require_owner)) -> dict:
    db = _services(request).db
    if db.session_owner(session_id) != owner:
        raise HTTPException(404, "Session not found.")
    turns = db.get_history(owner, session_id, turns=limit)
    return {"session_id": session_id, "turns": turns, "count": len(turns)}


@router.delete("/sessions/{session_id}", tags=["Sessions"])
def delete_session(session_id: str, request: Request, owner: str = Depends(require_owner)) -> dict:
    if not _services(request).db.delete_session(owner, session_id):
        raise HTTPException(404, "Session not found.")
    return {"status": "deleted", "session_id": session_id}


@router.post("/evaluate", tags=["Evaluation"])
def evaluate(body: EvalRequest, request: Request, owner: str = Depends(require_key)) -> dict:
    state = _services(request)
    try:
        return run_ragas([s.model_dump() for s in body.samples], state.settings, state.embedder)
    except EvaluationUnavailable as exc:
        raise HTTPException(503, str(exc))
