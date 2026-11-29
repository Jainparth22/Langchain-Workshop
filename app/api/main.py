"""Application factory.

Run with:  uvicorn app.api.main:create_app --factory
Tests pass in fake models; production builds the real ones.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agents.graph import build_graph
from app.api.routes import router
from app.api.security import DEMO_CORPUS, SlidingWindow
from app.core.config import Settings, get_settings
from app.core.llm import LLMGateway
from app.core.logging import setup_logging
from app.ingestion.service import IngestionService
from app.retrieval.hybrid import KnowledgeBase
from app.retrieval.models import CachedEmbedder, CrossEncoderReranker, SentenceEmbedder
from app.services.chat import ChatService
from app.storage.db import Database

logger = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent.parent / "static"
CSP = ("default-src 'self'; frame-ancestors 'self' https://huggingface.co; "
       "base-uri 'none'; form-action 'self'")


def create_app(settings: Settings | None = None, llm=None, embedder=None, reranker=None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    if not settings.api_keys and not settings.demo_mode:
        raise RuntimeError(
            "API_KEYS is not set. Create one with:  "
            'python -c "import secrets; print(secrets.token_urlsafe(24))"  and put it in .env')
    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        os.environ.update(LANGCHAIN_TRACING_V2="true", LANGCHAIN_API_KEY=settings.langchain_api_key,
                          LANGCHAIN_PROJECT=settings.langchain_project)

    db = Database(settings.db_path)
    embedder = CachedEmbedder(embedder or SentenceEmbedder(settings.embedding_model, settings.device), db)
    if reranker is None and settings.reranker_enabled:
        reranker = CrossEncoderReranker(settings.reranker_model, settings.device)
    llm = llm or LLMGateway(settings)
    knowledge_base = KnowledgeBase(db, embedder, reranker if settings.reranker_enabled else None,
                                   top_k=settings.retriever_top_k, alpha=settings.hybrid_alpha)

    app = FastAPI(title=settings.app_name, version=settings.app_version,
                  description="Multi-agent question answering over financial documents.")
    state = app.state
    state.settings, state.db, state.llm, state.embedder = settings, db, llm, embedder
    state.knowledge_base = knowledge_base  # one instance, shared by ingestion and chat
    state.ingestion = IngestionService(settings, db, embedder)
    state.chat = ChatService(settings, db, llm, build_graph(settings, llm, knowledge_base))
    state.requests, state.failures = SlidingWindow(), SlidingWindow()
    state.demo_day = SlidingWindow(window=86_400)
    if settings.demo_mode:
        state.ingestion.ingest_folder(DEMO_CORPUS, settings.sample_dir)

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path == "/" or request.url.path.startswith("/static"):
            response.headers["Content-Security-Policy"] = CSP
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        reference = uuid.uuid4().hex[:12]
        logger.error("unhandled error", exc_info=exc, extra={"data": {"reference": reference}})
        return JSONResponse(status_code=500, content={"detail": f"Internal error. Reference: {reference}"})

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.include_router(router)
    logger.info("application ready", extra={"data": {"llm_providers": llm.providers}})
    return app
