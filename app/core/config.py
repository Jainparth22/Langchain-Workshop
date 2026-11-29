"""All settings, read from environment variables or a local .env file."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PLACEHOLDER_KEYS = {"dev-key-change-in-production", "change-me", "your-api-key"}


def _split(value):
    """Accept either a JSON list or a comma-separated string."""
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            return json.loads(value)
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "FinSight AI"
    app_version: str = "2.0.0"
    log_level: str = "INFO"

    # Security. There is deliberately no default key.
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)
    rate_limit_per_minute: int = 60
    auth_failures_per_minute: int = 10
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # Public showcase: visitors need no key, can only read the sample reports and chat.
    demo_mode: bool = False
    demo_chats_per_minute: int = 5
    demo_chats_per_day: int = 100

    # LLM providers, tried in this order. Unconfigured ones are skipped.
    llm_provider_order: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["groq", "openai", "ollama"]
    )
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"  # writes the answer
    groq_fast_model: str = "openai/gpt-oss-20b"  # plans and checks
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    llm_max_tokens: int = 2048
    llm_timeout_seconds: float = 60.0

    # Models that run locally
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_enabled: bool = True
    device: str = "cpu"

    # Storage
    db_path: str = "data/finsight.db"
    inbox_dir: str = "data/inbox"  # the only folder /ingest/directory may read
    sample_dir: str = "data/sample_docs"

    # Chunking (sizes are in characters)
    chunking_strategy: Literal["recursive", "sentence", "semantic"] = "recursive"
    chunk_size_narrative: int = 900
    chunk_size_tabular: int = 600
    chunk_overlap: int = 120
    max_upload_mb: int = 10
    max_chunks_per_document: int = 1500

    # Retrieval
    retriever_top_k: int = 10  # candidates from each of BM25 and dense search
    hybrid_alpha: float = Field(0.6, ge=0.0, le=1.0)  # 0 = only BM25, 1 = only dense

    # Agents
    max_revisions: int = Field(1, ge=0, le=3)
    max_tool_steps: int = Field(3, ge=0, le=6)
    history_turns: int = 3
    input_guard_enabled: bool = True
    output_guard_enabled: bool = True
    faithfulness_threshold: float = 0.7

    # Caching
    answer_cache_enabled: bool = True
    answer_cache_ttl_seconds: int = 3600

    # Optional LangSmith tracing
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "finsight-ai"

    @field_validator("api_keys", "cors_origins", "llm_provider_order", mode="before")
    @classmethod
    def split_lists(cls, v):
        return _split(v)

    @field_validator("api_keys")
    @classmethod
    def no_placeholder_keys(cls, keys):
        for key in keys:
            if key in PLACEHOLDER_KEYS or len(key) < 16:
                raise ValueError("API_KEYS entries must be at least 16 characters and not a placeholder.")
        return keys


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
