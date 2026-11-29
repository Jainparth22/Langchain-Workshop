"""LLM access with fallback at call time.

Two roles are used so that cheap steps do not spend the large model's quota:
  "smart" writes the answer, "fast" plans and checks.

Each call walks the configured providers in order. If one raises (bad key,
rate limit after retries, model removed, network), the next one is tried.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """No provider could answer."""


@dataclass
class LLMReply:
    message: AIMessage
    provider: str
    tokens: int

    @property
    def text(self) -> str:
        content = self.message.content
        if isinstance(content, str):
            return content
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def _groq(s: Settings, role: str):
    from langchain_groq import ChatGroq

    model = s.groq_model if role == "smart" else s.groq_fast_model
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    return ChatGroq(model=model, api_key=s.groq_api_key, temperature=0, max_tokens=s.llm_max_tokens,
                    timeout=s.llm_timeout_seconds, max_retries=2, **extra)


def _openai(s: Settings, role: str):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key, temperature=0,
                      max_tokens=s.llm_max_tokens, timeout=s.llm_timeout_seconds, max_retries=2)


def _ollama(s: Settings, role: str):
    from langchain_ollama import ChatOllama

    return ChatOllama(model=s.ollama_model, base_url=s.ollama_base_url, temperature=0)


class LLMGateway:
    def __init__(self, settings: Settings, builders: dict[str, Callable] | None = None):
        self.settings = settings
        configured = {
            "groq": bool(settings.groq_api_key),
            "openai": bool(settings.openai_api_key),
            "ollama": settings.ollama_enabled,
        }
        self._builders = builders or {"groq": _groq, "openai": _openai, "ollama": _ollama}
        self.providers = [p for p in settings.llm_provider_order if configured.get(p) and p in self._builders]
        self._clients: dict[tuple[str, str], object] = {}

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def signature(self) -> str:
        """Identifies the model setup, used in cache keys."""
        s = self.settings
        return "|".join([*self.providers, s.groq_model, s.groq_fast_model, s.openai_model, s.ollama_model])

    def chat(self, role: str, messages: list[BaseMessage], tools: list | None = None) -> LLMReply:
        errors = []
        for provider in self.providers:
            try:
                key = (provider, role)
                if key not in self._clients:
                    self._clients[key] = self._builders[provider](self.settings, role)
                client = self._clients[key]
                if tools:
                    client = client.bind_tools(tools)
                message = client.invoke(messages)
                usage = getattr(message, "usage_metadata", None) or {}
                return LLMReply(message, provider, usage.get("total_tokens", 0))
            except Exception as exc:  # noqa: BLE001 - any provider failure moves on to the next one
                logger.warning("LLM provider failed",
                               extra={"data": {"provider": provider, "role": role, "error": type(exc).__name__}})
                errors.append(f"{provider}: {type(exc).__name__}")
        raise LLMUnavailable("; ".join(errors) or "no LLM provider is configured")
