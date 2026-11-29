"""Fake models so tests are fast, repeatable and need no key or download."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.main import create_app
from app.core.config import Settings
from app.core.llm import LLMReply, LLMUnavailable

KEY_A, KEY_B = "test-key-aaaaaaaaaaaa", "test-key-bbbbbbbbbbbb"
REPORT = b"""CONSOLIDATED INCOME STATEMENT

Total Revenue 4,820 4,110
EBITDA 1,480 1,150
Net Income 892 721

RISK FACTORS

Interest rate sensitivity: a 100 basis point rise adds $11.2 million of interest expense.
"""


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += len(texts)
        out = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
            out[row] /= math.sqrt(float((out[row] ** 2).sum())) or 1.0
        return out


def fake_reranker(query, texts):
    words = set(query.lower().split())
    return [float(len(words & set(t.lower().split()))) for t in texts]


class FakeLLM:
    """Scripted replies per agent. A reply may be a string, a dict, an AIMessage or an exception."""

    providers: ClassVar = ["fake"]
    available = True

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.script: dict[str, list] = {}
        self.defaults = {
            "router": {"standalone_question": "What was total revenue?", "tier": 1,
                       "search_queries": ["total revenue"]},
            "responder": "Total revenue was 4,820 [1].",
            "critic": {"verdict": "PASS", "faithfulness_score": 0.95},
        }

    def signature(self):
        return "fake"

    def chat(self, role, messages, tools=None):
        system = messages[0].content
        agent = "router" if "FinSight Router" in system else "critic" if "FinSight Critic" in system else "responder"
        self.calls.append((agent, "\n".join(str(m.content) for m in messages[1:])))
        queue = self.script.get(agent)
        item = queue.pop(0) if queue else self.defaults[agent]
        if item == "DOWN":
            raise LLMUnavailable("down")
        if isinstance(item, dict):
            item = json.dumps(item)
        message = item if isinstance(item, AIMessage) else AIMessage(content=item)
        return LLMReply(message, "fake", 10)

    def count(self, agent):
        return sum(a == agent for a, _ in self.calls)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return Settings(_env_file=None, api_keys=[KEY_A, KEY_B], db_path=str(tmp_path / "test.db"),
                    inbox_dir=str(inbox), max_upload_mb=1)


@pytest.fixture
def app(settings, llm):
    return create_app(settings, llm=llm, embedder=FakeEmbedder(), reranker=fake_reranker)


class Client:
    def __init__(self, app, key):
        self.http = TestClient(app, raise_server_exceptions=False)
        self.headers = {"X-API-Key": key}

    def get(self, path, **kw):
        return self.http.get(path, headers=self.headers, **kw)

    def post(self, path, **kw):
        return self.http.post(path, headers=self.headers, **kw)

    def delete(self, path):
        return self.http.delete(path, headers=self.headers)

    def upload(self, name="report.txt", data=REPORT):
        return self.post("/ingest/file", files={"file": (name, data, "text/plain")})

    def ask(self, question="What was total revenue?", session=None):
        body = {"query": question}
        if session:
            body["session_id"] = session
        return self.post("/chat", json=body)


@pytest.fixture
def alice(app):
    return Client(app, KEY_A)


@pytest.fixture
def bob(app):
    return Client(app, KEY_B)
