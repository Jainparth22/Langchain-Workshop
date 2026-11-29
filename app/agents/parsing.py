"""Read JSON from a model reply and validate it."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def extract_json(text: str) -> dict:
    """First JSON object in the reply; ignores <think> blocks, code fences and prose."""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object in the model reply")


class Plan(BaseModel):
    standalone_question: str = Field(min_length=3, max_length=2000)
    tier: int = Field(ge=1, le=3)
    search_queries: list[str] = Field(min_length=1)

    @field_validator("search_queries")
    @classmethod
    def at_most_three(cls, queries):
        return [q[:300] for q in queries if q.strip()][:3]


class Critique(BaseModel):
    verdict: Literal["PASS", "NEEDS_REVISION", "FAIL"]  # required: no default means no silent PASS
    faithfulness_score: float | None = Field(None, ge=0, le=1)
    unsupported_claims: list[str] = Field(default_factory=list)
    revision_instructions: str = ""
    follow_up_query: str = ""
