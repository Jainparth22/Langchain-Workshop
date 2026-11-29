"""API-key check and rate limiting.

Order matters: the key is verified first, and only then is the caller's quota
counted, so inventing new key strings cannot create new quotas. Failed
attempts are limited per client address.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import deque

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class SlidingWindow:
    """In memory, so limits are per process."""

    def __init__(self, window: float = 60.0, max_keys: int = 10_000):
        self.window, self.max_keys = window, max_keys
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str) -> deque:
        queue = self._hits.setdefault(key, deque())
        while queue and time.monotonic() - queue[0] > self.window:
            queue.popleft()
        if len(self._hits) > self.max_keys:
            self._hits = {k: q for k, q in self._hits.items()
                          if q and time.monotonic() - q[-1] <= self.window}
            self._hits.setdefault(key, queue)
        return queue

    def full(self, key: str, limit: int) -> bool:
        with self._lock:
            return len(self._recent(key)) >= limit

    def add(self, key: str) -> None:
        with self._lock:
            self._recent(key).append(time.monotonic())


def owner_of(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


DEMO_CORPUS = "demo-corpus"
_VISITOR = re.compile(r"^[A-Za-z0-9-]{16,64}$")


def corpus_of(owner: str) -> str:
    """Demo visitors have private chats but all read the same sample documents."""
    return DEMO_CORPUS if owner.startswith("demo-") else owner


def require_owner(request: Request, api_key: str | None = Security(api_key_header)) -> str:
    settings = request.app.state.settings
    requests, failures = request.app.state.requests, request.app.state.failures
    address = request.client.host if request.client else "unknown"
    too_many = HTTPException(429, "Too many requests. Try again in a minute.", headers={"Retry-After": "60"})

    visitor = request.headers.get("X-Visitor-Id", "")
    if settings.demo_mode and api_key is None and _VISITOR.match(visitor):
        # limited by address, because a visitor id can be changed at will
        if requests.full(f"demo:{address}", settings.rate_limit_per_minute):
            raise too_many
        requests.add(f"demo:{address}")
        return f"demo-{owner_of(visitor)}"

    if failures.full(address, settings.auth_failures_per_minute):
        raise too_many
    given = (api_key or "").encode()
    if not any(hmac.compare_digest(given, k.encode()) for k in settings.api_keys):
        failures.add(address)
        raise HTTPException(401, "A valid X-API-Key header is required.")

    owner = owner_of(api_key)
    if requests.full(owner, settings.rate_limit_per_minute):
        raise too_many
    requests.add(owner)
    return owner


def require_key(owner: str = Security(require_owner)) -> str:
    """For actions that change documents or spend quota: demo visitors may not."""
    if owner.startswith("demo-"):
        raise HTTPException(403, "Not available in the public demo.")
    return owner


def limit_demo_chats(request: Request, owner: str = Security(require_owner)) -> str:
    """Questions cost model quota: a tighter per-minute limit and a shared daily cap."""
    if owner.startswith("demo-"):
        settings, window = request.app.state.settings, request.app.state.demo_day
        minute, address = request.app.state.requests, request.client.host if request.client else "unknown"
        if minute.full(f"demo-chat:{address}", settings.demo_chats_per_minute):
            raise HTTPException(429, "Too many questions. Try again in a minute.", headers={"Retry-After": "60"})
        minute.add(f"demo-chat:{address}")
        if window.full("chats", settings.demo_chats_per_day):
            raise HTTPException(429, "The demo has reached its limit for today.")
        window.add("chats")
    return owner
