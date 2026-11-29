"""SQLite storage: documents, chunks with vectors, chats and two caches.

Every row that belongs to a user carries an `owner` (a hash of the API key),
and every query filters on it, so one key cannot see another key's data.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL, strategy TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE (owner, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    owner TEXT NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
    section TEXT, page INTEGER, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_owner ON chunks(owner);
CREATE TABLE IF NOT EXISTS corpus (owner TEXT PRIMARY KEY, version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS embedding_cache (key TEXT PRIMARY KEY, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS answer_cache (
    key TEXT PRIMARY KEY, owner TEXT NOT NULL, payload TEXT NOT NULL, created_at REAL NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:  # commit on success, roll back on error
                yield conn
        finally:
            conn.close()

    # ── documents ────────────────────────────────────────────────────────
    def _bump(self, conn, owner: str) -> None:
        conn.execute("INSERT INTO corpus (owner, version) VALUES (?, 1) "
                     "ON CONFLICT(owner) DO UPDATE SET version = version + 1", (owner,))
        conn.execute("DELETE FROM answer_cache WHERE owner = ?", (owner,))

    def corpus_version(self, owner: str) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT version FROM corpus WHERE owner = ?", (owner,)).fetchone()
        return row["version"] if row else 0

    def find_document(self, owner: str, sha256: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE owner = ? AND sha256 = ?",
                               (owner, sha256)).fetchone()
        return dict(row) if row else None

    def add_document(self, owner: str, name: str, sha256: str, strategy: str, chunks: list[dict]) -> str:
        doc_id = str(uuid.uuid4())
        with self.connect() as conn:
            conn.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (doc_id, owner, name, sha256, len(chunks), strategy, _now()))
            conn.executemany(
                "INSERT INTO chunks (document_id, owner, ordinal, text, section, page, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(doc_id, owner, i, c["text"], c.get("section"), c.get("page"), c["vector"])
                 for i, c in enumerate(chunks)],
            )
            self._bump(conn, owner)
        return doc_id

    def list_documents(self, owner: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT id, name, chunk_count, strategy, created_at FROM documents "
                                "WHERE owner = ? ORDER BY created_at, name", (owner,)).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, owner: str, doc_id: str) -> bool:
        with self.connect() as conn:
            deleted = conn.execute("DELETE FROM documents WHERE id = ? AND owner = ?",
                                   (doc_id, owner)).rowcount
            if deleted:
                self._bump(conn, owner)
        return bool(deleted)

    def load_chunks(self, owner: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT c.id, c.document_id, c.ordinal, c.text, c.section, c.page, c.vector, d.name AS source "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE c.owner = ? ORDER BY c.id", (owner,)).fetchall()
        return [dict(r) for r in rows]

    # ── chat history ─────────────────────────────────────────────────────
    def session_owner(self, session_id: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT owner FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row["owner"] if row else None

    def create_session(self, owner: str, session_id: str | None = None, title: str = "New chat") -> str:
        session_id = session_id or str(uuid.uuid4())
        now = _now()
        with self.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?, ?)",
                         (session_id, owner, title, now, now))
        return session_id

    def list_sessions(self, owner: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT s.id AS session_id, s.title, s.created_at, s.updated_at, COUNT(m.id) AS message_count "
                "FROM sessions s LEFT JOIN messages m ON m.session_id = s.id "
                "WHERE s.owner = ? GROUP BY s.id ORDER BY s.updated_at DESC, s.rowid DESC", (owner,)).fetchall()
        return [dict(r) for r in rows]

    def get_history(self, owner: str, session_id: str, turns: int = 50) -> list[dict]:
        """The latest `turns` question/answer pairs, oldest first."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT m.role, m.content, m.meta, m.created_at FROM messages m "
                "JOIN sessions s ON s.id = m.session_id WHERE s.id = ? AND s.owner = ? "
                "ORDER BY m.id DESC LIMIT ?", (session_id, owner, turns * 2)).fetchall()
        return [{"role": r["role"], "content": r["content"], "meta": json.loads(r["meta"]),
                 "created_at": r["created_at"]} for r in reversed(rows)]

    def add_turn(self, owner: str, session_id: str, question: str, answer: str, meta: dict) -> None:
        self.create_session(owner, session_id)
        if self.session_owner(session_id) != owner:  # claimed by another key meanwhile
            raise PermissionError("session belongs to another owner")
        now = _now()
        title = " ".join(question.split())[:60]
        with self.connect() as conn:
            conn.executemany(
                "INSERT INTO messages (session_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                [(session_id, "user", question, "{}", now),
                 (session_id, "assistant", answer, json.dumps(meta), now)])
            conn.execute("UPDATE sessions SET updated_at = ?, "
                         "title = CASE WHEN title = 'New chat' THEN ? ELSE title END "
                         "WHERE id = ? AND owner = ?", (now, title, session_id, owner))

    def delete_session(self, owner: str, session_id: str) -> bool:
        with self.connect() as conn:
            return bool(conn.execute("DELETE FROM sessions WHERE id = ? AND owner = ?",
                                     (session_id, owner)).rowcount)

    # ── caches ───────────────────────────────────────────────────────────
    def get_embeddings(self, keys: list[str]) -> dict[str, bytes]:
        found: dict[str, bytes] = {}
        with self.connect() as conn:
            for start in range(0, len(keys), 500):
                batch = keys[start:start + 500]
                marks = ",".join("?" * len(batch))
                for row in conn.execute(f"SELECT key, vector FROM embedding_cache WHERE key IN ({marks})", batch):
                    found[row["key"]] = row["vector"]
        return found

    def put_embeddings(self, items: list[tuple[str, bytes]]) -> None:
        with self.connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO embedding_cache VALUES (?, ?)", items)

    def get_answer(self, key: str, ttl: int) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT payload, created_at FROM answer_cache WHERE key = ?", (key,)).fetchone()
        if not row or time.time() - row["created_at"] > ttl:
            return None
        return json.loads(row["payload"])

    def put_answer(self, key: str, owner: str, payload: dict) -> None:
        with self.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO answer_cache VALUES (?, ?, ?, ?)",
                         (key, owner, json.dumps(payload), time.time()))
