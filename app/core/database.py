"""
app/core/database.py
────────────────────
Async SQLite database layer using aiosqlite.

Key design decisions
────────────────────
• Three tables: audit_log, short_term_memory, long_term_memory.
• Append-only audit_log is enforced by a BEFORE UPDATE / BEFORE DELETE trigger
  at the database engine level — no Python wrapper can bypass this.
• LTM stores a plain JSON-serialised embedding list instead of a binary blob so
  the file stays dependency-free (no pgvector, no numpy required).
• All public helpers are async so they compose cleanly with FastAPI's async routes.
"""

import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import aiosqlite

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# ── DDL ───────────────────────────────────────────────────────────────────────

_CREATE_AUDIT_LOG = """
CREATE TABLE IF NOT EXISTS audit_log (
    id                  TEXT PRIMARY KEY,
    timestamp           TEXT NOT NULL,
    user_id             TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    raw_input           TEXT NOT NULL,
    allocated_agent     TEXT NOT NULL,
    router_confidence   REAL NOT NULL,
    agent_response      TEXT NOT NULL,
    execution_duration_ms INTEGER NOT NULL
);
"""

# SQLite triggers enforce append-only semantics at the engine level.
# Even if a bug in Python tries to UPDATE or DELETE an audit row the DB refuses.
_AUDIT_BLOCK_UPDATE = """
CREATE TRIGGER IF NOT EXISTS trg_audit_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
END;
"""

_AUDIT_BLOCK_DELETE = """
CREATE TRIGGER IF NOT EXISTS trg_audit_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
END;
"""

_CREATE_STM = """
CREATE TABLE IF NOT EXISTS short_term_memory (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    timestamp   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stm_session ON short_term_memory(session_id, timestamp);
"""

_CREATE_LTM = """
CREATE TABLE IF NOT EXISTS long_term_memory (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    fact              TEXT NOT NULL,
    embedding         TEXT,          -- JSON-serialised list[float] | NULL
    significance_score INTEGER NOT NULL CHECK(significance_score BETWEEN 1 AND 10),
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ltm_user ON long_term_memory(user_id);
"""

# ── Connection helper ─────────────────────────────────────────────────────────


@asynccontextmanager
async def get_db():
    """Yield an aiosqlite connection with WAL mode and foreign keys enabled."""
    settings = get_settings()
    async with aiosqlite.connect(settings.sqlite_db_path) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        yield conn


# ── Initialisation ────────────────────────────────────────────────────────────


async def init_db() -> None:
    """Create all tables and triggers.  Safe to call multiple times."""
    async with get_db() as conn:
        await conn.executescript(
            _CREATE_AUDIT_LOG
            + _AUDIT_BLOCK_UPDATE
            + _AUDIT_BLOCK_DELETE
            + _CREATE_STM
            + _CREATE_LTM
        )
        await conn.commit()
    logger.info("Database initialised at %s", get_settings().sqlite_db_path)


# ── Audit log (append-only) ───────────────────────────────────────────────────


async def create_audit_entry(
    *,
    user_id: str,
    session_id: str,
    raw_input: str,
    allocated_agent: str,
    router_confidence: float,
    agent_response: str,
    execution_duration_ms: int,
) -> str:
    """Insert one immutable audit record.  Returns the new row ID."""
    row_id = str(uuid4())
    async with get_db() as conn:
        await conn.execute(
            """
            INSERT INTO audit_log
                (id, timestamp, user_id, session_id, raw_input,
                 allocated_agent, router_confidence, agent_response,
                 execution_duration_ms)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                row_id,
                datetime.now(timezone.utc).isoformat(),
                user_id,
                session_id,
                raw_input,
                allocated_agent,
                router_confidence,
                agent_response,
                execution_duration_ms,
            ),
        )
        await conn.commit()
    return row_id


async def list_audit_entries(
    *, limit: int = 50, offset: int = 0, user_id: str | None = None
) -> list[dict[str, Any]]:
    """Return paginated audit records, newest first."""
    async with get_db() as conn:
        if user_id:
            cursor = await conn.execute(
                "SELECT * FROM audit_log WHERE user_id=? ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (user_id, limit, offset),
            )
        else:
            cursor = await conn.execute(
                "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        rows = await cursor.fetchall()
    return [dict(r) for r in rows]


# ── Short-term memory ─────────────────────────────────────────────────────────


async def append_stm_message(
    *, session_id: str, role: str, content: str
) -> None:
    """Append a single turn to the session's short-term memory."""
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO short_term_memory (id,session_id,role,content,timestamp) VALUES (?,?,?,?,?)",
            (
                str(uuid4()),
                session_id,
                role,
                content,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        await conn.commit()


async def get_stm_history(
    *, session_id: str, limit: int = 5
) -> list[dict[str, Any]]:
    """Return the *limit* most recent turns for a session (oldest first)."""
    async with get_db() as conn:
        cursor = await conn.execute(
            """
            SELECT role, content, timestamp FROM short_term_memory
            WHERE session_id = ?
            ORDER BY timestamp DESC LIMIT ?
            """,
            (session_id, limit),
        )
        rows = await cursor.fetchall()
    # Reverse so chronological order for the prompt builder
    return [dict(r) for r in reversed(rows)]


async def get_stm_for_session(session_id: str) -> list[dict[str, Any]]:
    """Return full STM thread for a given session (for the GET endpoint)."""
    async with get_db() as conn:
        cursor = await conn.execute(
            "SELECT * FROM short_term_memory WHERE session_id=? ORDER BY timestamp ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
    return [dict(r) for r in rows]


# ── Long-term memory ──────────────────────────────────────────────────────────


async def insert_ltm_fact(
    *,
    user_id: str,
    fact: str,
    significance_score: int,
    embedding: list[float] | None = None,
) -> str:
    """Persist a long-term fact with optional embedding.  Returns row ID."""
    row_id = str(uuid4())
    embedding_json = json.dumps(embedding) if embedding else None
    async with get_db() as conn:
        await conn.execute(
            """
            INSERT INTO long_term_memory
                (id, user_id, fact, embedding, significance_score, created_at)
            VALUES (?,?,?,?,?,?)
            """,
            (
                row_id,
                user_id,
                fact,
                embedding_json,
                max(1, min(10, significance_score)),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        await conn.commit()
    return row_id


async def get_ltm_facts(
    *, user_id: str, query: str | None = None, top_k: int = 5
) -> list[dict[str, Any]]:
    """
    Retrieve long-term facts for a user.

    Without embeddings we fall back to keyword overlap scoring — good enough
    for a demo and avoids the numpy/OpenAI embedding call in every request.
    Facts are ranked by (keyword_overlap * significance_score), descending.
    """
    async with get_db() as conn:
        cursor = await conn.execute(
            "SELECT * FROM long_term_memory WHERE user_id=? ORDER BY significance_score DESC",
            (user_id,),
        )
        rows = await cursor.fetchall()

    facts = [dict(r) for r in rows]

    if query and facts:
        query_words = set(query.lower().split())

        def _score(fact_row: dict) -> float:
            fact_words = set(fact_row["fact"].lower().split())
            overlap = len(query_words & fact_words)
            return overlap * fact_row["significance_score"]

        facts.sort(key=_score, reverse=True)

    return facts[:top_k]


async def check_db_connection() -> bool:
    """Health-check helper — returns True if the DB is reachable."""
    try:
        async with get_db() as conn:
            await conn.execute("SELECT 1")
        return True
    except Exception:
        return False
