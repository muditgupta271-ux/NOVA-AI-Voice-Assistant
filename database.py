"""SQLite persistence layer for NOVA – AI Voice Assistant."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

DEFAULT_DB_PATH = "nova_assistant.db"


def resolve_db_path(db_path: str | None = None) -> str:
    """Return the configured SQLite database file path."""
    if db_path:
        return db_path
    return os.getenv("NOVA_DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_connection(db_path: str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row mapping and automatic cleanup."""
    resolved_path = resolve_db_path(db_path)
    parent_dir = os.path.dirname(os.path.abspath(resolved_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(resolved_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> None:
    """Create database tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL DEFAULT 'default',
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                intent TEXT NOT NULL DEFAULT 'chat',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_session_id
            ON messages (session_id, id)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS assistant_state (
                session_id TEXT PRIMARY KEY,
                pending_action TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite message row into a JSON-serializable dictionary."""
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except json.JSONDecodeError:
        metadata = {}

    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "role": row["role"],
        "content": row["content"],
        "intent": row["intent"],
        "metadata": metadata,
        "created_at": row["created_at"],
    }


def save_message(
    role: str,
    content: str,
    intent: str = "chat",
    metadata: dict[str, Any] | None = None,
    session_id: str = "default",
    db_path: str | None = None,
) -> dict[str, Any]:
    """Persist a user or assistant message and return the saved record."""
    if role not in ("user", "assistant"):
        raise ValueError(f"Unsupported role: {role}")

    created_at = _utc_now_iso()
    metadata_json = json.dumps(metadata or {})

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (session_id, role, content, intent, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, intent, metadata_json, created_at),
        )
        row_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (row_id,)).fetchone()
        return _row_to_message(row)


def get_history(
    session_id: str = "default",
    limit: int = 100,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Return saved chat messages for a session in chronological order."""
    safe_limit = max(1, min(int(limit), 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM (
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (session_id, safe_limit),
        ).fetchall()
    return [_row_to_message(row) for row in rows]


def get_recent_context(
    session_id: str = "default",
    limit: int = 12,
    db_path: str | None = None,
) -> list[dict[str, str]]:
    """Return recent conversation turns formatted for Gemini context."""
    messages = get_history(session_id=session_id, limit=limit, db_path=db_path)
    return [{"role": msg["role"], "content": msg["content"]} for msg in messages]


def clear_history(
    session_id: str | None = "default",
    db_path: str | None = None,
) -> int:
    """Delete chat history and clear pending state; return deleted row count."""
    with get_connection(db_path) as conn:
        if session_id is None:
            cursor = conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM assistant_state")
        else:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            conn.execute(
                "DELETE FROM assistant_state WHERE session_id = ?", (session_id,)
            )
        return int(cursor.rowcount)


def get_pending_action(
    session_id: str = "default",
    db_path: str | None = None,
) -> str | None:
    """Return the pending multi-turn action for the session, if any."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT pending_action FROM assistant_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return row["pending_action"] if row else None


def set_pending_action(
    action: str | None,
    session_id: str = "default",
    db_path: str | None = None,
) -> None:
    """Set or clear the pending multi-turn action for the session."""
    updated_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO assistant_state (session_id, pending_action, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                pending_action = excluded.pending_action,
                updated_at = excluded.updated_at
            """,
            (session_id, action, updated_at),
        )
