"""
SQLite database connection and schema management for Persistent Memory.

Uses Python's built-in `sqlite3` module with parameterized queries and
foreign-key enforcement enabled on every connection. Never stores API keys,
credentials, or raw uploaded datasets.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MEMORY_DB_PATH = Path("storage") / "memory" / "agent_memory.db"


class MemoryError(Exception):
    """Raised when a persistent memory operation fails safely."""


def get_memory_db_path(load_env_file: bool = True) -> Path:
    """
    Resolve the SQLite database path from `MEMORY_DB_PATH` or use the default.
    """
    if load_env_file:
        load_dotenv()
    raw_path = os.getenv("MEMORY_DB_PATH", "").strip()
    return Path(raw_path) if raw_path else DEFAULT_MEMORY_DB_PATH


def normalize_dataset_signature(dataset_signature: object) -> str:
    """
    Convert a dataset signature (e.g., `('sales.csv', 1234)`) to a stable string key.
    """
    if isinstance(dataset_signature, tuple):
        return "::".join(str(part) for part in dataset_signature)
    return str(dataset_signature)


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """
    Open a SQLite connection with `PRAGMA foreign_keys = ON` and safe cleanup.
    """
    path = Path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
    except sqlite3.Error as exc:
        raise MemoryError(f"Failed to open memory database: {exc}") from exc

    try:
        yield conn
        conn.commit()
    except MemoryError:
        conn.rollback()
        raise
    except sqlite3.Error as exc:
        conn.rollback()
        raise MemoryError(f"Database operation failed: {exc}") from exc
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    dataset_signature TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    tool_calls_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session_id
    ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS dataset_profiles (
    dataset_signature TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    context_summary TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS insights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    dataset_signature TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'assistant',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_insights_session_id
    ON insights(session_id);
"""


def init_db(db_path: str | Path) -> Path:
    """
    Create all persistent memory tables idempotently and return the DB path.
    """
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")
    return path
