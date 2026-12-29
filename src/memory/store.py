"""
SQLite CRUD repository (`MemoryStore`) for persistent agent memory.

Manages four tables:
- `sessions`: Unique UUID per conversation linked to dataset metadata.
- `messages`: Ordered chat turns with optional JSON-safe tool call traces.
- `dataset_profiles`: Cached JSON summaries (never raw uploaded datasets).
- `insights`: Saved key findings linked to a session for later PDF reporting.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.memory.database import (
    MemoryError,
    get_connection,
    get_memory_db_path,
    init_db,
    normalize_dataset_signature,
)
from src.tools.registry import to_json_safe


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """Local SQLite-backed persistent store for Data Analyst Agent."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_memory_db_path()
        init_db(self.db_path)

    # ── Sessions ──────────────────────────────────────────────────────────

    def create_session(
        self,
        dataset_name: str,
        dataset_signature: object,
        title: str | None = None,
    ) -> str:
        """
        Create a new conversation session with a unique UUID session_id.

        Never uses the dataset signature as the session ID.
        """
        if not dataset_name or not str(dataset_name).strip():
            raise ValueError("dataset_name must be a non-empty string.")

        session_id = uuid.uuid4().hex
        sig_key = normalize_dataset_signature(dataset_signature)
        clean_name = str(dataset_name).strip()
        clean_title = (title or "").strip() or f"Analysis: {clean_name}"
        now = _utc_now_iso()

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, dataset_name, dataset_signature, title, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, clean_name, sig_key, clean_title, now, now),
            )
        return session_id

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return a session record by ID, or None if not found."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT session_id, dataset_name, dataset_signature, title, created_at, updated_at
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_sessions(
        self,
        limit: int = 20,
        dataset_signature: object | None = None,
    ) -> list[dict[str, Any]]:
        """List saved sessions ordered by most recently updated first."""
        safe_limit = max(1, int(limit))
        with get_connection(self.db_path) as conn:
            if dataset_signature is not None:
                sig_key = normalize_dataset_signature(dataset_signature)
                rows = conn.execute(
                    """
                    SELECT session_id, dataset_name, dataset_signature, title, created_at, updated_at
                    FROM sessions
                    WHERE dataset_signature = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (sig_key, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, dataset_name, dataset_signature, title, created_at, updated_at
                    FROM sessions
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def update_session_title(self, session_id: str, title: str) -> bool:
        """Update the title of an existing session. Returns True if updated."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("title must be a non-empty string.")
        now = _utc_now_iso()
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                UPDATE sessions
                SET title = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (clean_title, now, session_id),
            )
        return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        """Delete a session (cascades to messages and insights)."""
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
        return cursor.rowcount > 0

    # ── Messages ──────────────────────────────────────────────────────────

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> int:
        """Persist a single validated message turn and return its row ID."""
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role '{role}'. Expected 'user' or 'assistant'.")
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Message content must not be empty.")

        tool_calls_json = (
            json.dumps(to_json_safe(tool_calls), ensure_ascii=False)
            if tool_calls
            else None
        )
        now = _utc_now_iso()

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, clean_content, tool_calls_json, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return int(cursor.lastrowid)

    def get_messages(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return messages for a session in chronological order.

        If `limit` is specified, returns the most recent `limit` messages
        in chronological order.
        """
        with get_connection(self.db_path) as conn:
            if limit is not None:
                safe_limit = max(0, int(limit))
                if safe_limit == 0:
                    return []
                rows = conn.execute(
                    """
                    SELECT id, session_id, role, content, tool_calls_json, created_at
                    FROM (
                        SELECT id, session_id, role, content, tool_calls_json, created_at
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (session_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, role, content, tool_calls_json, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "id": int(row["id"]),
                "session_id": row["session_id"],
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            if row["tool_calls_json"]:
                try:
                    item["tool_calls"] = json.loads(row["tool_calls_json"])
                except json.JSONDecodeError:
                    item["tool_calls"] = []
            results.append(item)
        return results

    def clear_session_messages(self, session_id: str) -> int:
        """Delete all messages belonging to a session. Returns deleted count."""
        now = _utc_now_iso()
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return cursor.rowcount

    # ── Dataset Profiles ──────────────────────────────────────────────────

    def save_dataset_profile(
        self,
        dataset_signature: object,
        dataset_name: str,
        profile: dict[str, Any],
        context_summary: str | None = None,
    ) -> None:
        """
        Insert or update a JSON-safe dataset profile summary.

        Does NOT store raw uploaded dataset rows.
        """
        sig_key = normalize_dataset_signature(dataset_signature)
        clean_name = str(dataset_name).strip()
        if not clean_name:
            raise ValueError("dataset_name must be a non-empty string.")

        try:
            profile_json = json.dumps(to_json_safe(profile), ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise MemoryError(f"Failed to serialize dataset profile: {exc}") from exc

        now = _utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO dataset_profiles (
                    dataset_signature, dataset_name, profile_json, context_summary, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(dataset_signature) DO UPDATE SET
                    dataset_name = excluded.dataset_name,
                    profile_json = excluded.profile_json,
                    context_summary = COALESCE(excluded.context_summary, dataset_profiles.context_summary),
                    updated_at = excluded.updated_at
                """,
                (sig_key, clean_name, profile_json, context_summary, now),
            )

    def get_dataset_profile(self, dataset_signature: object) -> dict[str, Any] | None:
        """Retrieve a saved dataset profile by signature, or None if missing."""
        sig_key = normalize_dataset_signature(dataset_signature)
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT dataset_signature, dataset_name, profile_json, context_summary, updated_at
                FROM dataset_profiles
                WHERE dataset_signature = ?
                """,
                (sig_key,),
            ).fetchone()

        if row is None:
            return None

        try:
            parsed_profile = json.loads(row["profile_json"])
        except json.JSONDecodeError:
            parsed_profile = {}

        return {
            "dataset_signature": row["dataset_signature"],
            "dataset_name": row["dataset_name"],
            "profile": parsed_profile,
            "context_summary": row["context_summary"],
            "updated_at": row["updated_at"],
        }

    # ── Insights ──────────────────────────────────────────────────────────

    def save_insight(
        self,
        session_id: str,
        dataset_signature: object,
        content: str,
        title: str = "",
        source: str = "assistant",
    ) -> int:
        """Save a curated insight linked to a session and dataset signature."""
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Insight content must not be empty.")
        sig_key = normalize_dataset_signature(dataset_signature)
        clean_title = (title or "").strip()
        clean_source = (source or "assistant").strip() or "assistant"
        now = _utc_now_iso()

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO insights (
                    session_id, dataset_signature, title, content, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, sig_key, clean_title, clean_content, clean_source, now),
            )
            return int(cursor.lastrowid)

    def list_insights(
        self,
        session_id: str | None = None,
        dataset_signature: object | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List saved insights optionally filtered by session and/or dataset."""
        safe_limit = max(1, int(limit))
        clauses: list[str] = []
        params: list[Any] = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if dataset_signature is not None:
            clauses.append("dataset_signature = ?")
            params.append(normalize_dataset_signature(dataset_signature))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)

        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT id, session_id, dataset_signature, title, content, source, created_at
                FROM insights
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

        return [dict(row) for row in rows]
