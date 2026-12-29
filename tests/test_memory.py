"""
Unit and integration tests for SQLite Persistent Memory (`src/memory`).

Uses pytest's `tmp_path` fixture for isolated temporary databases so the real
project database under `storage/memory/` is never created or modified.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.llm.chat import (
    KEY_SESSION_ID,
    MAX_HISTORY_MESSAGES,
    clear_chat_history,
    send_user_message,
)
from src.llm.client import GeminiClient, LLMConfig
from src.memory import MemoryError, MemoryStore, init_db, normalize_dataset_signature


def _make_mock_client(reply_text: str = "Mocked reply.") -> tuple[GeminiClient, MagicMock]:
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.return_value = SimpleNamespace(
        text=reply_text,
        function_calls=None,
        candidates=[],
    )
    client = GeminiClient(
        config=LLMConfig(api_key="fake-test-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
    )
    return client, mock_sdk


def test_schema_initialization_idempotent_and_foreign_keys_enabled(tmp_path):
    db_path = tmp_path / "memory.db"
    init_db(db_path)
    init_db(db_path)  # idempotent second call

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    finally:
        conn.close()

    assert {"sessions", "messages", "dataset_profiles", "insights"}.issubset(tables)

    store = MemoryStore(db_path)
    # Inserting a message with a non-existent session_id must fail due to FK enforcement
    with pytest.raises(MemoryError):
        store.add_message("nonexistent-session-id", "user", "orphan message")


def test_persistence_across_separate_memory_store_instances(tmp_path):
    db_path = tmp_path / "persist.db"
    sig = ("sales.csv", 1234)

    store1 = MemoryStore(db_path)
    sid = store1.create_session("sales.csv", sig, title="Sales Run")
    store1.add_message(sid, "user", "How many rows?")
    store1.add_message(
        sid,
        "assistant",
        "There are 100 rows.",
        tool_calls=[{"name": "get_descriptive_statistics", "args": {}, "status": "ok"}],
    )
    store1.save_dataset_profile(sig, "sales.csv", {"num_rows": 100}, context_summary="Rows: 100")
    store1.save_insight(sid, sig, "Revenue peaks in Q4.", title="Seasonality")

    # Simulate app restart with a brand-new MemoryStore pointing at the same file
    store2 = MemoryStore(db_path)
    session = store2.get_session(sid)
    assert session is not None
    assert session["title"] == "Sales Run"

    msgs = store2.get_messages(sid)
    assert len(msgs) == 2
    assert msgs[1]["tool_calls"][0]["name"] == "get_descriptive_statistics"

    prof = store2.get_dataset_profile(sig)
    assert prof is not None
    assert prof["profile"]["num_rows"] == 100
    assert prof["context_summary"] == "Rows: 100"

    insights = store2.list_insights(session_id=sid)
    assert len(insights) == 1
    assert insights[0]["content"] == "Revenue peaks in Q4."


def test_session_unique_ids_listing_title_update_and_cascade_delete(tmp_path):
    store = MemoryStore(tmp_path / "sessions.db")
    sig = ("data.csv", 500)

    s1 = store.create_session("data.csv", sig, title="First")
    s2 = store.create_session("data.csv", sig, title="Second")
    assert s1 != s2
    assert s1 != normalize_dataset_signature(sig)
    assert s2 != normalize_dataset_signature(sig)

    assert store.update_session_title(s1, "Updated First") is True
    assert store.get_session(s1)["title"] == "Updated First"

    listed = store.list_sessions(dataset_signature=sig)
    assert len(listed) == 2
    assert listed[0]["session_id"] == s1  # most recently updated

    store.add_message(s1, "user", "Hello")
    store.save_insight(s1, sig, "Key finding")

    assert store.delete_session(s1) is True
    assert store.get_session(s1) is None
    assert store.get_messages(s1) == []
    assert store.list_insights(session_id=s1) == []


def test_messages_tool_calls_limit_clear_and_validation(tmp_path):
    store = MemoryStore(tmp_path / "msgs.db")
    sid = store.create_session("demo.csv", ("demo.csv", 42))

    with pytest.raises(ValueError):
        store.add_message(sid, "system", "Invalid role")
    with pytest.raises(ValueError):
        store.add_message(sid, "user", "   ")

    for i in range(6):
        store.add_message(
            sid,
            "user" if i % 2 == 0 else "assistant",
            f"Msg {i}",
            tool_calls=[{"name": "detect_outliers", "args": {"column": "x"}, "status": "ok"}]
            if i % 2 == 1
            else None,
        )

    recent = store.get_messages(sid, limit=3)
    assert [m["content"] for m in recent] == ["Msg 3", "Msg 4", "Msg 5"]
    assert recent[0]["tool_calls"][0]["name"] == "detect_outliers"

    deleted = store.clear_session_messages(sid)
    assert deleted == 6
    assert store.get_messages(sid) == []


def test_dataset_profile_json_safe_serialization(tmp_path):
    store = MemoryStore(tmp_path / "profiles.db")
    sig = ("complex.csv", 999)
    summary_df = pd.DataFrame({"Column": ["a"], "Missing (%)": [np.nan]})

    store.save_dataset_profile(
        sig,
        "complex.csv",
        {
            "num_rows": np.int64(10),
            "completeness_pct": np.float64(95.5),
            "nan_value": float("nan"),
            "missing_summary": summary_df,
        },
    )

    loaded = store.get_dataset_profile(sig)
    assert loaded is not None
    assert loaded["profile"]["num_rows"] == 10
    assert loaded["profile"]["completeness_pct"] == 95.5
    assert loaded["profile"]["nan_value"] is None
    assert loaded["profile"]["missing_summary"][0]["Missing (%)"] is None


def test_insights_filtering(tmp_path):
    store = MemoryStore(tmp_path / "insights.db")
    sig_a = ("a.csv", 10)
    sig_b = ("b.csv", 20)
    sa = store.create_session("a.csv", sig_a)
    sb = store.create_session("b.csv", sig_b)

    store.save_insight(sa, sig_a, "Insight A1", title="A1")
    store.save_insight(sb, sig_b, "Insight B1", title="B1", source="manual")

    assert len(store.list_insights(session_id=sa)) == 1
    assert store.list_insights(dataset_signature=sig_b)[0]["source"] == "manual"
    assert len(store.list_insights()) == 2

    with pytest.raises(ValueError):
        store.save_insight(sa, sig_a, "   ")


def test_chat_integration_dataset_switching_isolation_and_context_limit(tmp_path):
    db_path = tmp_path / "chat_integration.db"
    store = MemoryStore(db_path)
    state: dict = {}
    client, mock_sdk = _make_mock_client("First dataset answer.")

    df1 = pd.DataFrame({"sales": [10, 20, 30]})
    df2 = pd.DataFrame({"cost": [5, 15, 25]})

    send_user_message(
        state=state,
        user_text="What is sales?",
        df=df1,
        dataset_name="sales.csv",
        dataset_signature=("sales.csv", 100),
        client=client,
        memory_store=store,
        dataset_profile={"num_rows": 3, "num_cols": 1},
    )
    session_1 = state[KEY_SESSION_ID]
    assert session_1 is not None
    assert len(store.get_messages(session_1)) == 2
    assert store.get_dataset_profile(("sales.csv", 100)) is not None

    # Switch to a different dataset -> must create a NEW session and NOT leak old messages
    client2, mock_sdk2 = _make_mock_client("Second dataset answer.")
    send_user_message(
        state=state,
        user_text="Analyze cost.",
        df=df2,
        dataset_name="cost.csv",
        dataset_signature=("cost.csv", 200),
        client=client2,
        memory_store=store,
        dataset_profile={"num_rows": 3, "num_cols": 1},
    )
    session_2 = state[KEY_SESSION_ID]
    assert session_2 is not None
    assert session_2 != session_1

    sent_contents = mock_sdk2.models.generate_content.call_args.kwargs["contents"]
    assert len(sent_contents) == 1
    assert "sales" not in sent_contents[0]["parts"][0]["text"].lower()

    # Clear conversation clears both session state and DB messages for session_2 only
    clear_chat_history(state, memory_store=store)
    assert store.get_messages(session_2) == []
    assert len(store.get_messages(session_1)) == 2

    # Ensure 12-message context limit still holds
    for i in range(MAX_HISTORY_MESSAGES):
        send_user_message(
            state=state,
            user_text=f"Turn {i}",
            df=df2,
            dataset_name="cost.csv",
            dataset_signature=("cost.csv", 200),
            client=client2,
            memory_store=store,
        )
    last_contents = mock_sdk2.models.generate_content.call_args.kwargs["contents"]
    assert len(last_contents) == MAX_HISTORY_MESSAGES


def test_chat_handles_database_error_safely_without_exposing_secrets(tmp_path):
    state: dict = {}
    client, _ = _make_mock_client("Safe reply despite DB failure.")
    broken_store = MagicMock()
    broken_store.create_session.side_effect = MemoryError("Database unavailable")
    broken_store.save_dataset_profile.side_effect = MemoryError("Write failed")
    broken_store.add_message.side_effect = MemoryError("Insert failed")

    reply = send_user_message(
        state=state,
        user_text="Hello?",
        df=pd.DataFrame({"x": [1, 2, 3]}),
        dataset_name="tiny.csv",
        dataset_signature=("tiny.csv", 12),
        client=client,
        memory_store=broken_store,
    )
    assert reply == "Safe reply despite DB failure."
    assert "fake-test-key" not in reply
