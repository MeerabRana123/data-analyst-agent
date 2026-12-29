"""
Tests for Phase 6B: Conversation Retrieval and Session Management.

Uses temporary SQLite databases (`tmp_path`) and mocked Gemini clients so no
real API calls or project database writes occur.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.llm.chat import (
    KEY_HISTORY,
    KEY_SESSION_ID,
    KEY_SESSION_READ_ONLY,
    MAX_HISTORY_MESSAGES,
    generate_session_title,
    load_session_into_state,
    send_user_message,
    start_new_conversation,
    sync_dataset_context,
)
from src.llm.client import GeminiClient, LLMConfig
from src.memory import MemoryStore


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


def test_generate_session_title_is_clear_and_bounded():
    short = generate_session_title("sales.csv", "Which columns have missing values?")
    assert short == "sales.csv — Which columns have missing values?"

    long_msg = "Please analyze " + ("revenue " * 20)
    truncated = generate_session_title("sales.csv", long_msg, max_length=40)
    assert truncated.startswith("sales.csv — ")
    assert truncated.endswith("…")

    assert generate_session_title("sales.csv", "   ") == "Analysis: sales.csv"


def test_list_and_restore_previous_session_without_gemini(tmp_path):
    store = MemoryStore(tmp_path / "sessions.db")
    sig = ("sales.csv", 100)
    sid = store.create_session("sales.csv", sig, title="sales.csv — Missing values?")
    store.add_message(sid, "user", "Check missing values")
    store.add_message(
        sid,
        "assistant",
        "No missing values found.",
        tool_calls=[{"name": "get_missing_values_analysis", "args": {}, "status": "ok"}],
    )

    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["title"] == "sales.csv — Missing values?"

    state: dict = {}
    restored = load_session_into_state(
        state=state,
        memory_store=store,
        session_id=sid,
        active_dataset_signature=sig,
    )
    assert restored["session_id"] == sid
    assert state[KEY_SESSION_ID] == sid
    assert state[KEY_SESSION_READ_ONLY] is False
    assert len(state[KEY_HISTORY]) == 2
    assert state[KEY_HISTORY][1]["tool_calls"][0]["name"] == "get_missing_values_analysis"

    with pytest.raises(ValueError):
        load_session_into_state(state, store, "missing-id", active_dataset_signature=sig)


def test_switch_between_two_sessions_same_dataset_without_mixing(tmp_path):
    store = MemoryStore(tmp_path / "same_ds.db")
    sig = ("sales.csv", 200)
    df = pd.DataFrame({"sales": [10, 20, 30]})
    state: dict = {}

    client1, _ = _make_mock_client("Reply A")
    send_user_message(state, "Question A", df, "sales.csv", sig, client1, memory_store=store)
    sid_a = state[KEY_SESSION_ID]

    # Start a new conversation without deleting session A
    start_new_conversation(state, active_dataset_signature=sig)
    assert state[KEY_SESSION_ID] is None
    assert state[KEY_HISTORY] == []
    assert store.get_session(sid_a) is not None

    client2, mock_sdk2 = _make_mock_client("Reply B")
    send_user_message(state, "Question B", df, "sales.csv", sig, client2, memory_store=store)
    sid_b = state[KEY_SESSION_ID]

    assert sid_b != sid_a
    # Session A's messages must NOT appear in session B's Gemini request
    contents_b = mock_sdk2.models.generate_content.call_args.kwargs["contents"]
    assert len(contents_b) == 1
    assert contents_b[0]["parts"][0]["text"] == "Question B"

    # Switching back to session A replaces history cleanly with only A's messages
    load_session_into_state(state, store, sid_a, active_dataset_signature=sig)
    assert [m["content"] for m in state[KEY_HISTORY]] == ["Question A", "Reply A"]

    # Switching back to session B replaces history cleanly with only B's messages
    load_session_into_state(state, store, sid_b, active_dataset_signature=sig)
    assert [m["content"] for m in state[KEY_HISTORY]] == ["Question B", "Reply B"]


def test_different_dataset_session_is_read_only_and_blocks_gemini(tmp_path):
    store = MemoryStore(tmp_path / "diff_ds.db")
    sig_sales = ("sales.csv", 100)
    sig_hr = ("hr.csv", 200)
    df_hr = pd.DataFrame({"salary": [50000, 60000]})

    sid_sales = store.create_session("sales.csv", sig_sales, title="sales.csv — Revenue")
    store.add_message(sid_sales, "user", "What is revenue?")
    store.add_message(sid_sales, "assistant", "Revenue averages 300.")

    state: dict = {}
    load_session_into_state(state, store, sid_sales, active_dataset_signature=sig_hr)
    assert state[KEY_SESSION_READ_ONLY] is True
    assert len(state[KEY_HISTORY]) == 2

    # Syncing with a still-mismatched dataset preserves the read-only view
    assert sync_dataset_context(state, sig_hr) is False
    assert state[KEY_SESSION_READ_ONLY] is True
    assert len(state[KEY_HISTORY]) == 2

    # Attempting to send a message while read-only raises ValueError & never calls Gemini
    client, mock_sdk = _make_mock_client("Should not be called")
    with pytest.raises(ValueError, match="read-only"):
        send_user_message(state, "Tell me about salary", df_hr, "hr.csv", sig_hr, client, memory_store=store)
    mock_sdk.models.generate_content.assert_not_called()

    # Uploading the matching dataset automatically unlocks the session
    sync_dataset_context(state, sig_sales)
    assert state[KEY_SESSION_READ_ONLY] is False
    assert state[KEY_SESSION_ID] == sid_sales


def test_restored_long_session_respects_12_message_gemini_limit(tmp_path):
    store = MemoryStore(tmp_path / "long_session.db")
    sig = ("big.csv", 500)
    df = pd.DataFrame({"x": [1, 2, 3]})

    sid = store.create_session("big.csv", sig, title="Long chat")
    for i in range(18):
        role = "user" if i % 2 == 0 else "assistant"
        store.add_message(sid, role, f"Turn {i}")

    state: dict = {}
    load_session_into_state(state, store, sid, active_dataset_signature=sig)
    # Full history restored for viewing
    assert len(state[KEY_HISTORY]) == 18

    client, mock_sdk = _make_mock_client("Final reply")
    send_user_message(state, "Latest question", df, "big.csv", sig, client, memory_store=store)
    sent_contents = mock_sdk.models.generate_content.call_args.kwargs["contents"]
    assert len(sent_contents) == MAX_HISTORY_MESSAGES
    assert sent_contents[-1]["parts"][0]["text"] == "Latest question"
