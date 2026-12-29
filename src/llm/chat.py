"""
Conversation management for the AI Assistant.

Maintains bounded in-session history (e.g., Streamlit's `st.session_state`)
with optional SQLite persistence via `MemoryStore`. Automatically resets chat
history and session ID when the uploaded dataset changes so stale context
from a previous file or session is never reused.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import pandas as pd

from src.llm.client import GeminiClient, LLMAPIError
from src.llm.context_builder import build_dataset_context
from src.llm.prompts import build_system_prompt
from src.memory.database import MemoryError, normalize_dataset_signature

MAX_HISTORY_MESSAGES = 12

KEY_HISTORY = "ai_chat_history"
KEY_DATASET_SIG = "ai_chat_dataset_signature"
KEY_CACHED_CONTEXT = "ai_chat_dataset_context"
KEY_SESSION_ID = "ai_chat_session_id"
KEY_SESSION_READ_ONLY = "ai_chat_read_only"
KEY_SESSION_DATASET_NAME = "ai_chat_session_dataset_name"
KEY_SESSION_DATASET_SIG = "ai_chat_session_dataset_sig"


def init_chat_state(state: MutableMapping[str, Any]) -> None:
    """Ensure session chat keys exist."""
    if KEY_HISTORY not in state:
        state[KEY_HISTORY] = []
    if KEY_DATASET_SIG not in state:
        state[KEY_DATASET_SIG] = None
    if KEY_CACHED_CONTEXT not in state:
        state[KEY_CACHED_CONTEXT] = None
    if KEY_SESSION_ID not in state:
        state[KEY_SESSION_ID] = None
    if KEY_SESSION_READ_ONLY not in state:
        state[KEY_SESSION_READ_ONLY] = False
    if KEY_SESSION_DATASET_NAME not in state:
        state[KEY_SESSION_DATASET_NAME] = None
    if KEY_SESSION_DATASET_SIG not in state:
        state[KEY_SESSION_DATASET_SIG] = None


def generate_session_title(
    dataset_name: str,
    first_user_message: str,
    max_length: int = 60,
) -> str:
    """Build a concise, readable session title from the dataset and first prompt."""
    clean_msg = " ".join((first_user_message or "").split())
    if not clean_msg:
        return f"Analysis: {dataset_name}"
    snippet = clean_msg if len(clean_msg) <= max_length else clean_msg[: max_length - 1].rstrip() + "…"
    return f"{dataset_name} — {snippet}"


def start_new_conversation(
    state: MutableMapping[str, Any],
    active_dataset_signature: Any = None,
) -> None:
    """
    Reset active in-memory chat state to start a fresh conversation.

    Never deletes any saved session or messages from SQLite.
    """
    init_chat_state(state)
    state[KEY_HISTORY] = []
    state[KEY_CACHED_CONTEXT] = None
    state[KEY_SESSION_ID] = None
    state[KEY_SESSION_READ_ONLY] = False
    state[KEY_SESSION_DATASET_NAME] = None
    state[KEY_SESSION_DATASET_SIG] = None
    state[KEY_DATASET_SIG] = active_dataset_signature


def load_session_into_state(
    state: MutableMapping[str, Any],
    memory_store: Any,
    session_id: str,
    active_dataset_signature: Any = None,
) -> dict[str, Any]:
    """
    Restore a saved SQLite session and its messages into session state.

    Replaces any currently loaded conversation so messages from different
    sessions are never mixed. If the uploaded dataset does not match the
    session's dataset, marks the session as read-only so its history can be
    viewed safely without risking cross-dataset context leakage.
    """
    session = memory_store.get_session(session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' was not found.")

    messages = memory_store.get_messages(session_id)
    restored_history: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {
            "role": msg["role"],
            "content": msg["content"],
        }
        if msg.get("tool_calls"):
            entry["tool_calls"] = list(msg["tool_calls"])
        restored_history.append(entry)

    session_sig = session["dataset_signature"]
    active_sig_norm = (
        normalize_dataset_signature(active_dataset_signature)
        if active_dataset_signature is not None
        else None
    )
    is_read_only = active_sig_norm != session_sig

    init_chat_state(state)
    state[KEY_HISTORY] = restored_history
    state[KEY_SESSION_ID] = session["session_id"]
    state[KEY_CACHED_CONTEXT] = None
    state[KEY_SESSION_DATASET_NAME] = session["dataset_name"]
    state[KEY_SESSION_DATASET_SIG] = session_sig
    state[KEY_SESSION_READ_ONLY] = is_read_only
    state[KEY_DATASET_SIG] = active_dataset_signature if not is_read_only else session_sig
    return session


def clear_chat_history(
    state: MutableMapping[str, Any],
    memory_store: Any | None = None,
) -> None:
    """Clear conversation messages for the current session (and DB if provided)."""
    init_chat_state(state)
    state[KEY_HISTORY] = []
    session_id = state.get(KEY_SESSION_ID)
    if memory_store is not None and session_id:
        try:
            memory_store.clear_session_messages(session_id)
        except MemoryError:
            pass


def sync_dataset_context(
    state: MutableMapping[str, Any],
    dataset_signature: Any,
) -> bool:
    """
    Sync chat state with the active dataset signature.

    If a past session is currently open in read-only mode:
    - Keeps it visible in read-only mode while the active dataset differs.
    - Unlocks it automatically if the user uploads the matching dataset.

    For an active (writable) conversation, switching datasets resets history,
    cached context, and active session ID so stale context never leaks.

    Returns:
        True if an active conversation was reset due to a dataset change.
    """
    init_chat_state(state)
    if state.get(KEY_SESSION_READ_ONLY):
        active_norm = (
            normalize_dataset_signature(dataset_signature)
            if dataset_signature is not None
            else None
        )
        if active_norm is not None and active_norm == state.get(KEY_SESSION_DATASET_SIG):
            state[KEY_SESSION_READ_ONLY] = False
            state[KEY_DATASET_SIG] = dataset_signature
            state[KEY_CACHED_CONTEXT] = None
        return False

    previous_sig = state.get(KEY_DATASET_SIG)
    if previous_sig != dataset_signature:
        state[KEY_HISTORY] = []
        state[KEY_CACHED_CONTEXT] = None
        state[KEY_SESSION_ID] = None
        state[KEY_SESSION_DATASET_NAME] = None
        state[KEY_SESSION_DATASET_SIG] = None
        state[KEY_DATASET_SIG] = dataset_signature
        return previous_sig is not None
    return False


def append_message(
    state: MutableMapping[str, Any],
    role: str,
    content: str,
    max_messages: int = MAX_HISTORY_MESSAGES,
    tool_calls: list[dict[str, Any]] | None = None,
) -> None:
    """Append a validated message (with optional tool trace) and keep history bounded."""
    init_chat_state(state)
    text = (content or "").strip()
    if not text:
        raise ValueError("Cannot append an empty message.")
    if role not in {"user", "assistant"}:
        raise ValueError(f"Unsupported chat role: '{role}'.")

    message: dict[str, Any] = {"role": role, "content": text}
    if role == "assistant" and tool_calls:
        message["tool_calls"] = list(tool_calls)

    history: list[dict[str, Any]] = list(state[KEY_HISTORY])
    history.append(message)
    if len(history) > max_messages:
        history = history[-max_messages:]
    state[KEY_HISTORY] = history


def get_recent_history(
    state: MutableMapping[str, Any],
    limit: int = MAX_HISTORY_MESSAGES,
) -> list[dict[str, str]]:
    """Return a copy of the most recent conversation messages."""
    init_chat_state(state)
    return list(state[KEY_HISTORY][-limit:])


def get_or_build_dataset_context(
    state: MutableMapping[str, Any],
    df: pd.DataFrame,
    dataset_name: str,
    dataset_signature: Any,
) -> str:
    """Return cached dataset context for the current dataset or build it once."""
    sync_dataset_context(state, dataset_signature)
    cached = state.get(KEY_CACHED_CONTEXT)
    if isinstance(cached, str) and cached:
        return cached

    context = build_dataset_context(df=df, dataset_name=dataset_name)
    state[KEY_CACHED_CONTEXT] = context
    return context


def _ensure_session_id(
    state: MutableMapping[str, Any],
    dataset_name: str,
    dataset_signature: Any,
    memory_store: Any | None,
    first_user_message: str = "",
) -> str | None:
    """Return the active persistent session_id, creating a unique one if needed."""
    if memory_store is None:
        return None
    session_id = state.get(KEY_SESSION_ID)
    if isinstance(session_id, str) and session_id:
        return session_id
    try:
        title = generate_session_title(dataset_name, first_user_message)
        new_id = memory_store.create_session(
            dataset_name=dataset_name,
            dataset_signature=dataset_signature,
            title=title,
        )
        state[KEY_SESSION_ID] = new_id
        state[KEY_SESSION_DATASET_NAME] = dataset_name
        state[KEY_SESSION_DATASET_SIG] = normalize_dataset_signature(dataset_signature)
        return new_id
    except MemoryError:
        return None


def send_user_message(
    state: MutableMapping[str, Any],
    user_text: str,
    df: pd.DataFrame | None,
    dataset_name: str | None,
    dataset_signature: Any,
    client: GeminiClient,
    max_messages: int = MAX_HISTORY_MESSAGES,
    tool_registry: Any | None = None,
    max_tool_calls: int = 5,
    memory_store: Any | None = None,
    dataset_profile: dict[str, Any] | None = None,
) -> str:
    """
    Validate input, build bounded dataset context, call Gemini, and record turns.

    When `tool_registry` is provided, Gemini may call approved read-only
    analysis tools against `df` (bounded by `max_tool_calls`).

    When `memory_store` is provided, persists the unique session, dataset
    profile summary (never raw rows), and conversation turns to SQLite.

    Only records the user and assistant messages if the model call succeeds,
    preventing broken turns from polluting conversation history.
    """
    cleaned = (user_text or "").strip()
    if not cleaned:
        raise ValueError("Please enter a question before sending.")
    if df is None or not dataset_name:
        raise ValueError("Please upload a CSV or Excel dataset first.")

    init_chat_state(state)
    if state.get(KEY_SESSION_READ_ONLY):
        expected = state.get(KEY_SESSION_DATASET_NAME) or "the matching dataset"
        raise ValueError(
            f"This conversation is read-only because it belongs to '{expected}'. "
            "Upload the matching dataset to continue, or start a New Conversation."
        )

    context = get_or_build_dataset_context(
        state=state,
        df=df,
        dataset_name=dataset_name,
        dataset_signature=dataset_signature,
    )
    system_prompt = build_system_prompt(context)

    prior_history = get_recent_history(state, limit=max(0, max_messages - 1))
    request_messages = [
        {"role": m["role"], "content": m["content"]} for m in prior_history
    ] + [{"role": "user", "content": cleaned}]

    tool_calls_trace: list[dict[str, Any]] = []
    if tool_registry is not None:
        run_result = client.generate_with_tools(
            system_prompt=system_prompt,
            messages=request_messages,
            tool_registry=tool_registry,
            df=df,
            max_tool_calls=max_tool_calls,
        )
        reply = run_result.text
        tool_calls_trace = run_result.tool_calls
    else:
        reply = client.generate_reply(
            system_prompt=system_prompt,
            messages=request_messages,
        )

    if not isinstance(reply, str) or not reply.strip():
        raise LLMAPIError("The model returned an empty response. Please try again.")

    final_reply = reply.strip()
    append_message(state, "user", cleaned, max_messages=max_messages)
    append_message(
        state,
        "assistant",
        final_reply,
        max_messages=max_messages,
        tool_calls=tool_calls_trace or None,
    )

    if memory_store is not None:
        session_id = _ensure_session_id(
            state=state,
            dataset_name=dataset_name,
            dataset_signature=dataset_signature,
            memory_store=memory_store,
            first_user_message=cleaned,
        )
        try:
            if dataset_profile is not None:
                memory_store.save_dataset_profile(
                    dataset_signature=dataset_signature,
                    dataset_name=dataset_name,
                    profile=dataset_profile,
                    context_summary=context,
                )
            if session_id:
                memory_store.add_message(session_id, "user", cleaned)
                memory_store.add_message(
                    session_id,
                    "assistant",
                    final_reply,
                    tool_calls=tool_calls_trace or None,
                )
        except MemoryError:
            pass

    return final_reply
