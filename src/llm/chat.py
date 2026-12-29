"""
Session-based conversation management for the AI Assistant.

Stores messages only in the active session dictionary (e.g., Streamlit's
`st.session_state`). Does NOT implement persistent database memory.
Automatically resets chat history when the uploaded dataset changes so stale
context from a previous file is never reused.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import pandas as pd

from src.llm.client import GeminiClient, LLMAPIError
from src.llm.context_builder import build_dataset_context
from src.llm.prompts import build_system_prompt

MAX_HISTORY_MESSAGES = 12

KEY_HISTORY = "ai_chat_history"
KEY_DATASET_SIG = "ai_chat_dataset_signature"
KEY_CACHED_CONTEXT = "ai_chat_dataset_context"


def init_chat_state(state: MutableMapping[str, Any]) -> None:
    """Ensure session chat keys exist."""
    if KEY_HISTORY not in state:
        state[KEY_HISTORY] = []
    if KEY_DATASET_SIG not in state:
        state[KEY_DATASET_SIG] = None
    if KEY_CACHED_CONTEXT not in state:
        state[KEY_CACHED_CONTEXT] = None


def clear_chat_history(state: MutableMapping[str, Any]) -> None:
    """Clear all conversation messages for the current session."""
    state[KEY_HISTORY] = []


def sync_dataset_context(
    state: MutableMapping[str, Any],
    dataset_signature: Any,
) -> bool:
    """
    Sync chat state with the active dataset signature.

    If the dataset changed (or was cleared), resets chat history and cached
    context so information from a previous dataset is never leaked into a new
    conversation.

    Returns:
        True if the history was reset due to a dataset change, False otherwise.
    """
    init_chat_state(state)
    previous_sig = state.get(KEY_DATASET_SIG)
    if previous_sig != dataset_signature:
        state[KEY_HISTORY] = []
        state[KEY_CACHED_CONTEXT] = None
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
) -> str:
    """
    Validate input, build bounded dataset context, call Gemini, and record turns.

    When `tool_registry` is provided, Gemini may call approved read-only
    analysis tools against `df` (bounded by `max_tool_calls`).

    Only records the user and assistant messages if the model call succeeds,
    preventing broken turns from polluting conversation history.
    """
    cleaned = (user_text or "").strip()
    if not cleaned:
        raise ValueError("Please enter a question before sending.")
    if df is None or not dataset_name:
        raise ValueError("Please upload a CSV or Excel dataset first.")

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

    append_message(state, "user", cleaned, max_messages=max_messages)
    append_message(
        state,
        "assistant",
        reply.strip(),
        max_messages=max_messages,
        tool_calls=tool_calls_trace or None,
    )
    return reply.strip()
