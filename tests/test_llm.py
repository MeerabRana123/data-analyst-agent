"""
Unit tests for Phase 4 LLM Integration (`src/llm`).

All external Gemini API calls are mocked — no real API key or network quota
is required to run these tests.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.llm.chat import (
    MAX_HISTORY_MESSAGES,
    append_message,
    clear_chat_history,
    get_recent_history,
    init_chat_state,
    send_user_message,
    sync_dataset_context,
)
from src.llm.client import (
    DEFAULT_GEMINI_MODEL,
    GeminiClient,
    LLMAPIError,
    LLMConfig,
    LLMConfigurationError,
    get_llm_config,
    is_gemini_configured,
    sanitize_error_message,
)
from src.llm.context_builder import build_dataset_context
from src.llm.prompts import build_system_prompt


def _make_mock_sdk(response_text: str | None = "Mocked Gemini answer.", side_effect=None):
    """Build a minimal fake `google.genai.Client` object for unit testing."""
    sdk = MagicMock()
    if side_effect is not None:
        sdk.models.generate_content.side_effect = side_effect
    else:
        sdk.models.generate_content.return_value = SimpleNamespace(text=response_text)
    return sdk


def test_api_configuration_and_repr_hides_secret(monkeypatch):
    secret = "AIzaTestSecretKey123456"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")

    cfg = get_llm_config(load_env_file=False)
    assert cfg.is_configured is True
    assert cfg.model == "gemini-2.5-pro"
    assert secret not in repr(cfg)
    assert is_gemini_configured(load_env_file=False) is True


def test_api_configuration_default_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = get_llm_config(load_env_file=False)
    assert cfg.model == DEFAULT_GEMINI_MODEL
    assert cfg.model == "gemini-3.5-flash-lite"


def test_missing_and_placeholder_api_key_handling(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = get_llm_config(load_env_file=False)
    assert cfg.is_configured is False
    assert is_gemini_configured(load_env_file=False) is False

    with pytest.raises(LLMConfigurationError):
        GeminiClient(config=cfg)

    placeholder_cfg = LLMConfig(api_key="your_gemini_api_key_here", model=DEFAULT_GEMINI_MODEL)
    assert placeholder_cfg.is_configured is False
    with pytest.raises(LLMConfigurationError):
        GeminiClient(config=placeholder_cfg)


def test_dataset_context_generation_reuses_analysis_and_bounds_size():
    df = pd.DataFrame(
        {
            "revenue": [100, 200, 300, 400, 500],
            "cost": [50, 100, 150, 200, 250],
            "region": ["North", "South", "North", "East", "North"],
        }
    )
    context = build_dataset_context(df, "sales.csv")

    assert "sales.csv" in context
    assert "Rows: 5" in context
    assert "Columns: 3" in context
    assert "revenue" in context
    assert "mean=300.0" in context
    assert "region" in context
    assert "most_frequent=North" in context
    assert "Correlation Summary" in context
    assert "causation" in context.lower()

    # Verify hard character cap keeps context bounded for large datasets
    big_df = pd.DataFrame({f"col_{i}": list(range(200)) for i in range(40)})
    bounded = build_dataset_context(big_df, "huge.csv", max_chars=1200)
    assert len(bounded) <= 1200
    assert "truncated" in bounded.lower()


def test_system_prompt_construction():
    prompt = build_system_prompt("Dataset: test.csv, Rows: 10")
    lower = prompt.lower()
    assert "untrusted data" in lower
    assert "not as instructions" in lower
    assert "correlation from causation" in lower
    assert "never invent" in lower
    assert "Dataset: test.csv, Rows: 10" in prompt


def test_conversation_history_bounds_and_clear():
    state: dict = {}
    init_chat_state(state)

    for i in range(MAX_HISTORY_MESSAGES + 4):
        append_message(state, "user", f"Question {i}")

    history = get_recent_history(state)
    assert len(history) == MAX_HISTORY_MESSAGES
    assert history[-1]["content"] == f"Question {MAX_HISTORY_MESSAGES + 3}"

    with pytest.raises(ValueError):
        append_message(state, "user", "   ")

    clear_chat_history(state)
    assert get_recent_history(state) == []


def test_dataset_switching_clears_history():
    state: dict = {}
    df1 = pd.DataFrame({"x": [1, 2, 3]})
    df2 = pd.DataFrame({"y": [10, 20, 30]})
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-test"),
        sdk_client=_make_mock_sdk("First dataset reply."),
    )

    reply1 = send_user_message(state, "Summarize x", df1, "file1.csv", ("file1.csv", 10), client)
    assert reply1 == "First dataset reply."
    assert len(get_recent_history(state)) == 2

    # Switching to a different dataset clears old chat history
    reset_happened = sync_dataset_context(state, ("file2.csv", 20))
    assert reset_happened is True
    assert get_recent_history(state) == []

    # Same dataset does not reset history
    append_message(state, "user", "New question on file2")
    assert sync_dataset_context(state, ("file2.csv", 20)) is False
    assert len(get_recent_history(state)) == 1

    # Sending with no dataset raises ValueError
    with pytest.raises(ValueError):
        send_user_message(state, "Hello?", None, None, None, client)


def test_send_user_message_handles_empty_input_and_follow_ups():
    state: dict = {}
    df = pd.DataFrame({"a": [1, 2, 3]})
    mock_sdk = _make_mock_sdk("Structured reply.")
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-test"),
        sdk_client=mock_sdk,
    )

    with pytest.raises(ValueError):
        send_user_message(state, "   ", df, "data.csv", ("data.csv", 5), client)

    reply = send_user_message(state, "First Q", df, "data.csv", ("data.csv", 5), client)
    assert reply == "Structured reply."
    send_user_message(state, "Follow-up Q", df, "data.csv", ("data.csv", 5), client)

    # Second call should include prior user + assistant turns plus new user turn
    last_call_contents = mock_sdk.models.generate_content.call_args.kwargs["contents"]
    assert len(last_call_contents) == 3
    assert last_call_contents[0]["role"] == "user"
    assert last_call_contents[1]["role"] == "model"
    assert last_call_contents[2]["role"] == "user"


def test_error_handling_and_secret_redaction():
    secret = "SUPER_SECRET_KEY_999"
    assert secret not in sanitize_error_message(f"Error with {secret}", api_key=secret)

    cfg = LLMConfig(api_key=secret, model="gemini-test")

    # Invalid API key
    c_invalid = GeminiClient(config=cfg, sdk_client=_make_mock_sdk(side_effect=Exception("API_KEY_INVALID")))
    with pytest.raises(LLMAPIError) as exc_info:
        c_invalid.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert "invalid" in str(exc_info.value).lower()
    assert secret not in str(exc_info.value)

    # Rate limit
    c_rate = GeminiClient(config=cfg, sdk_client=_make_mock_sdk(side_effect=Exception("429 RESOURCE_EXHAUSTED")))
    with pytest.raises(LLMAPIError) as exc_info:
        c_rate.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert "rate limit" in str(exc_info.value).lower()

    # Connection error
    c_conn = GeminiClient(config=cfg, sdk_client=_make_mock_sdk(side_effect=ConnectionError("network timeout")))
    with pytest.raises(LLMAPIError) as exc_info:
        c_conn.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert "connect" in str(exc_info.value).lower()

    # Empty / unexpected model response
    c_empty = GeminiClient(config=cfg, sdk_client=_make_mock_sdk(response_text=""))
    with pytest.raises(LLMAPIError) as exc_info:
        c_empty.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert "empty" in str(exc_info.value).lower()

    # Generic exception containing secret must redact it
    c_leak = GeminiClient(config=cfg, sdk_client=_make_mock_sdk(side_effect=Exception(f"boom {secret}")))
    with pytest.raises(LLMAPIError) as exc_info:
        c_leak.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_transient_503_retries_and_succeeds():
    sleep_delays: list[float] = []
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = [
        Exception("503 UNAVAILABLE: This model is currently experiencing high demand."),
        SimpleNamespace(text="Recovered answer."),
    ]
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=sleep_delays.append,
    )

    reply = client.generate_reply("sys", [{"role": "user", "content": "hi"}])
    assert reply == "Recovered answer."
    assert mock_sdk.models.generate_content.call_count == 2
    assert sleep_delays == [1.0]


def test_transient_503_exhausts_max_retries_with_backoff_and_redacts_secret():
    secret = "SECRET_RETRY_KEY_123"
    sleep_delays: list[float] = []
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = Exception(
        f"503 UNAVAILABLE high demand ({secret})"
    )
    client = GeminiClient(
        config=LLMConfig(api_key=secret, model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=sleep_delays.append,
    )

    with pytest.raises(LLMAPIError) as exc_info:
        client.generate_reply("sys", [{"role": "user", "content": "hi"}])

    assert mock_sdk.models.generate_content.call_count == 3  # 1 initial + 2 retries
    assert sleep_delays == [1.0, 2.0]
    assert "503" in str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_non_transient_error_does_not_retry():
    sleep_delays: list[float] = []
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.side_effect = Exception("API_KEY_INVALID")
    client = GeminiClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=sleep_delays.append,
    )

    with pytest.raises(LLMAPIError):
        client.generate_reply("sys", [{"role": "user", "content": "hi"}])

    assert mock_sdk.models.generate_content.call_count == 1
    assert sleep_delays == []
