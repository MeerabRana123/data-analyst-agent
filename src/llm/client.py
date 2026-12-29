"""
Google Gemini API client wrapper using the official `google-genai` SDK.

Handles secure environment variable loading (`python-dotenv`), configurable
model selection via `GEMINI_MODEL`, secret redaction in errors, and friendly
exception mapping without ever exposing API keys.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_TRANSIENT_RETRIES = 2
INITIAL_BACKOFF_SECONDS = 1.0


class LLMError(Exception):
    """Base exception for LLM-related failures."""


class LLMConfigurationError(LLMError):
    """Raised when required LLM configuration (such as GEMINI_API_KEY) is missing or invalid."""


class LLMAPIError(LLMError):
    """Raised when a Gemini API request fails or returns an unexpected response."""


@dataclass(frozen=True)
class LLMConfig:
    """Configuration values for the Gemini client. Never prints the API key."""

    api_key: str = field(repr=False)
    model: str = DEFAULT_GEMINI_MODEL

    @property
    def is_configured(self) -> bool:
        """Return True when a non-empty, non-placeholder API key is present."""
        key = self.api_key.strip()
        if not key:
            return False
        placeholder_values = {
            "your_gemini_api_key_here",
            "your_api_key_here",
            "changeme",
        }
        return key.lower() not in placeholder_values


def sanitize_error_message(message: str, api_key: str | None = None) -> str:
    """Redact the API key from any error string before showing it to users."""
    cleaned = message or "An unknown error occurred while contacting Gemini."
    if api_key and api_key.strip():
        cleaned = cleaned.replace(api_key.strip(), "[REDACTED]")
    return cleaned


def get_llm_config(load_env_file: bool = True) -> LLMConfig:
    """
    Read Gemini configuration from environment variables.

    Args:
        load_env_file: When True, loads variables from `.env` if present.

    Returns:
        LLMConfig with `api_key` and configurable `model`.
    """
    if load_env_file:
        load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    return LLMConfig(api_key=api_key, model=model)


def is_gemini_configured(load_env_file: bool = True) -> bool:
    """Return True if a usable GEMINI_API_KEY is configured."""
    return get_llm_config(load_env_file=load_env_file).is_configured


def _format_contents(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """
    Convert internal `{role, content}` chat messages to Gemini content dicts.

    Internal roles: `user`, `assistant` -> Gemini roles: `user`, `model`.
    """
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})
    return contents


def _extract_response_text(response: Any) -> str:
    """Safely extract text from a `google-genai` response object."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    candidates = getattr(response, "candidates", None)
    if candidates:
        parts_text: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text.strip():
                    parts_text.append(part_text.strip())
        if parts_text:
            return "\n".join(parts_text)

    raise LLMAPIError(
        "The model returned an empty or unexpected response. Please try rephrasing your question."
    )


def _is_transient_unavailable(exc: Exception) -> bool:
    """Return True when an exception represents a transient 503/high-demand error."""
    raw = str(exc).lower()
    return any(
        tok in raw
        for tok in ("503", "unavailable", "high demand", "overloaded")
    )


def _map_api_exception(exc: Exception, api_key: str) -> LLMAPIError:
    """Convert raw SDK/network exceptions into clear, secret-free user messages."""
    raw = sanitize_error_message(str(exc), api_key=api_key)
    lower = raw.lower()

    if any(tok in lower for tok in ("api_key_invalid", "invalid api key", "permission_denied", "401", "403", "unauthenticated")):
        return LLMAPIError(
            "Authentication failed: your Gemini API key appears invalid or lacks permission. "
            "Please verify GEMINI_API_KEY in your .env file."
        )
    if any(tok in lower for tok in ("resource_exhausted", "rate limit", "quota", "429")):
        return LLMAPIError(
            "Rate limit or quota exceeded for the Gemini API. "
            "Please wait a moment and try again."
        )
    if any(tok in lower for tok in ("503", "unavailable", "high demand", "overloaded")):
        return LLMAPIError(
            "The Gemini model is temporarily unavailable due to high demand (503). "
            "Please try again in a moment, or switch GEMINI_MODEL in your .env file."
        )
    if any(tok in lower for tok in ("connection", "timeout", "timed out", "network", "dns", "failed to establish")):
        return LLMAPIError(
            "Could not connect to the Gemini API. Please check your internet connection and try again."
        )

    return LLMAPIError(f"Gemini API error: {raw}")


class GeminiClient:
    """
    Lightweight wrapper around `google.genai.Client` for dataset Q&A.

    Accepts an optional pre-built `sdk_client` so unit tests can mock API calls
    without touching the network or needing a real API key.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        sdk_client: Any | None = None,
        max_retries: int = MAX_TRANSIENT_RETRIES,
        backoff_seconds: float = INITIAL_BACKOFF_SECONDS,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config if config is not None else get_llm_config()
        if not self.config.is_configured:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env` "
                "and add your Google Gemini API key."
            )
        self._sdk_client = sdk_client
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self._sleep = sleep_func

    def _get_sdk_client(self) -> Any:
        """Lazily initialize the official `google-genai` client."""
        if self._sdk_client is not None:
            return self._sdk_client

        try:
            from google import genai
        except ImportError as exc:
            raise LLMConfigurationError(
                "The 'google-genai' package is not installed. "
                "Install it with: pip install google-genai"
            ) from exc

        self._sdk_client = genai.Client(api_key=self.config.api_key)
        return self._sdk_client

    def generate_reply(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> str:
        """
        Send conversation history and system prompt to Gemini and return text reply.

        Retries transient 503/high-demand errors up to `self.max_retries` times
        using exponential backoff.

        Args:
            system_prompt: Dedicated instructions + bounded dataset context.
            messages: List of `{"role": "user"|"assistant", "content": str}`.

        Returns:
            Non-empty assistant response text.
        """
        contents = _format_contents(messages)
        if not contents:
            raise LLMAPIError("Please enter a non-empty question.")

        client = self._get_sdk_client()

        try:
            from google.genai import types

            gen_config = types.GenerateContentConfig(
                system_instruction=system_prompt,
            )
        except Exception:
            gen_config = {"system_instruction": system_prompt}

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.config.model,
                    contents=contents,
                    config=gen_config,
                )
                return _extract_response_text(response)
            except LLMError:
                raise
            except Exception as exc:
                last_exc = exc
                if _is_transient_unavailable(exc) and attempt < self.max_retries:
                    delay = self.backoff_seconds * (2 ** attempt)
                    self._sleep(delay)
                    continue
                raise _map_api_exception(exc, self.config.api_key) from exc

        raise _map_api_exception(
            last_exc or RuntimeError("Request failed after retries."),
            self.config.api_key,
        )
