"""
Gemini API embeddings wrapper using the official `google-genai` SDK.

Uses `gemini-embedding-001` by default (configurable via `GEMINI_EMBEDDING_MODEL`),
reuses the existing `GEMINI_API_KEY` environment configuration, supports batching
and safe retries for transient rate limits / 503 errors, and never exposes API keys.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

from src.llm.client import (
    LLMConfig,
    LLMConfigurationError,
    get_llm_config,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_BATCH_SIZE = 32
MAX_EMBEDDING_RETRIES = 2
INITIAL_BACKOFF_SECONDS = 1.0

TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"


class RAGError(Exception):
    """Base exception for RAG ingestion, embedding, storage, or retrieval errors."""


def get_embedding_model_name(load_env_file: bool = True) -> str:
    """Resolve the Gemini embedding model name from `GEMINI_EMBEDDING_MODEL`."""
    if load_env_file:
        load_dotenv()
    return os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL


def _is_retryable_embedding_error(exc: Exception) -> bool:
    """Return True for transient 503/high-demand or 429 rate-limit errors."""
    raw = str(exc).lower()
    return any(
        tok in raw
        for tok in ("503", "unavailable", "high demand", "overloaded", "429", "resource_exhausted", "rate limit")
    )


def _validate_vector(values: Any) -> list[float]:
    """Validate that an embedding vector is non-empty and contains finite floats."""
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise RAGError("Embedding response contained an empty or malformed vector.")

    validated: list[float] = []
    for val in values:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise RAGError("Embedding response contained a non-numeric value.")
        fval = float(val)
        if not math.isfinite(fval):
            raise RAGError("Embedding response contained a non-finite value (NaN/Inf).")
        validated.append(fval)
    return validated


def _extract_embedding_values(response: Any) -> list[list[float]]:
    """Safely extract and validate embedding float vectors from a `google-genai` response."""
    embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, (list, tuple)) or len(embeddings) == 0:
        raise RAGError("The embedding API returned an empty or unexpected response.")

    vectors: list[list[float]] = []
    expected_dim: int | None = None
    for item in embeddings:
        raw_values = getattr(item, "values", None)
        if raw_values is None and isinstance(item, dict):
            raw_values = item.get("values")
        vector = _validate_vector(raw_values)
        if expected_dim is None:
            expected_dim = len(vector)
        elif len(vector) != expected_dim:
            raise RAGError(
                f"Inconsistent embedding dimensions in batch: expected {expected_dim}, got {len(vector)}."
            )
        vectors.append(vector)
    return vectors


class GeminiEmbeddingClient:
    """
    Wrapper around `google.genai.Client.models.embed_content`.

    Accepts an optional pre-built `sdk_client` so unit tests can mock all API
    calls without a real API key or network access.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        embedding_model: str | None = None,
        sdk_client: Any | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = MAX_EMBEDDING_RETRIES,
        backoff_seconds: float = INITIAL_BACKOFF_SECONDS,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config if config is not None else get_llm_config()
        if not self.config.is_configured:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env` "
                "and add your Google Gemini API key to use RAG embeddings."
            )
        self.model = (embedding_model or "").strip() or get_embedding_model_name()
        self._sdk_client = sdk_client
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = max(0.0, float(backoff_seconds))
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

    def _build_embed_config(self, task_type: str) -> Any:
        """Create an `EmbedContentConfig` specifying retrieval task type."""
        try:
            from google.genai import types

            return types.EmbedContentConfig(task_type=task_type)
        except Exception:
            return {"task_type": task_type}

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Embed a single batch with exponential-backoff retries on transient errors."""
        client = self._get_sdk_client()
        embed_config = self._build_embed_config(task_type)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=embed_config,
                )
                vectors = _extract_embedding_values(response)
                if len(vectors) != len(texts):
                    raise RAGError(
                        f"Embedding count mismatch: sent {len(texts)}, received {len(vectors)}."
                    )
                return vectors
            except RAGError:
                raise
            except Exception as exc:
                last_exc = exc
                if _is_retryable_embedding_error(exc) and attempt < self.max_retries:
                    delay = self.backoff_seconds * (2 ** attempt)
                    logger.warning(
                        "Transient Gemini embedding error (attempt %d/%d); retrying in %.1fs.",
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                safe_msg = sanitize_error_message(str(exc), api_key=self.config.api_key)
                raise RAGError(f"Gemini embedding request failed: {safe_msg}") from exc

        safe_msg = sanitize_error_message(str(last_exc or "unknown error"), api_key=self.config.api_key)
        raise RAGError(f"Gemini embedding request failed after retries: {safe_msg}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for document chunks using `RETRIEVAL_DOCUMENT`.

        Returns `[]` for empty input.
        """
        if not texts:
            return []

        cleaned: list[str] = []
        for idx, text in enumerate(texts):
            item = (text or "").strip()
            if not item:
                raise ValueError(f"Document text at index {idx} is empty.")
            cleaned.append(item)

        all_vectors: list[list[float]] = []
        expected_dim: int | None = None
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            batch_vectors = self._embed_batch(batch, task_type=TASK_TYPE_DOCUMENT)
            for vec in batch_vectors:
                if expected_dim is None:
                    expected_dim = len(vec)
                elif len(vec) != expected_dim:
                    raise RAGError(
                        f"Inconsistent embedding dimensions across batches: "
                        f"expected {expected_dim}, got {len(vec)}."
                    )
            all_vectors.extend(batch_vectors)
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """
        Generate an embedding vector for a user search query using `RETRIEVAL_QUERY`.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        vectors = self._embed_batch([cleaned], task_type=TASK_TYPE_QUERY)
        return vectors[0]
