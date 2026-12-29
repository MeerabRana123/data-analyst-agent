"""
LLM Integration package for Data Analyst Agent (Phase 4).

Provides modular Google Gemini integration using the official `google-genai`
SDK, secure environment-based API key handling, bounded dataset context
building from Phase 3 analysis results, and session-based chat management.
"""

from src.llm.client import (
    DEFAULT_GEMINI_MODEL,
    GeminiClient,
    LLMAPIError,
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    get_llm_config,
    is_gemini_configured,
)
from src.llm.context_builder import build_dataset_context
from src.llm.prompts import build_system_prompt

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "LLMConfig",
    "LLMError",
    "LLMConfigurationError",
    "LLMAPIError",
    "GeminiClient",
    "get_llm_config",
    "is_gemini_configured",
    "build_dataset_context",
    "build_system_prompt",
]
