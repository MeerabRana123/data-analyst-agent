"""
Controlled tool registry for safe, validated AI tool execution (Phase 5).

Only explicitly registered, read-only data-analysis tools can be invoked.
Tool names, argument keys, argument types, and dataset columns are validated
before execution. Arbitrary code, shell, SQL, or filesystem execution is
never permitted.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def to_json_safe(value: Any) -> Any:
    """Recursively convert Pandas/NumPy values into JSON-serializable Python types."""
    if value is None:
        return None
    if isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.DataFrame):
        records = value.to_dict(orient="records")
        return [to_json_safe(r) for r in records]
    if isinstance(value, pd.Series):
        return to_json_safe(value.to_dict())
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


@dataclass(frozen=True)
class ToolSpec:
    """Definition of a single approved, read-only analysis tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., dict[str, Any]]
    allowed_args: frozenset[str] = field(default_factory=frozenset)
    required_args: frozenset[str] = field(default_factory=frozenset)

    def to_gemini_declaration(self) -> dict[str, Any]:
        """Return a schema dictionary compatible with Gemini `FunctionDeclaration`."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """
    Allowlist registry mapping approved tool names to validated Python handlers.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register an approved tool specification."""
        if not spec.name or not isinstance(spec.name, str):
            raise ValueError("Tool name must be a non-empty string.")
        self._tools[spec.name] = spec

    def list_tool_names(self) -> list[str]:
        """Return sorted names of all registered tools."""
        return sorted(self._tools.keys())

    def get(self, name: str) -> ToolSpec | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def get_gemini_declarations(self) -> list[dict[str, Any]]:
        """Return function-declaration schemas for all registered tools."""
        return [spec.to_gemini_declaration() for spec in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        df: pd.DataFrame,
    ) -> dict[str, Any]:
        """
        Validate and execute a registered tool against the active DataFrame.

        Always returns a JSON-safe dictionary containing:
            - `status`: "ok" or "error"
            - `tool`: tool name
            - `result`: JSON-safe payload (when status == "ok")
            - `error`: clear, safe error message (when status == "error")
        """
        if not isinstance(name, str) or name not in self._tools:
            return {
                "status": "error",
                "tool": str(name),
                "error": (
                    f"Unknown or unapproved tool '{name}'. "
                    f"Allowed tools: {', '.join(self.list_tool_names())}."
                ),
            }

        spec = self._tools[name]
        args = arguments if arguments is not None else {}

        if not isinstance(args, dict):
            return {
                "status": "error",
                "tool": name,
                "error": "Tool arguments must be provided as a dictionary.",
            }

        unknown_keys = set(args.keys()) - spec.allowed_args
        if unknown_keys:
            return {
                "status": "error",
                "tool": name,
                "error": (
                    f"Unexpected argument(s) for '{name}': "
                    f"{', '.join(sorted(unknown_keys))}."
                ),
            }

        missing_keys = spec.required_args - set(args.keys())
        if missing_keys:
            return {
                "status": "error",
                "tool": name,
                "error": (
                    f"Missing required argument(s) for '{name}': "
                    f"{', '.join(sorted(missing_keys))}."
                ),
            }

        try:
            raw_result = spec.func(df=df, **args)
        except (KeyError, ValueError, TypeError) as exc:
            return {
                "status": "error",
                "tool": name,
                "error": str(exc),
            }
        except Exception as exc:
            return {
                "status": "error",
                "tool": name,
                "error": f"Tool execution failed: {exc}",
            }

        return {
            "status": "ok",
            "tool": name,
            "result": to_json_safe(raw_result),
        }
