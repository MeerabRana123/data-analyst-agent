"""
Controlled AI analysis tools package (Phase 5).

Exposes the allowlist `ToolRegistry` and `get_default_tool_registry()` backed
by existing Phase 3 `src.analysis` functions.
"""

from src.tools.analysis_tools import get_default_tool_registry
from src.tools.registry import ToolRegistry, ToolSpec, to_json_safe

__all__ = [
    "ToolRegistry",
    "ToolSpec",
    "get_default_tool_registry",
    "to_json_safe",
]
