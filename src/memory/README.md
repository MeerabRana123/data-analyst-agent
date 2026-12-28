# `src/memory` — Persistent Memory Module

## Planned Responsibilities
- Manage a local **SQLite** database (`storage/memory/agent_memory.db`) using Python's built-in `sqlite3` library.
- Initialize and maintain tables for:
  - Chat/analysis **sessions**.
  - Conversation **messages** and optional tool-execution traces.
  - Cached **dataset profiles** (JSON summaries).
  - Saved **insights and recommendations** for cross-session recall and PDF reporting.
- Provide clean helper functions to create sessions, append messages, fetch recent history, and list past analyses.

*Status: Not yet implemented (Phase 1 placeholder).*
