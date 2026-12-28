# `src/utils` — Shared Utilities Module

## Planned Responsibilities
- **Configuration Loader:** Read environment variables from `.env` (using `python-dotenv`) and expose typed defaults for paths and LLM settings without hardcoding secrets.
- **Data Loader:** Safely read uploaded `.csv` and `.xlsx` files into Pandas DataFrames with basic encoding and error handling.
- **Validation Helpers:** Check file types, column existence, and size limits before running tools.
- **Logging:** Provide consistent, beginner-friendly console logging across modules for debugging and demos.

*Status: Not yet implemented (Phase 1 placeholder).*
