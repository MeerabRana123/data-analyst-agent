"""
Persistent memory package backed by Python's built-in `sqlite3`.

Exposes `MemoryStore`, `MemoryError`, `DEFAULT_MEMORY_DB_PATH`,
`get_memory_db_path`, `init_db`, and `normalize_dataset_signature`.
"""

from src.memory.database import (
    DEFAULT_MEMORY_DB_PATH,
    MemoryError,
    get_memory_db_path,
    init_db,
    normalize_dataset_signature,
)
from src.memory.store import MemoryStore

__all__ = [
    "DEFAULT_MEMORY_DB_PATH",
    "MemoryError",
    "MemoryStore",
    "get_memory_db_path",
    "init_db",
    "normalize_dataset_signature",
]
