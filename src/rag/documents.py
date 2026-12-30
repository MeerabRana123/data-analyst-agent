"""
Document ingestion utilities for the RAG knowledge base (`data/knowledge_base/`).

Safely loads `.txt` and `.md` reference documents using UTF-8, enforces that
all paths reside inside the configured knowledge-base directory, enforces a
configurable maximum file size (default 5 MB), validates uploaded filenames,
skips empty and unsupported files, and preserves source metadata and hashes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_KNOWLEDGE_BASE_DIR = Path("data") / "knowledge_base"
DEFAULT_MAX_DOCUMENT_BYTES = 5 * 1024 * 1024  # 5 MB
SUPPORTED_EXTENSIONS = frozenset({".txt", ".md"})
BLOCKED_FILENAMES = frozenset({".env", ".env.local", ".gitkeep"})


@dataclass(frozen=True)
class KnowledgeDocument:
    """In-memory representation of a curated knowledge-base document."""

    source: str
    filename: str
    file_type: str
    content: str
    content_hash: str


def _compute_content_hash(content: str) -> str:
    """Return a deterministic SHA-256 hex digest for document content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _is_within_directory(path: Path, root: Path) -> bool:
    """Return True if resolved `path` is safely contained inside resolved `root`."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_uploaded_filename(filename: str) -> str:
    """
    Validate an uploaded knowledge-base filename and reject unsafe paths.

    Rejects empty names, null bytes, path separators, traversal segments (`..`),
    blocked files (`.env*`, `.gitkeep`), and unsupported extensions.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string.")

    cleaned = filename.strip()
    if "\x00" in cleaned:
        raise ValueError("Filename contains invalid null byte characters.")
    if "/" in cleaned or "\\" in cleaned or ":" in cleaned:
        raise ValueError("Filename must not contain directory paths or drive letters.")
    if ".." in cleaned or cleaned.startswith("."):
        raise ValueError(f"Unsafe or hidden filename is not allowed: '{cleaned}'.")

    safe_name = Path(cleaned).name
    if safe_name != cleaned or safe_name.lower() in BLOCKED_FILENAMES:
        raise ValueError(f"Filename is not allowed: '{cleaned}'.")

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed types: {supported}."
        )
    return safe_name


def validate_document_bytes(
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
) -> tuple[str, str]:
    """
    Validate uploaded document filename, byte size, UTF-8 encoding, and content.

    Returns:
        `(safe_filename, stripped_utf8_content)`
    """
    safe_name = validate_uploaded_filename(filename)

    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ValueError("Uploaded file content must be bytes.")
    if len(raw_bytes) == 0:
        raise ValueError(f"Document '{safe_name}' is empty.")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Document '{safe_name}' exceeds the maximum allowed size of {max_mb:.1f} MB."
        )

    try:
        text = bytes(raw_bytes).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Document '{safe_name}' is not valid UTF-8 text.") from exc

    content = text.strip()
    if not content:
        raise ValueError(f"Document '{safe_name}' contains only whitespace.")
    return safe_name, content


def save_uploaded_document(
    filename: str,
    raw_bytes: bytes,
    knowledge_base_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR,
    max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
) -> Path:
    """
    Validate and atomically save an uploaded `.txt`/`.md` file into `knowledge_base_dir`.

    Writes to a staged temporary file in the same directory and uses
    `os.replace()` for atomic replacement. Rejects symlinks and path escapes.
    """
    safe_name, content = validate_document_bytes(filename, raw_bytes, max_bytes=max_bytes)
    root = Path(knowledge_base_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / safe_name

    if candidate.is_symlink():
        raise ValueError(f"Symlink targets are not allowed in knowledge base: '{safe_name}'.")

    destination = candidate.resolve()
    if not _is_within_directory(destination, root):
        raise ValueError(f"Refusing to save document outside knowledge base: '{safe_name}'.")

    atomic_write_bytes(destination, content.encode("utf-8"), root)
    return destination


def atomic_write_bytes(destination: Path, data: bytes, base_dir: Path) -> None:
    """
    Atomically write `data` to `destination` via a staged temp file inside `base_dir`.
    """
    root = base_dir.resolve()
    if destination.is_symlink():
        raise ValueError(f"Symlink targets are not allowed: '{destination.name}'.")
    resolved_dest = destination.resolve()
    if not _is_within_directory(resolved_dest, root):
        raise ValueError(f"Refusing to write outside knowledge base directory: '{destination.name}'.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(root),
            prefix=".kb_tmp_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(resolved_dest))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_document(
    file_path: str | Path,
    base_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR,
    max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
) -> KnowledgeDocument | None:
    """
    Load a single `.txt` or `.md` document safely from within `base_dir`.

    Checks symlink status and file size before reading content.

    Returns:
        `KnowledgeDocument` if valid and non-empty, or `None` if the file is
        unsupported, empty, or blocked.

    Raises:
        ValueError: If `file_path` is a symlink, resolves outside `base_dir`,
            or exceeds `max_bytes`.
        FileNotFoundError: If the file does not exist.
    """
    root = Path(base_dir).resolve()
    raw_path = Path(file_path)
    if raw_path.is_symlink():
        raise ValueError(
            f"Refusing to load symlink in knowledge base directory: {raw_path.name}"
        )

    target = raw_path.resolve()

    if not _is_within_directory(target, root):
        raise ValueError(
            f"Refusing to load document outside knowledge base directory: {target.name}"
        )

    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Document not found: {target.name}")

    name_lower = target.name.lower()
    if name_lower in BLOCKED_FILENAMES or name_lower.startswith(".env"):
        logger.debug("Skipping blocked file in knowledge base: %s", target.name)
        return None

    ext = target.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        logger.debug("Ignoring unsupported knowledge-base file type: %s", target.name)
        return None

    try:
        file_size = target.stat().st_size
    except OSError as exc:
        logger.warning("Failed to inspect size of %s: %s", target.name, exc)
        return None

    if file_size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Document '{target.name}' exceeds the maximum allowed size of {max_mb:.1f} MB."
        )
    if file_size == 0:
        logger.debug("Skipping empty knowledge-base document: %s", target.name)
        return None

    try:
        raw_text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        logger.warning("Skipping non-UTF-8 file in knowledge base: %s", target.name)
        return None
    except OSError as exc:
        logger.warning("Failed to read knowledge-base file %s: %s", target.name, exc)
        return None

    content = raw_text.strip()
    if not content:
        logger.debug("Skipping empty knowledge-base document: %s", target.name)
        return None

    relative_source = target.relative_to(root).as_posix()
    return KnowledgeDocument(
        source=relative_source,
        filename=target.name,
        file_type=ext.lstrip("."),
        content=content,
        content_hash=_compute_content_hash(content),
    )


def load_knowledge_base(
    knowledge_base_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR,
    max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
) -> list[KnowledgeDocument]:
    """
    Recursively load all supported non-empty `.txt` and `.md` documents.

    Skips oversized files with a warning so one bad file does not block valid docs.
    Returns an empty list if the directory does not exist yet.
    """
    root = Path(knowledge_base_dir).resolve()
    if not root.exists() or not root.is_dir():
        return []

    documents: list[KnowledgeDocument] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            doc = load_document(path, base_dir=root, max_bytes=max_bytes)
        except ValueError as exc:
            logger.warning("Skipping invalid knowledge-base document %s: %s", path.name, exc)
            continue
        if doc is not None:
            documents.append(doc)

    return documents
