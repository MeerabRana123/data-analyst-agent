"""
Deterministic text chunking for RAG documents.

Splits documents into overlapping chunks while preferring paragraph and
whitespace boundaries. Assigns stable, deterministic SHA-256 IDs to every
chunk and preserves full source metadata.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from src.rag.documents import KnowledgeDocument

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of a `KnowledgeDocument` ready for embedding and storage."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


def generate_chunk_id(
    source: str,
    chunk_index: int,
    content_hash: str | None = None,
) -> str:
    """
    Return a deterministic ID for a chunk within a source document.

    When `content_hash` is provided, the ID also reflects the document version
    so safe two-phase updates never overwrite previous chunks before committing.
    """
    if content_hash:
        key = f"{source}::{content_hash[:12]}::chunk::{chunk_index}"
    else:
        key = f"{source}::chunk::{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping character chunks using clean boundary preferences.

    Args:
        text: Input string to split.
        chunk_size: Maximum target size of each chunk (must be > 0).
        chunk_overlap: Overlap characters between consecutive chunks
            (must satisfy `0 <= chunk_overlap < chunk_size`).
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be an integer with 0 <= chunk_overlap < chunk_size.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on paragraph, line, or space boundary in the second half.
            search_floor = start + (chunk_size // 2)
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", " "):
                candidate = cleaned.rfind(sep, search_floor, end)
                if candidate != -1:
                    split_pos = candidate + (1 if sep == ". " else len(sep))
                    break
            if split_pos != -1 and split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_document(
    document: KnowledgeDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    include_hash_in_id: bool = False,
) -> list[DocumentChunk]:
    """
    Split a `KnowledgeDocument` into `DocumentChunk` records with stable IDs.
    """
    pieces = split_text(
        document.content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    total = len(pieces)
    version_hash = document.content_hash if include_hash_in_id else None
    chunks: list[DocumentChunk] = []
    for idx, piece in enumerate(pieces):
        chunks.append(
            DocumentChunk(
                chunk_id=generate_chunk_id(document.source, idx, content_hash=version_hash),
                text=piece,
                metadata={
                    "source": document.source,
                    "filename": document.filename,
                    "file_type": document.file_type,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "content_hash": document.content_hash,
                },
            )
        )
    return chunks
