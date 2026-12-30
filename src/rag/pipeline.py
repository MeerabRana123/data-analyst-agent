"""
High-level RAG orchestration service (`RAGService`).

Connects safe document ingestion (`documents.py`), deterministic chunking
(`chunking.py`), Gemini embeddings (`embeddings.py`), and persistent ChromaDB
storage (`vector_store.py`). Keeps knowledge documents strictly separate from
user-uploaded analytical datasets.

Implements staged atomic file writes and best-effort two-phase vector
replacement so failed embedding or ChromaDB write operations preserve the
previously indexed version whenever possible.

Limitation: ChromaDB does not provide multi-operation ACID transactions across
separate upsert/delete calls (or across ChromaDB + the local filesystem). On
partial cleanup failures, `RAGService` attempts best-effort restoration from a
pre-update snapshot and raises a clear `RAGError` instead of failing silently.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.rag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_document,
)
from src.rag.documents import (
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DEFAULT_MAX_DOCUMENT_BYTES,
    KnowledgeDocument,
    _is_within_directory,
    atomic_write_bytes,
    load_document,
    load_knowledge_base,
    save_uploaded_document,
    validate_document_bytes,
)
from src.rag.embeddings import GeminiEmbeddingClient, RAGError
from src.rag.vector_store import ChromaKnowledgeStore, RetrievedChunk

logger = logging.getLogger(__name__)


class RAGService:
    """Coordinated ingestion, safe update, deletion, and retrieval service."""

    def __init__(
        self,
        vector_store: ChromaKnowledgeStore | None = None,
        embedding_client: GeminiEmbeddingClient | None = None,
        knowledge_base_dir: str | Path = DEFAULT_KNOWLEDGE_BASE_DIR,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
    ) -> None:
        self.vector_store = vector_store if vector_store is not None else ChromaKnowledgeStore()
        self._embedding_client = embedding_client
        self.knowledge_base_dir = Path(knowledge_base_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_document_bytes = max_document_bytes

    def _get_embedding_client(self) -> GeminiEmbeddingClient:
        """Lazily create the Gemini embedding client when actually needed."""
        if self._embedding_client is None:
            self._embedding_client = GeminiEmbeddingClient()
        return self._embedding_client

    def _index_document(self, doc: KnowledgeDocument, force: bool = False) -> tuple[str, int]:
        """
        Safely index or replace one `KnowledgeDocument` using two-phase update:
        1. Skip unchanged documents (unless `force=True`).
        2. Snapshot existing ChromaDB records for `doc.source` (for rollback).
        3. Generate versioned chunk IDs and embeddings BEFORE mutating ChromaDB.
        4. Upsert new chunks FIRST; if upsert fails, clean up any partial new IDs
           and leave previous chunks intact.
        5. Delete obsolete previous chunk IDs only AFTER new chunks succeed.
           If deleting obsolete IDs partially succeeds and then fails, restore
           the pre-update snapshot and remove the newly inserted IDs.
        """
        existing_hash = self.vector_store.get_source_hash(doc.source)
        if not force and existing_hash == doc.content_hash:
            return ("skipped", 0)

        old_records = self.vector_store.get_source_records(doc.source)
        old_ids = set(old_records.get("ids") or [])

        chunks = chunk_document(
            doc,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            include_hash_in_id=True,
        )
        if not chunks:
            return ("skipped", 0)

        new_ids = [c.chunk_id for c in chunks]
        new_id_set = set(new_ids)
        obsolete_ids = sorted(old_ids - new_id_set)

        # Phase 1: Generate embeddings before mutating the vector store.
        embedder = self._get_embedding_client()
        embeddings = embedder.embed_documents([c.text for c in chunks])

        # Phase 2: Insert new version; roll back new IDs if insertion fails.
        inserted_only_ids = sorted(new_id_set - old_ids)
        try:
            count = self.vector_store.upsert_chunks(chunks, embeddings)
        except Exception as exc:
            if inserted_only_ids:
                try:
                    self.vector_store.delete_ids(inserted_only_ids)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed to clean up partial chunks for '%s': %s",
                        doc.source,
                        cleanup_exc,
                    )
            if isinstance(exc, RAGError):
                raise
            raise RAGError(f"Failed to index document '{doc.source}': {exc}") from exc

        # Phase 3: Remove obsolete chunks only after new version is stored.
        if obsolete_ids:
            try:
                self.vector_store.delete_ids(obsolete_ids)
            except Exception as exc:
                rollback_notes: list[str] = []
                if old_records.get("ids"):
                    try:
                        self.vector_store.restore_records(old_records)
                        rollback_notes.append("previous version restored")
                    except Exception as restore_exc:
                        logger.warning(
                            "Failed to restore previous chunks for '%s': %s",
                            doc.source,
                            restore_exc,
                        )
                        rollback_notes.append("failed to restore previous version")
                if inserted_only_ids:
                    try:
                        self.vector_store.delete_ids(inserted_only_ids)
                        rollback_notes.append("new chunks removed")
                    except Exception as cleanup_exc:
                        logger.warning(
                            "Failed to remove new chunks during rollback for '%s': %s",
                            doc.source,
                            cleanup_exc,
                        )
                        rollback_notes.append("failed to remove new chunks")
                detail = "; ".join(rollback_notes) if rollback_notes else "rollback attempted"
                raise RAGError(
                    f"Failed to remove obsolete chunks for '{doc.source}' ({detail})."
                ) from exc

        status = "updated" if old_ids else "indexed"
        return (status, count)

    def ingest_document(self, file_path: str | Path, force: bool = False) -> dict[str, Any]:
        """Safely ingest or update a single document inside `knowledge_base_dir`."""
        doc = load_document(
            file_path,
            base_dir=self.knowledge_base_dir,
            max_bytes=self.max_document_bytes,
        )
        if doc is None:
            return {"status": "ignored", "source": Path(file_path).name, "chunks": 0}
        status, count = self._index_document(doc, force=force)
        return {"status": status, "source": doc.source, "chunks": count}

    def save_and_index_upload(
        self,
        filename: str,
        raw_bytes: bytes,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Validate an uploaded file BEFORE inspecting disk state, atomically write
        it into `knowledge_base_dir`, and index it.

        If indexing fails, restores the previous file atomically (or deletes the
        newly written file) so disk and index remain consistent.
        """
        # 1. Validate filename, size, and UTF-8 bytes BEFORE touching the filesystem.
        safe_name, _ = validate_document_bytes(
            filename,
            raw_bytes,
            max_bytes=self.max_document_bytes,
        )

        root = self.knowledge_base_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        candidate_path = root / safe_name

        # 2. Reject symlink targets and verify containment inside knowledge_base_dir.
        if candidate_path.is_symlink():
            raise ValueError(
                f"Symlink targets are not allowed in knowledge base: '{safe_name}'."
            )
        resolved_candidate = candidate_path.resolve()
        if not _is_within_directory(resolved_candidate, root):
            raise ValueError(
                f"Refusing to access path outside knowledge base: '{safe_name}'."
            )

        # 3. Backup existing bytes and vector records only after validation passes.
        existed_before = resolved_candidate.exists() and resolved_candidate.is_file()
        previous_bytes = resolved_candidate.read_bytes() if existed_before else None
        old_vector_records = self.vector_store.get_source_records(safe_name)
        old_vector_ids = set(old_vector_records.get("ids") or [])

        # 4. Write via staged temp file + os.replace().
        saved_path = save_uploaded_document(
            filename=safe_name,
            raw_bytes=raw_bytes,
            knowledge_base_dir=root,
            max_bytes=self.max_document_bytes,
        )

        try:
            return self.ingest_document(saved_path, force=force)
        except Exception as original_exc:
            rollback_failures: list[str] = []

            # Roll back disk file to previous state.
            try:
                if existed_before and previous_bytes is not None:
                    atomic_write_bytes(saved_path, previous_bytes, root)
                elif saved_path.exists() and not saved_path.is_symlink():
                    saved_path.unlink()
            except Exception as restore_exc:
                logger.warning(
                    "Failed to restore '%s' after indexing error: %s",
                    saved_path.name,
                    restore_exc,
                )
                rollback_failures.append(f"file rollback failed ({restore_exc})")

            # Roll back vector store so new chunks cannot remain active with an old file.
            try:
                if old_vector_ids:
                    self.vector_store.restore_records(old_vector_records)
                current_ids = set(self.vector_store.get_source_ids(safe_name))
                extra_new_ids = sorted(current_ids - old_vector_ids)
                if extra_new_ids:
                    self.vector_store.delete_ids(extra_new_ids)
            except Exception as vec_restore_exc:
                logger.warning(
                    "Failed to restore vector records for '%s' after indexing error: %s",
                    safe_name,
                    vec_restore_exc,
                )
                rollback_failures.append(f"vector rollback failed ({vec_restore_exc})")

            if rollback_failures:
                raise RAGError(
                    f"Indexing failed for '{safe_name}' and rollback was incomplete: "
                    f"{'; '.join(rollback_failures)}. Original error: {original_exc}"
                ) from original_exc
            raise

    def ingest_directory(
        self,
        directory: str | Path | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Ingest all supported `.txt`/`.md` documents from the knowledge base.

        Validates that any caller-provided `directory` resolves inside
        `self.knowledge_base_dir` (rejecting external paths and symlinks)
        before reading any files. Skips unchanged documents unless `force=True`.
        """
        root = self.knowledge_base_dir.resolve()
        if directory is not None:
            raw_dir = Path(directory)
            if raw_dir.is_symlink():
                raise ValueError(
                    f"Refusing to ingest symlink directory: '{raw_dir.name}'."
                )
            target_dir = raw_dir.resolve()
            if not _is_within_directory(target_dir, root):
                raise ValueError(
                    f"Refusing to ingest directory outside knowledge base: '{raw_dir.name}'."
                )
        else:
            target_dir = root

        documents = load_knowledge_base(target_dir, max_bytes=self.max_document_bytes)

        indexed = 0
        updated = 0
        skipped = 0
        total_chunks = 0

        for doc in documents:
            status, count = self._index_document(doc, force=force)
            if status == "indexed":
                indexed += 1
            elif status == "updated":
                updated += 1
            else:
                skipped += 1
            total_chunks += count

        return {
            "documents_found": len(documents),
            "indexed": indexed,
            "updated": updated,
            "skipped": skipped,
            "chunks_written": total_chunks,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata summaries for all currently indexed documents."""
        return self.vector_store.list_document_summaries()

    def _validate_source_file_target(self, source: str) -> Path:
        """Validate that `source` maps to a safe, non-symlink file inside `knowledge_base_dir`."""
        clean_source = (source or "").strip()
        if not clean_source or "\x00" in clean_source:
            raise ValueError("Invalid document source name.")
        root = self.knowledge_base_dir.resolve()
        candidate = root / clean_source
        if candidate.is_symlink():
            raise ValueError(f"Refusing to delete symlink target: '{clean_source}'.")
        resolved = candidate.resolve()
        if not _is_within_directory(resolved, root):
            raise ValueError(f"Refusing to delete file outside knowledge base: '{clean_source}'.")
        return resolved

    def delete_document(self, source: str, delete_file: bool = False) -> None:
        """
        Delete a document's chunks from the vector store and optionally its file.

        Validates the disk target path BEFORE mutating ChromaDB. Raises a clear
        `RAGError` if vector deletion succeeds but disk deletion fails, so index
        and filesystem state never diverge silently.
        """
        target_path: Path | None = None
        if delete_file:
            target_path = self._validate_source_file_target(source)

        self.vector_store.delete_document(source)

        if delete_file and target_path is not None and target_path.exists() and target_path.is_file():
            try:
                target_path.unlink()
            except OSError as exc:
                raise RAGError(
                    f"Vector index entries for '{source}' were deleted, but the file "
                    f"on disk could not be removed ({exc}). Please remove it manually "
                    "to keep the knowledge base consistent."
                ) from exc

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """
        Retrieve up to `top_k` semantically relevant reference chunks.

        Returns `[]` gracefully if the vector store is empty (without making
        an unnecessary embedding API call).
        """
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 10:
            raise ValueError("top_k must be an integer between 1 and 10.")

        if self.vector_store.count() == 0:
            return []

        embedder = self._get_embedding_client()
        query_vector = embedder.embed_query(cleaned)
        return self.vector_store.query(query_vector, top_k=top_k)

    @staticmethod
    def format_retrieved_context(results: list[RetrievedChunk]) -> str:
        """
        Format retrieved chunks clearly as reference material (not dataset stats).
        """
        if not results:
            return "No relevant reference documents were found."

        lines = [
            "Reference Material (from curated knowledge base — NOT dataset statistics):"
        ]
        for idx, hit in enumerate(results, start=1):
            lines.append(
                f"[{idx}] Source: {hit.filename} ({hit.source})\n{hit.text}"
            )
        return "\n\n".join(lines)
