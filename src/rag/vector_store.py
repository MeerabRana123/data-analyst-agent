"""
Persistent local ChromaDB vector store for curated RAG reference documents.

Stores chunk text, deterministic IDs, and source metadata under
`storage/vector_store/`. Never stores API keys or uploaded analytical datasets.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv

from src.rag.chunking import DocumentChunk
from src.rag.embeddings import RAGError

logger = logging.getLogger(__name__)

DEFAULT_VECTOR_STORE_PATH = Path("storage") / "vector_store"
DEFAULT_COLLECTION_NAME = "knowledge_base"


@dataclass(frozen=True)
class RetrievedChunk:
    """Single semantic search hit returned from ChromaDB."""

    chunk_id: str
    text: str
    source: str
    filename: str
    distance: float | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-safe dictionary for agent tools and UI display."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "filename": self.filename,
            "distance": self.distance,
            "metadata": dict(self.metadata),
        }


def get_vector_store_path(load_env_file: bool = True) -> Path:
    """Resolve the ChromaDB path from `VECTOR_STORE_PATH` or return the default."""
    if load_env_file:
        load_dotenv()
    raw = os.getenv("VECTOR_STORE_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_VECTOR_STORE_PATH


class ChromaKnowledgeStore:
    """Persistent ChromaDB collection wrapper for knowledge-base chunks."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = (
            Path(persist_directory)
            if persist_directory is not None
            else get_vector_store_path()
        )
        self.collection_name = collection_name

        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise RAGError(f"Failed to initialize ChromaDB vector store: {exc}") from exc

    def count(self) -> int:
        """Return total number of chunks stored in the collection."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise RAGError(f"Failed to count vector store records: {exc}") from exc

    def list_sources(self) -> list[str]:
        """Return a sorted list of unique `source` values currently indexed."""
        if self.count() == 0:
            return []
        try:
            data = self._collection.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            sources = {
                str(meta["source"])
                for meta in metadatas
                if isinstance(meta, dict) and meta.get("source")
            }
            return sorted(sources)
        except Exception as exc:
            raise RAGError(f"Failed to list indexed sources: {exc}") from exc

    def get_source_hash(self, source: str) -> str | None:
        """Return the stored `content_hash` for a source document, or None."""
        try:
            data = self._collection.get(
                where={"source": source},
                limit=1,
                include=["metadatas"],
            )
            metadatas = data.get("metadatas") or []
            if metadatas and isinstance(metadatas[0], dict):
                value = metadatas[0].get("content_hash")
                return str(value) if value else None
            return None
        except Exception as exc:
            raise RAGError(f"Failed to inspect source hash for '{source}': {exc}") from exc

    def get_source_ids(self, source: str) -> list[str]:
        """Return all stored chunk IDs belonging to `source`."""
        try:
            data = self._collection.get(
                where={"source": source},
                include=[],
            )
            return [str(cid) for cid in (data.get("ids") or [])]
        except Exception as exc:
            raise RAGError(f"Failed to list chunk IDs for '{source}': {exc}") from exc

    def list_document_summaries(self) -> list[dict[str, Any]]:
        """Return sorted metadata summaries for every indexed source document."""
        if self.count() == 0:
            return []
        try:
            data = self._collection.get(include=["metadatas"])
            metadatas = data.get("metadatas") or []
            grouped: dict[str, dict[str, Any]] = {}
            for meta in metadatas:
                if not isinstance(meta, dict) or not meta.get("source"):
                    continue
                src = str(meta["source"])
                if src not in grouped:
                    grouped[src] = {
                        "source": src,
                        "filename": str(meta.get("filename") or src),
                        "file_type": str(meta.get("file_type") or ""),
                        "content_hash": str(meta.get("content_hash") or ""),
                        "chunk_count": 0,
                    }
                grouped[src]["chunk_count"] += 1
            return [grouped[key] for key in sorted(grouped.keys())]
        except Exception as exc:
            raise RAGError(f"Failed to summarize indexed documents: {exc}") from exc

    def get_collection_dimension(self) -> int | None:
        """Return the vector dimension of stored embeddings, or None if empty."""
        if self.count() == 0:
            return None
        try:
            data = self._collection.get(limit=1, include=["embeddings"])
            embeddings = data.get("embeddings")
            if embeddings is None or len(embeddings) == 0:
                return None
            first = embeddings[0]
            return len(first) if first is not None else None
        except Exception as exc:
            raise RAGError(f"Failed to inspect collection embedding dimension: {exc}") from exc

    def get_source_records(self, source: str) -> dict[str, Any]:
        """
        Snapshot all stored records (`ids`, `documents`, `metadatas`, `embeddings`)
        for `source` so a failed update can attempt to restore them.
        """
        try:
            data = self._collection.get(
                where={"source": source},
                include=["documents", "metadatas", "embeddings"],
            )
            ids = [str(cid) for cid in (data.get("ids") or [])]
            documents = list(data.get("documents") or [])
            metadatas = list(data.get("metadatas") or [])
            raw_embeddings = data.get("embeddings")
            embeddings = (
                [[float(v) for v in vec] for vec in raw_embeddings]
                if raw_embeddings is not None and len(raw_embeddings) > 0
                else []
            )
            return {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
                "embeddings": embeddings,
            }
        except Exception as exc:
            raise RAGError(f"Failed to snapshot records for '{source}': {exc}") from exc

    def restore_records(self, records: dict[str, Any]) -> None:
        """
        Best-effort restore of previously snapshotted ChromaDB records.

        After upserting, verifies that the expected IDs, documents, metadata,
        and embedding dimensions are present. Raises `RAGError` if verification
        fails. (ChromaDB does not provide multi-operation ACID transactions.)
        """
        expected_ids = [str(cid) for cid in (records.get("ids") or [])]
        if not expected_ids:
            return

        expected_docs = list(records.get("documents") or [])
        expected_metas = list(records.get("metadatas") or [])
        expected_embs = list(records.get("embeddings") or [])

        if (
            len(expected_docs) != len(expected_ids)
            or len(expected_metas) != len(expected_ids)
            or len(expected_embs) != len(expected_ids)
        ):
            raise RAGError(
                "Snapshot restoration failed: incomplete snapshot records "
                "(mismatched ids, documents, metadatas, or embeddings length)."
            )

        try:
            self._collection.upsert(
                ids=expected_ids,
                documents=expected_docs,
                metadatas=expected_metas,
                embeddings=expected_embs,
            )
            verified = self._collection.get(
                ids=expected_ids,
                include=["documents", "metadatas", "embeddings"],
            )
        except Exception as exc:
            raise RAGError(f"Failed to restore previous vector records: {exc}") from exc

        actual_ids = [str(cid) for cid in (verified.get("ids") or [])]
        actual_docs = list(verified.get("documents") or [])
        actual_metas = list(verified.get("metadatas") or [])
        raw_actual_embs = verified.get("embeddings")
        actual_embs = (
            list(raw_actual_embs)
            if raw_actual_embs is not None and len(raw_actual_embs) > 0
            else []
        )

        if set(actual_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(actual_ids))
            raise RAGError(
                f"Snapshot restoration verification failed: missing ID(s) {missing}."
            )

        actual_by_id = {
            cid: (
                actual_docs[idx] if idx < len(actual_docs) else None,
                actual_metas[idx] if idx < len(actual_metas) else None,
                actual_embs[idx] if idx < len(actual_embs) else None,
            )
            for idx, cid in enumerate(actual_ids)
        }
        for idx, cid in enumerate(expected_ids):
            act_doc, act_meta, act_emb = actual_by_id[cid]
            if act_doc != expected_docs[idx]:
                raise RAGError(
                    f"Snapshot restoration verification failed: document content mismatch for '{cid}'."
                )
            if act_meta != expected_metas[idx]:
                raise RAGError(
                    f"Snapshot restoration verification failed: metadata mismatch for '{cid}'."
                )
            if act_emb is None or len(act_emb) != len(expected_embs[idx]):
                raise RAGError(
                    f"Snapshot restoration verification failed: embedding dimension mismatch for '{cid}'."
                )

    def delete_ids(self, ids: list[str]) -> None:
        """Delete specific chunk IDs safely (used for rollback cleanup)."""
        if not ids:
            return
        try:
            self._collection.delete(ids=[str(cid) for cid in ids])
        except Exception as exc:
            raise RAGError(f"Failed to delete chunk IDs from ChromaDB: {exc}") from exc

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """
        Insert or update chunks idempotently using their deterministic IDs.
        """
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        expected_dim = len(embeddings[0])
        if expected_dim == 0:
            raise RAGError("Cannot upsert empty embedding vectors.")
        for vec in embeddings:
            if len(vec) != expected_dim:
                raise RAGError(
                    f"Inconsistent embedding dimensions: expected {expected_dim}, got {len(vec)}."
                )

        existing_dim = self.get_collection_dimension()
        if existing_dim is not None and existing_dim != expected_dim:
            raise RAGError(
                f"Embedding dimension mismatch: collection uses {existing_dim}-dim vectors, "
                f"but new chunks have {expected_dim}-dim vectors."
            )

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            return len(chunks)
        except Exception as exc:
            raise RAGError(f"Failed to upsert chunks into ChromaDB: {exc}") from exc

    def delete_document(self, source: str) -> None:
        """
        Delete all chunks belonging to `source` without affecting other documents.
        """
        clean_source = (source or "").strip()
        if not clean_source:
            raise ValueError("source must be a non-empty string.")
        try:
            self._collection.delete(where={"source": clean_source})
        except Exception as exc:
            raise RAGError(f"Failed to delete document '{clean_source}': {exc}") from exc

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """
        Perform semantic similarity search and return up to `top_k` results.

        Returns `[]` gracefully when the collection is empty.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not query_embedding:
            raise ValueError("query_embedding must not be empty.")

        total = self.count()
        if total == 0:
            return []

        stored_dim = self.get_collection_dimension()
        if stored_dim is not None and len(query_embedding) != stored_dim:
            raise RAGError(
                f"Query embedding dimension mismatch: expected {stored_dim}, "
                f"got {len(query_embedding)}."
            )

        effective_k = min(top_k, total)
        try:
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=effective_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RAGError(f"ChromaDB similarity query failed: {exc}") from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids_list):
            text = docs_list[idx] if idx < len(docs_list) and docs_list[idx] else ""
            meta = metas_list[idx] if idx < len(metas_list) and isinstance(metas_list[idx], dict) else {}
            distance = (
                float(dists_list[idx])
                if idx < len(dists_list) and dists_list[idx] is not None
                else None
            )
            source = str(meta.get("source") or "unknown")
            filename = str(meta.get("filename") or source)
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    source=source,
                    filename=filename,
                    distance=round(distance, 4) if distance is not None else None,
                    metadata=dict(meta),
                )
            )
        return results
