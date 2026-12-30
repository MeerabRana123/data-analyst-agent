"""
RAG (Retrieval-Augmented Generation) package using Gemini embeddings & ChromaDB.

Provides safe document loading, deterministic chunking, Gemini API embeddings
(`gemini-embedding-001`), persistent local ChromaDB storage, and semantic
retrieval separated from user-uploaded datasets.
"""

from src.rag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunk,
    chunk_document,
    generate_chunk_id,
    split_text,
)
from src.rag.documents import (
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DEFAULT_MAX_DOCUMENT_BYTES,
    SUPPORTED_EXTENSIONS,
    KnowledgeDocument,
    load_document,
    load_knowledge_base,
    save_uploaded_document,
    validate_document_bytes,
    validate_uploaded_filename,
)
from src.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    GeminiEmbeddingClient,
    RAGError,
    get_embedding_model_name,
)
from src.rag.pipeline import RAGService
from src.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_VECTOR_STORE_PATH,
    ChromaKnowledgeStore,
    RetrievedChunk,
    get_vector_store_path,
)

__all__ = [
    "DEFAULT_KNOWLEDGE_BASE_DIR",
    "DEFAULT_MAX_DOCUMENT_BYTES",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_VECTOR_STORE_PATH",
    "DEFAULT_COLLECTION_NAME",
    "SUPPORTED_EXTENSIONS",
    "TASK_TYPE_DOCUMENT",
    "TASK_TYPE_QUERY",
    "KnowledgeDocument",
    "DocumentChunk",
    "RetrievedChunk",
    "RAGError",
    "GeminiEmbeddingClient",
    "ChromaKnowledgeStore",
    "RAGService",
    "load_document",
    "load_knowledge_base",
    "validate_uploaded_filename",
    "validate_document_bytes",
    "save_uploaded_document",
    "split_text",
    "chunk_document",
    "generate_chunk_id",
    "get_embedding_model_name",
    "get_vector_store_path",
]
