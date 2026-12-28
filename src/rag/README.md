# `src/rag` — Knowledge Retrieval (RAG) Module

## Planned Responsibilities
- Load curated analytics guides, statistical definitions, and domain reference documents from `data/knowledge_base/`.
- Split documents into manageable, overlapping text chunks with source metadata.
- Generate text embeddings (locally via Sentence Transformers or via a configurable embedding API).
- Persist and query embeddings using a local **ChromaDB** vector store in `storage/vector_store/`.
- Return top-`k` relevant snippets with source references so insights and recommendations are grounded and explainable.

*Status: Not yet implemented (Phase 1 placeholder).*
