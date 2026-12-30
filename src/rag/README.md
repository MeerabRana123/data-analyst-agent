# `src/rag` — Knowledge Retrieval (RAG) Module

Phase 7 implements a persistent, local Retrieval-Augmented Generation (RAG) subsystem using **Google Gemini API embeddings** and **ChromaDB**. It retrieves curated reference material (analytics guides, statistical definitions, methodology notes) and remains completely separate from user-uploaded datasets.

---

## Architecture

```text
data/knowledge_base/ (.txt, .md)
        │
        ▼
  documents.py      (safe UTF-8 loader, path containment, SHA-256 hash)
        │
        ▼
  chunking.py       (configurable sliding-window chunking, deterministic IDs)
        │
        ▼
  embeddings.py     (google-genai: gemini-embedding-001, batching + retry)
        │
        ▼
  vector_store.py   (ChromaDB persistent local store: storage/vector_store/)
        │
        ▼
  pipeline.py       (RAGService: ingest, update, delete, retrieve)
        │
        ▼
  src/tools/        (optional controlled `retrieve_knowledge` tool)
```

---

## Document Ingestion Process & Security Limits

- Reads **`.txt`** and **`.md`** files from `data/knowledge_base/` (recursively).
- Configurable maximum file size: **5 MB** (`DEFAULT_MAX_DOCUMENT_BYTES`), checked via `stat().st_size` **before** reading content.
- `validate_uploaded_filename()` rejects empty names, null bytes, path separators (`/`, `\`), drive letters, traversal (`..`), hidden files (`.env*`, `.gitkeep`), and unsupported extensions.
- `validate_document_bytes()` verifies size, non-empty content, and strict **UTF-8** decoding before writing files.
- Computes a SHA-256 `content_hash` per document so re-ingestion skips unchanged files.
- Never ingests uploaded CSV/Excel datasets, SQLite databases, or arbitrary filesystem content.

---

## Safe Two-Phase Document Updates

To reduce the risk of data loss or mixed-version chunks if an embedding or ChromaDB write fails:
1. Unchanged documents (matching `content_hash`) are skipped unless `force=True`.
2. Existing ChromaDB records for the `source` are snapshotted via `get_source_records()` before any mutation.
3. New chunks are generated with content-versioned deterministic IDs (`include_hash_in_id=True`) and embedded **before** mutating ChromaDB.
4. New chunks are upserted first; if insertion fails, any newly inserted chunk IDs are deleted and the previous indexed version remains intact.
5. Obsolete previous chunk IDs are removed via `delete_ids()` **only after** the new version succeeds. If obsolete-chunk cleanup fails, `RAGService` attempts to restore the snapshot via `restore_records()` (which reads back and verifies IDs, document text, metadata, and embedding dimensions), removes newly inserted IDs, and raises `RAGError`.
6. For uploaded replacements via `save_and_index_upload()`, filenames/bytes are validated before touching disk, files are written via staged temporary file + `os.replace()`, and symlinks are rejected. If indexing fails, both the disk file and previous vector snapshot are rolled back; if either rollback step fails, an explicit `RAGError` identifies what failed while preserving the original exception as `__cause__`.

*Note: ChromaDB does not provide multi-operation ACID transactions across separate upsert/delete calls or across ChromaDB + the local filesystem.*

---

## Streamlit Knowledge Base Management

The dedicated **Knowledge Base** sidebar page (`render_knowledge_base_page` in `src/ui/pages.py`) supports:
- Uploading and validating `.txt` / `.md` reference documents.
- Explicit **Upload & Index Document** and **Re-index Knowledge Folder** actions (no Gemini embedding calls occur simply on page render).
- Viewing indexed documents (`Source`, `File Type`, `Chunks`, `Status`).
- Safe deletion from ChromaDB (with optional removal of the file from `data/knowledge_base/`).
- Clear success, skip, warning, and error messages.

---

## Chunking Strategy

- Implemented in `src/rag/chunking.py` (`split_text`, `chunk_document`).
- Configurable `chunk_size` (default `800` characters) and `chunk_overlap` (default `150` characters).
- Prefers breaking at paragraph (`\n\n`), line (`\n`), sentence (`. `), or space boundaries in the second half of each window.
- Deterministic chunk IDs:
  - Content-versioned (used by `RAGService` with `include_hash_in_id=True`): `sha256(f"{source}::{content_hash[:12]}::chunk::{chunk_index}")[:24]`, ensuring updated versions receive distinct IDs from previous chunks during safe two-phase replacement.
  - Base position-only (when `content_hash=None`, default on `chunk_document()`): `sha256(f"{source}::chunk::{chunk_index}")[:24]`.
- Preserves metadata on every chunk: `source`, `filename`, `file_type`, `chunk_index`, `total_chunks`, `content_hash`.

---

## Embedding Model

- Uses the official `google-genai` SDK (`GeminiEmbeddingClient` in `src/rag/embeddings.py`).
- Default model: **`gemini-embedding-001`** (configurable via `GEMINI_EMBEDDING_MODEL`).
- Uses `GEMINI_API_KEY` from environment variables (never hardcoded or logged).
- Task types:
  - `RETRIEVAL_DOCUMENT` when indexing chunks.
  - `RETRIEVAL_QUERY` when embedding user queries.
- Batches requests (`batch_size=32`) and retries transient `503` / `429` errors with exponential backoff (max 2 retries), redacting API keys from all error messages.
- Does **not** use `sentence-transformers` or download local embedding models.

---

## Vector Database

- Uses **ChromaDB** (`chromadb.PersistentClient`) stored locally in `storage/vector_store/`.
- Dedicated collection: `knowledge_base` (`hnsw:space: cosine`).
- Supports idempotent `upsert_chunks()`, targeted `delete_document(source)`, `delete_ids()`, `get_source_ids()`, `get_source_records()`, verified `restore_records()`, `list_sources()`, `list_document_summaries()`, `get_source_hash(source)`, `get_collection_dimension()`, and semantic `query()`.
- Enforces consistent embedding dimensions on upsert and validates query embedding dimensions against the stored collection before querying.
- During updates, `RAGService` upserts the new content-versioned chunks **first** and deletes obsolete chunk IDs **only after** the new chunks succeed.
- Returns `[]` gracefully when the collection is empty.

---

## Retrieval Flow & Agent Integration

- `RAGService.retrieve(query, top_k=3)` embeds the query and returns `RetrievedChunk` hits containing `text`, `source`, `filename`, `distance`, and `metadata`.
- Registered as the controlled `retrieve_knowledge(query, top_k=3)` tool in `src/tools/analysis_tools.py` via `get_default_tool_registry(rag_service=...)`.
- Tool inputs are strictly validated (`query` non-empty string, `top_k` integer `1..10`).
- The controlled RAG tool is registered whenever the shared RAG service initializes successfully, including when the vector collection is empty.
- Empty collections return `[]` without making an embedding API request.
- If RAG initialization fails, a safe warning is shown and dataset analysis and chat tools continue to work normally.
- System instructions in `src/llm/prompts.py` explicitly label retrieved snippets as **reference material (NOT dataset statistics)** and treat them as untrusted data that cannot override system instructions.

---

## Configuration

In `.env` (copy from `.env.example`, never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
VECTOR_STORE_PATH=storage/vector_store
```

---

## Usage Example

```python
from src.rag import RAGService

rag = RAGService()

# Ingest all .txt / .md files from data/knowledge_base/
summary = rag.ingest_directory()
print(summary)

# Semantic search
hits = rag.retrieve("difference between correlation and causation", top_k=3)
for hit in hits:
    print(hit.filename, hit.distance, hit.text[:120])
```

---

## Limitations

- Supports `.txt` and `.md` files only (no PDF/DOCX ingestion yet).
- Requires a valid `GEMINI_API_KEY` and network access to generate real embeddings.
- ChromaDB does not provide multi-operation ACID transactions across separate upsert/delete calls or across ChromaDB + the local filesystem; partial cleanup/rollback failures are surfaced explicitly via `RAGError`.
- Distance/similarity scores are cosine distances from ChromaDB and are not calibrated probabilities.
