"""
Unit and integration tests for Phase 7 RAG (`src/rag` + controlled tool integration).

All Gemini embedding and generation calls are mocked — no real API key or
network access is required. Uses pytest's `tmp_path` so real
`storage/vector_store/` and `data/knowledge_base/` are never modified.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.llm.client import LLMConfig
from src.llm.prompts import build_system_prompt
from src.rag import (
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    ChromaKnowledgeStore,
    GeminiEmbeddingClient,
    RAGError,
    RAGService,
    chunk_document,
    generate_chunk_id,
    load_document,
    load_knowledge_base,
    split_text,
)
from src.tools import get_default_tool_registry


def _fake_vector(text: str) -> list[float]:
    """Produce a deterministic 8-dim unit-ish embedding vector without any API."""
    lower = text.lower()
    keywords = [
        "correlation",
        "causation",
        "outlier",
        "iqr",
        "missing",
        "mean",
        "median",
        "histogram",
    ]
    vec = [1.0 if kw in lower else 0.05 for kw in keywords]
    # Add tiny hash jitter so distinct texts stay differentiable
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    for i in range(len(vec)):
        vec[i] += digest[i] / 10000.0
    return vec


def _make_mock_embedder(
    secret: str = "fake-rag-key",
    batch_size: int = 2,
    sleep_delays: list[float] | None = None,
) -> tuple[GeminiEmbeddingClient, MagicMock]:
    mock_sdk = MagicMock()

    def _embed_content(model, contents, config):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_fake_vector(t)) for t in contents]
        )

    mock_sdk.models.embed_content.side_effect = _embed_content
    delays = sleep_delays if sleep_delays is not None else []
    client = GeminiEmbeddingClient(
        config=LLMConfig(api_key=secret, model="gemini-3.5-flash-lite"),
        embedding_model="gemini-embedding-001",
        sdk_client=mock_sdk,
        batch_size=batch_size,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=delays.append,
    )
    return client, mock_sdk


def test_document_loading_skips_empty_unsupported_and_blocks_traversal(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "guide.md").write_text("# Stats Guide\nCorrelation is not causation.", encoding="utf-8")
    (kb / "notes.txt").write_text("IQR detects potential outliers.", encoding="utf-8")
    (kb / "empty.txt").write_text("   \n\t  ", encoding="utf-8")
    (kb / "data.csv").write_text("a,b\n1,2", encoding="utf-8")
    (kb / ".env").write_text("GEMINI_API_KEY=secret", encoding="utf-8")

    docs = load_knowledge_base(kb)
    sources = [d.source for d in docs]
    assert sources == ["guide.md", "notes.txt"]
    assert docs[0].filename == "guide.md"
    assert docs[0].file_type == "md"
    assert len(docs[0].content_hash) == 64

    outside = tmp_path / "outside.txt"
    outside.write_text("secret outside content", encoding="utf-8")
    with pytest.raises(ValueError, match="outside knowledge base"):
        load_document(outside, base_dir=kb)


def test_chunking_overlap_and_deterministic_ids(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    text = ("Alpha beta gamma delta epsilon. " * 20).strip()
    (kb / "long.md").write_text(text, encoding="utf-8")

    doc = load_document(kb / "long.md", base_dir=kb)
    assert doc is not None

    chunks_1 = chunk_document(doc, chunk_size=120, chunk_overlap=30)
    chunks_2 = chunk_document(doc, chunk_size=120, chunk_overlap=30)
    assert len(chunks_1) > 1
    assert [c.chunk_id for c in chunks_1] == [c.chunk_id for c in chunks_2]
    assert chunks_1[0].chunk_id == generate_chunk_id("long.md", 0)
    assert chunks_1[0].metadata["source"] == "long.md"
    assert chunks_1[0].metadata["total_chunks"] == len(chunks_1)

    with pytest.raises(ValueError):
        split_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=50, chunk_overlap=50)


def test_embedding_client_batching_task_types_retry_and_secret_redaction():
    delays: list[float] = []
    embedder, mock_sdk = _make_mock_embedder(secret="SECRET_EMB_KEY", batch_size=2, sleep_delays=delays)

    vecs = embedder.embed_documents(["doc one", "doc two", "doc three"])
    assert len(vecs) == 3
    assert mock_sdk.models.embed_content.call_count == 2  # batches: [2, 1]

    first_cfg = mock_sdk.models.embed_content.call_args_list[0].kwargs["config"]
    task_type_val = getattr(first_cfg, "task_type", None) or first_cfg.get("task_type")
    assert str(task_type_val).endswith(TASK_TYPE_DOCUMENT)

    q_vec = embedder.embed_query("what is iqr?")
    assert len(q_vec) == 8
    q_cfg = mock_sdk.models.embed_content.call_args_list[-1].kwargs["config"]
    q_task_val = getattr(q_cfg, "task_type", None) or q_cfg.get("task_type")
    assert str(q_task_val).endswith(TASK_TYPE_QUERY)

    assert embedder.embed_documents([]) == []
    with pytest.raises(ValueError):
        embedder.embed_query("   ")

    # Retry transient 503 then succeed
    retry_sdk = MagicMock()
    retry_sdk.models.embed_content.side_effect = [
        Exception("503 UNAVAILABLE high demand"),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])]),
    ]
    retry_delays: list[float] = []
    retry_client = GeminiEmbeddingClient(
        config=LLMConfig(api_key="SECRET_RETRY_EMB", model="gemini-3.5-flash-lite"),
        sdk_client=retry_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=retry_delays.append,
    )
    assert retry_client.embed_query("test") == [0.1, 0.2]
    assert retry_delays == [1.0]

    # Non-retryable error redacts secret
    fail_sdk = MagicMock()
    fail_sdk.models.embed_content.side_effect = Exception("Invalid key SECRET_RETRY_EMB")
    fail_client = GeminiEmbeddingClient(
        config=LLMConfig(api_key="SECRET_RETRY_EMB", model="gemini-3.5-flash-lite"),
        sdk_client=fail_sdk,
        max_retries=2,
        backoff_seconds=1.0,
        sleep_func=retry_delays.append,
    )
    with pytest.raises(RAGError) as exc_info:
        fail_client.embed_query("test")
    assert "SECRET_RETRY_EMB" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_chromadb_persistence_duplicate_prevention_update_delete_and_retrieval(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    vec_dir = tmp_path / "vector_store"

    (kb / "corr.md").write_text(
        "Correlation measures linear association between variables. Correlation does not imply causation.",
        encoding="utf-8",
    )
    (kb / "outliers.txt").write_text(
        "Outliers can be flagged using the IQR method: values outside Q1 - 1.5*IQR to Q3 + 1.5*IQR.",
        encoding="utf-8",
    )

    embedder, _ = _make_mock_embedder()
    store1 = ChromaKnowledgeStore(persist_directory=vec_dir, collection_name="test_kb")
    rag1 = RAGService(vector_store=store1, embedding_client=embedder, knowledge_base_dir=kb)

    summary1 = rag1.ingest_directory()
    assert summary1["indexed"] == 2
    assert summary1["skipped"] == 0
    initial_count = store1.count()
    assert initial_count == 2

    # Re-ingest unchanged docs -> skipped, no duplicates
    summary2 = rag1.ingest_directory()
    assert summary2["indexed"] == 0
    assert summary2["skipped"] == 2
    assert store1.count() == initial_count

    # Persistence across new store instance
    store2 = ChromaKnowledgeStore(persist_directory=vec_dir, collection_name="test_kb")
    rag2 = RAGService(vector_store=store2, embedding_client=embedder, knowledge_base_dir=kb)
    assert store2.count() == initial_count
    assert store2.list_sources() == ["corr.md", "outliers.txt"]

    hits = rag2.retrieve("correlation and causation", top_k=1)
    assert len(hits) == 1
    assert hits[0].filename == "corr.md"
    assert "causation" in hits[0].text.lower()

    # Update one document -> old chunks replaced, unrelated document untouched
    (kb / "outliers.txt").write_text(
        ("Missing values should not be filled with zero automatically. " * 15).strip(),
        encoding="utf-8",
    )
    rag2_small_chunks = RAGService(
        vector_store=store2,
        embedding_client=embedder,
        knowledge_base_dir=kb,
        chunk_size=120,
        chunk_overlap=20,
    )
    update_summary = rag2_small_chunks.ingest_directory()
    assert update_summary["updated"] == 1
    assert update_summary["skipped"] == 1
    assert "corr.md" in store2.list_sources()

    # Delete one document -> other remains intact
    rag2_small_chunks.delete_document("outliers.txt")
    assert store2.list_sources() == ["corr.md"]
    assert store2.count() == 1


def test_empty_collection_retrieval_and_no_fabricated_sources(tmp_path):
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "empty_vs", collection_name="empty_kb")
    embedder, mock_sdk = _make_mock_embedder()
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=tmp_path)

    hits = rag.retrieve("any query", top_k=3)
    assert hits == []
    # Empty collection must not waste an API call
    mock_sdk.models.embed_content.assert_not_called()
    assert "No relevant reference documents" in RAGService.format_retrieved_context(hits)


def test_controlled_rag_tool_integration_and_error_isolation(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "stats.md").write_text(
        "The median is more robust to outliers than the mean.",
        encoding="utf-8",
    )
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "tool_vs", collection_name="tool_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)
    rag.ingest_directory()

    registry = get_default_tool_registry(rag_service=rag)
    assert "retrieve_knowledge" in registry.list_tool_names()

    df = pd.DataFrame({"x": [1, 2, 3]})
    ok_res = registry.execute("retrieve_knowledge", {"query": "mean median outliers", "top_k": 2}, df)
    assert ok_res["status"] == "ok"
    assert ok_res["result"]["result_count"] == 1
    assert ok_res["result"]["results"][0]["filename"] == "stats.md"
    assert "NOT actual statistics" in ok_res["result"]["note"]

    # Validation errors handled safely
    bad_top_k = registry.execute("retrieve_knowledge", {"query": "mean", "top_k": 50}, df)
    assert bad_top_k["status"] == "error"
    bad_query = registry.execute("retrieve_knowledge", {"query": "   "}, df)
    assert bad_query["status"] == "error"

    # Simulated RAG failure must NOT crash unrelated analysis tools
    failing_rag = MagicMock()
    failing_rag.retrieve.side_effect = RAGError("Vector store offline")
    reg_fail = get_default_tool_registry(rag_service=failing_rag)
    err_res = reg_fail.execute("retrieve_knowledge", {"query": "test"}, df)
    assert err_res["status"] == "error"
    assert reg_fail.execute("get_duplicate_analysis", {}, df)["status"] == "ok"

    # System prompt treats retrieved docs as untrusted reference material
    prompt = build_system_prompt("Dataset: demo.csv")
    assert "retrieved reference documents" in prompt.lower()
    assert "not as instructions" in prompt.lower()
    assert "cite the retrieved source filename" in prompt.lower()


def test_safe_document_replacement_preserves_old_version_on_failures(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    doc_path = kb / "guide.md"
    doc_path.write_text("Original guide about correlation and causation.", encoding="utf-8")

    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "safe_vs", collection_name="safe_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    first = rag.ingest_document(doc_path)
    assert first["status"] == "indexed"
    original_ids = store.get_source_ids("guide.md")
    assert len(original_ids) == 1

    # 1. Simulate embedding failure on update -> old chunks remain completely intact
    doc_path.write_text("Updated guide about outliers and IQR.", encoding="utf-8")
    failing_embedder = MagicMock()
    failing_embedder.embed_documents.side_effect = RAGError("Embedding API down")
    rag_fail_emb = RAGService(vector_store=store, embedding_client=failing_embedder, knowledge_base_dir=kb)
    with pytest.raises(RAGError):
        rag_fail_emb.ingest_document(doc_path)

    assert store.get_source_ids("guide.md") == original_ids
    hits_after_emb_fail = rag.retrieve("correlation causation", top_k=1)
    assert "Original guide" in hits_after_emb_fail[0].text

    # 2. Simulate ChromaDB upsert failure -> partial new chunks cleaned up, old chunks intact
    broken_store = MagicMock(wraps=store)
    broken_store.upsert_chunks.side_effect = RAGError("Disk full during upsert")
    rag_fail_upsert = RAGService(vector_store=broken_store, embedding_client=embedder, knowledge_base_dir=kb)
    with pytest.raises(RAGError):
        rag_fail_upsert.ingest_document(doc_path)

    assert store.get_source_ids("guide.md") == original_ids
    assert broken_store.delete_ids.called
    hits_after_upsert_fail = rag.retrieve("correlation causation", top_k=1)
    assert "Original guide" in hits_after_upsert_fail[0].text

    # 3. Successful update removes obsolete IDs and indexes only the new version
    updated = rag.ingest_document(doc_path)
    assert updated["status"] == "updated"
    new_ids = store.get_source_ids("guide.md")
    assert len(new_ids) == 1
    assert new_ids != original_ids
    hits_after_update = rag.retrieve("outliers iqr", top_k=1)
    assert "Updated guide" in hits_after_update[0].text


def test_upload_workflow_duplicate_skip_listing_and_deletion(tmp_path):
    kb = tmp_path / "kb"
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "upload_vs", collection_name="upload_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    raw = b"The histogram displays frequency distribution of numerical data."
    res1 = rag.save_and_index_upload("charts.md", raw)
    assert res1["status"] == "indexed"
    assert (kb / "charts.md").exists()

    # Duplicate upload with identical content skips re-indexing
    res2 = rag.save_and_index_upload("charts.md", raw)
    assert res2["status"] == "skipped"

    docs = rag.list_documents()
    assert len(docs) == 1
    assert docs[0]["source"] == "charts.md"
    assert docs[0]["chunk_count"] == 1

    # Retrieval works immediately after upload workflow
    hits = rag.retrieve("histogram distribution", top_k=1)
    assert len(hits) == 1
    assert hits[0].filename == "charts.md"

    # Deleting with delete_file=True removes both chunks and disk file
    rag.delete_document("charts.md", delete_file=True)
    assert rag.list_documents() == []
    assert not (kb / "charts.md").exists()


def test_oversized_file_invalid_filenames_and_encoding_validation(tmp_path):
    from src.rag import validate_uploaded_filename

    kb = tmp_path / "kb"
    kb.mkdir()
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "sec_vs", collection_name="sec_kb")
    rag = RAGService(
        vector_store=store,
        embedding_client=embedder,
        knowledge_base_dir=kb,
        max_document_bytes=100,
    )

    # Oversized upload rejected before writing
    with pytest.raises(ValueError, match="maximum allowed size"):
        rag.save_and_index_upload("big.txt", b"a" * 150)
    assert not (kb / "big.txt").exists()

    # Oversized existing file rejected by load_document before reading
    big_file = kb / "existing_big.txt"
    big_file.write_bytes(b"x" * 150)
    with pytest.raises(ValueError, match="maximum allowed size"):
        load_document(big_file, base_dir=kb, max_bytes=100)

    # Invalid filenames rejected
    for bad_name in ("../evil.txt", "sub/doc.md", "C:\\temp\\a.txt", ".env", "bad\x00.txt", "data.csv", ""):
        with pytest.raises(ValueError):
            validate_uploaded_filename(bad_name)

    # Invalid UTF-8 rejected safely
    with pytest.raises(ValueError, match="UTF-8"):
        rag.save_and_index_upload("bad_utf8.txt", b"\xff\xfe\x00\x01")


def test_embedding_dimension_and_malformed_response_validation(tmp_path):
    # 1. Malformed responses
    bad_responses = [
        SimpleNamespace(embeddings=[]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=["not-a-number"])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[float("nan")])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[True, False])]),
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
                SimpleNamespace(values=[0.1, 0.2, 0.3]),
            ]
        ),
    ]
    for bad_resp in bad_responses:
        mock_sdk = MagicMock()
        mock_sdk.models.embed_content.return_value = bad_resp
        client = GeminiEmbeddingClient(
            config=LLMConfig(api_key="SECRET_VAL_KEY", model="gemini-3.5-flash-lite"),
            sdk_client=mock_sdk,
        )
        with pytest.raises(RAGError) as exc_info:
            client.embed_documents(["hello"])
        assert "SECRET_VAL_KEY" not in str(exc_info.value)

    # 2. Cross-batch dimension mismatch
    mock_sdk = MagicMock()
    mock_sdk.models.embed_content.side_effect = [
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]),
    ]
    batch_client = GeminiEmbeddingClient(
        config=LLMConfig(api_key="fake-key", model="gemini-3.5-flash-lite"),
        sdk_client=mock_sdk,
        batch_size=1,
    )
    with pytest.raises(RAGError, match="across batches"):
        batch_client.embed_documents(["one", "two"])

    # 3. Query dimension mismatch against stored ChromaDB collection
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "note.txt").write_text("Median resists outliers.", encoding="utf-8")
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "dim_vs", collection_name="dim_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)
    rag.ingest_directory()

    with pytest.raises(RAGError, match="dimension mismatch"):
        store.query([0.1, 0.2, 0.3], top_k=1)


def test_upload_validates_traversal_before_disk_read_and_restores_on_failure(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("do not read or overwrite", encoding="utf-8")

    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "tx_vs", collection_name="tx_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    # Path traversal must fail before reading/writing anything
    with pytest.raises(ValueError):
        rag.save_and_index_upload("../outside.txt", b"malicious content")
    assert outside.read_text(encoding="utf-8") == "do not read or overwrite"

    # Seed valid file & index
    rag.save_and_index_upload("doc.md", b"Original version content.")
    assert (kb / "doc.md").read_text(encoding="utf-8") == "Original version content."

    # Update fails during embedding -> BOTH disk file and indexed vector stay on original version
    failing_embedder = MagicMock()
    failing_embedder.embed_documents.side_effect = RAGError("Embedding outage")
    rag_fail = RAGService(vector_store=store, embedding_client=failing_embedder, knowledge_base_dir=kb)

    with pytest.raises(RAGError):
        rag_fail.save_and_index_upload("doc.md", b"Replacement content that fails.")

    assert (kb / "doc.md").read_text(encoding="utf-8") == "Original version content."
    hits = rag.retrieve("original version", top_k=1)
    assert "Original version" in hits[0].text

    # Brand-new file fails during embedding -> newly staged file removed cleanly
    with pytest.raises(RAGError):
        rag_fail.save_and_index_upload("brand_new.md", b"Should be removed on error.")
    assert not (kb / "brand_new.md").exists()


def test_symlink_escape_rejected(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("outside secret", encoding="utf-8")

    link_path = kb / "link.txt"
    try:
        link_path.symlink_to(secret)
    except OSError:
        pytest.skip("Symlink creation not permitted in this Windows environment")

    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "sym_vs", collection_name="sym_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    with pytest.raises(ValueError, match="[Ss]ymlink"):
        load_document(link_path, base_dir=kb)
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        rag.save_and_index_upload("link.txt", b"overwrite attempt")
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        rag.delete_document("link.txt", delete_file=True)

    assert secret.read_text(encoding="utf-8") == "outside secret"


def test_partial_obsolete_delete_failure_restores_previous_version(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    doc_path = kb / "policy.md"
    doc_path.write_text("Version one about correlation and causation.", encoding="utf-8")

    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "part_vs", collection_name="part_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    rag.ingest_document(doc_path)
    original_ids = store.get_source_ids("policy.md")
    assert len(original_ids) == 1

    # Simulate partial obsolete-chunk deletion failure: delete_ids actually deletes
    # the old ID and then raises an error mid-cleanup!
    doc_path.write_text("Version two about outliers and IQR.", encoding="utf-8")
    wrapped_store = MagicMock(wraps=store)
    calls = {"count": 0}

    def _partial_delete_ids(ids):
        calls["count"] += 1
        store.delete_ids(ids)
        if calls["count"] == 1:
            raise RAGError("Simulated failure after partial obsolete-chunk deletion")

    wrapped_store.delete_ids.side_effect = _partial_delete_ids
    rag_partial = RAGService(vector_store=wrapped_store, embedding_client=embedder, knowledge_base_dir=kb)

    with pytest.raises(RAGError, match="previous version restored"):
        rag_partial.ingest_document(doc_path)

    # Snapshot restoration must have recovered the original version and removed the new version
    assert store.get_source_ids("policy.md") == original_ids
    hits = rag.retrieve("correlation causation", top_k=1)
    assert "Version one" in hits[0].text


def test_delete_document_reports_disk_unlink_inconsistency(tmp_path, monkeypatch):
    kb = tmp_path / "kb"
    kb.mkdir()
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "del_vs", collection_name="del_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    rag.save_and_index_upload("notes.txt", b"Some reference notes.")
    assert (kb / "notes.txt").exists()

    # Path traversal rejected BEFORE touching ChromaDB
    with pytest.raises(ValueError, match="outside knowledge base"):
        rag.delete_document("../notes.txt", delete_file=True)
    assert store.count() == 1

    # Simulate unlink failure after ChromaDB delete succeeds -> must raise explicit RAGError
    from pathlib import Path

    real_unlink = Path.unlink

    def _fail_unlink(self, *args, **kwargs):
        if self.name == "notes.txt":
            raise PermissionError("File is locked")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    with pytest.raises(RAGError, match="could not be removed"):
        rag.delete_document("notes.txt", delete_file=True)
    assert store.count() == 0


def test_upload_rollback_restores_vectors_after_post_mutation_failure(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "mut_vs", collection_name="mut_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    rag.save_and_index_upload("guide.md", b"Original guide about correlation.")
    original_ids = store.get_source_ids("guide.md")
    assert len(original_ids) == 1

    # Simulate a failure AFTER new chunks were already committed to ChromaDB
    def _mutate_then_fail(doc, force=False):
        from src.rag.chunking import chunk_document

        new_chunks = chunk_document(doc, include_hash_in_id=True)
        new_embs = embedder.embed_documents([c.text for c in new_chunks])
        store.upsert_chunks(new_chunks, new_embs)
        store.delete_ids(original_ids)
        raise RAGError("Post-mutation failure during indexing")

    rag_failing = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)
    rag_failing._index_document = _mutate_then_fail  # type: ignore[method-assign]

    with pytest.raises(RAGError, match="Post-mutation failure"):
        rag_failing.save_and_index_upload("guide.md", b"New guide that fails after vector mutation.")

    # BOTH disk file AND vector store must match the original version (no new chunks left active)
    assert (kb / "guide.md").read_text(encoding="utf-8") == "Original guide about correlation."
    assert store.get_source_ids("guide.md") == original_ids
    hits = rag.retrieve("correlation", top_k=1)
    assert "Original guide" in hits[0].text


def test_ingest_directory_rejects_external_and_allows_nested_subdir(tmp_path):
    kb = tmp_path / "kb"
    nested = kb / "statistics"
    nested.mkdir(parents=True)
    (nested / "basics.md").write_text("Median resists outliers.", encoding="utf-8")

    external = tmp_path / "external"
    external.mkdir()
    (external / "outside.txt").write_text("Should never be ingested.", encoding="utf-8")

    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "dir_vs", collection_name="dir_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    with pytest.raises(ValueError, match="outside knowledge base"):
        rag.ingest_directory(external)
    assert store.count() == 0

    summary = rag.ingest_directory(nested)
    assert summary["documents_found"] == 1
    assert summary["indexed"] == 1
    assert store.list_sources() == ["basics.md"]


def test_restore_records_verifies_snapshot_integrity(tmp_path):
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "verify_vs", collection_name="verify_kb")

    # Incomplete snapshot length mismatch fails immediately
    with pytest.raises(RAGError, match="incomplete snapshot"):
        store.restore_records(
            {
                "ids": ["id1"],
                "documents": [],
                "metadatas": [],
                "embeddings": [],
            }
        )

    # Simulate verification mismatch (missing ID / bad dimension after upsert)
    fake_collection = MagicMock()
    fake_collection.get.return_value = {
        "ids": ["id1"],
        "documents": ["doc text"],
        "metadatas": [{"source": "a.txt"}],
        "embeddings": [[0.1, 0.2]],  # wrong dimension (expected 3)
    }
    store._collection = fake_collection  # type: ignore[assignment]

    with pytest.raises(RAGError, match="embedding dimension mismatch"):
        store.restore_records(
            {
                "ids": ["id1"],
                "documents": ["doc text"],
                "metadatas": [{"source": "a.txt"}],
                "embeddings": [[0.1, 0.2, 0.3]],
            }
        )


def test_upload_surfaces_explicit_rollback_failure_with_original_cause(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    embedder, _ = _make_mock_embedder()
    store = ChromaKnowledgeStore(persist_directory=tmp_path / "rbfail_vs", collection_name="rbfail_kb")
    rag = RAGService(vector_store=store, embedding_client=embedder, knowledge_base_dir=kb)

    rag.save_and_index_upload("doc.md", b"Initial version.")

    # Force indexing failure AND vector rollback failure
    failing_store = MagicMock(wraps=store)
    failing_store.restore_records.side_effect = RAGError("Vector restore verification failed")
    failing_embedder = MagicMock()
    orig_err = RAGError("Primary embedding failure")
    failing_embedder.embed_documents.side_effect = orig_err

    rag_rb_fail = RAGService(
        vector_store=failing_store,
        embedding_client=failing_embedder,
        knowledge_base_dir=kb,
    )

    with pytest.raises(RAGError, match="vector rollback failed") as exc_info:
        rag_rb_fail.save_and_index_upload("doc.md", b"Updated version.")

    assert "rollback was incomplete" in str(exc_info.value)
    assert exc_info.value.__cause__ is orig_err


def test_shared_rag_service_reuse_and_consistent_tool_registration(tmp_path, monkeypatch):
    from src.ui.pages import _get_cached_rag_service, resolve_rag_service

    vec_dir = tmp_path / "shared_vs"
    monkeypatch.setenv("VECTOR_STORE_PATH", str(vec_dir))
    _get_cached_rag_service.clear()

    # Both calls return the exact same cached RAGService instance (no duplicate init)
    service_1, warn_1 = resolve_rag_service()
    service_2, warn_2 = resolve_rag_service()
    assert service_1 is not None
    assert warn_1 is None and warn_2 is None
    assert service_1 is service_2

    # retrieve_knowledge is registered even when the collection is EMPTY
    registry = get_default_tool_registry(rag_service=service_1)
    assert "retrieve_knowledge" in registry.list_tool_names()

    df = pd.DataFrame({"x": [1, 2, 3]})
    empty_res = registry.execute("retrieve_knowledge", {"query": "correlation"}, df)
    assert empty_res["status"] == "ok"
    assert empty_res["result"]["result_count"] == 0

    # Indexing via a service pointing at the same persistent path is observed by the shared service
    kb = tmp_path / "shared_kb"
    kb.mkdir()
    embedder, _ = _make_mock_embedder()
    writer_rag = RAGService(
        vector_store=service_1.vector_store,
        embedding_client=embedder,
        knowledge_base_dir=kb,
    )
    writer_rag.save_and_index_upload("shared_doc.md", b"Median is robust to outliers.")

    service_1._embedding_client = embedder
    indexed_res = registry.execute("retrieve_knowledge", {"query": "median outliers"}, df)
    assert indexed_res["status"] == "ok"
    assert indexed_res["result"]["result_count"] == 1
    assert indexed_res["result"]["results"][0]["filename"] == "shared_doc.md"

    # Existing analysis tools still work when NO RAG service is provided
    no_rag_registry = get_default_tool_registry(rag_service=None)
    assert "retrieve_knowledge" not in no_rag_registry.list_tool_names()
    assert no_rag_registry.execute("get_duplicate_analysis", {}, df)["status"] == "ok"


def test_resolve_rag_service_logs_error_and_hides_secret(monkeypatch, caplog):
    from src.ui.pages import _get_cached_rag_service, resolve_rag_service

    secret = "SUPER_SECRET_RAG_KEY_456"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    _get_cached_rag_service.clear()

    def _boom(persist_dir, collection_name):
        raise RuntimeError(f"ChromaDB locked (key={secret})")

    monkeypatch.setattr("src.ui.pages._get_cached_rag_service", _boom)
    with caplog.at_level("WARNING"):
        service, warning = resolve_rag_service()

    assert service is None
    assert warning is not None
    assert "temporarily unavailable" in warning.lower()
    assert secret not in warning
    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text
