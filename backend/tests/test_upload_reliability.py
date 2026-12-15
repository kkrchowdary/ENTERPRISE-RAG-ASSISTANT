import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4, uuid5

import pytest
from langchain_core.documents import Document

from app.rag import pipeline, vector_store


def test_concurrent_idempotent_uploads_and_conflicts(monkeypatch, tmp_path):
    async def run():
        locks = {}
        stored = []
        statements = []

        class Transaction:
            def __init__(self, session):
                self.session = session

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                if exc_type is None and self.session.pending is not None:
                    stored.append(self.session.pending)
                for lock in reversed(self.session.locks):
                    lock.release()

        class Session:
            def __init__(self):
                self.locks = []
                self.pending = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def begin(self):
                return Transaction(self)

            async def execute(self, statement):
                statements.append(str(statement))
                if "pg_advisory_xact_lock" in str(statement):
                    key = statement.compile().params["key"]
                    lock = locks.setdefault(key, asyncio.Lock())
                    await lock.acquire()
                    self.locks.append(lock)

            async def scalar(self, statement):
                if "rag_collection.embedding_model" in str(statement):
                    return "model"
                if "rag_document.idempotency_key" in str(statement):
                    key = statement.compile().params["idempotency_key_1"]
                    return next((row for row in stored if row.idempotency_key == key), None)
                raise AssertionError(str(statement))

            def add(self, document):
                self.pending = document

        settings = SimpleNamespace(
            embeddings_model="model", collection_name="collection", documents_dir=tmp_path
        )
        monkeypatch.setattr(vector_store, "get_settings", lambda: settings)
        monkeypatch.setattr(vector_store, "get_session_factory", lambda: Session)
        chunks = [
            Document(page_content="one", metadata={"source": "same.txt"}),
            Document(page_content="two", metadata={"source": "same.txt"}),
        ]
        vectors = [[float(i)] * 384 for i in (1, 2)]

        async def upload(content=b"original", key="same-key"):
            return await vector_store.store_documents(
                chunks, vectors, filename="same.txt", content=content, page_count=None,
                extractor="TextLoader", idempotency_key=key,
            )

        first, retry = await asyncio.gather(upload(), upload())
        assert first == retry
        assert sum("SET TRANSACTION ISOLATION LEVEL READ COMMITTED" in sql
                   for sql in statements) == 2
        assert len(stored) == 1
        document = stored[0]
        assert [chunk.id for chunk in document.chunks] == [
            uuid5(document.id, "0"), uuid5(document.id, "1")
        ]
        assert all(chunk.metadata_json["document_id"] == str(document.id)
                   for chunk in document.chunks)
        assert [chunk.embedding for chunk in document.chunks] == vectors
        assert len(list(tmp_path.iterdir())) == 1
        with pytest.raises(vector_store.IdempotencyConflictError):
            await upload(content=b"different")
        distinct = await upload(key=None)
        assert distinct[0] != first[0]
        assert len(stored) == 2

    asyncio.run(run())


def test_replay_skips_extraction_and_preserves_original_count(monkeypatch):
    document_id = uuid4()
    seen = []

    async def lookup(key, filename, content_hash):
        seen.append((key, filename, content_hash))
        return document_id, 7

    class Workflow:
        async def ainvoke(self, state):
            pytest.fail("A completed upload must not be reprocessed")

    monkeypatch.setattr(pipeline, "lookup_upload", lookup)
    monkeypatch.setattr(pipeline, "workflow", Workflow())
    assert asyncio.run(pipeline.ingest("doc.txt", b"data", "retry-key")) == (document_id, 7)
    assert seen == [(
        hashlib.sha256(b"retry-key").hexdigest(), "doc.txt", hashlib.sha256(b"data").hexdigest()
    )]


@pytest.mark.parametrize("committed", [True, False])
def test_reconciliation_deletes_only_uncommitted_original(monkeypatch, tmp_path, committed):
    document_id = uuid4()
    original = tmp_path / "original.txt"
    original.write_bytes(b"data")
    statements = []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def begin(self):
            return self

        async def execute(self, statement):
            statements.append(str(statement))

        async def scalar(self, statement):
            return document_id if committed else None

    monkeypatch.setattr(vector_store, "get_session_factory", lambda: Session)
    asyncio.run(vector_store.reconcile_original(document_id, str(original), 42))
    assert any("pg_advisory_xact_lock" in statement for statement in statements)
    assert original.exists() is committed


def test_failed_original_write_removes_only_new_partial_file(monkeypatch, tmp_path):
    document_id = uuid4()
    existing = tmp_path / "existing.txt"
    existing.write_bytes(b"keep")
    open_file = Path.open

    class BrokenFile:
        def __init__(self, path):
            self.file = open_file(path, "xb")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.file.close()

        def write(self, content):
            self.file.write(content[:1])
            raise OSError("disk failure")

    monkeypatch.setattr(
        Path, "open", lambda path, mode, *args, **kwargs: (
            BrokenFile(path) if mode == "xb" else open_file(path, mode, *args, **kwargs)
        )
    )
    with pytest.raises(OSError, match="disk failure"):
        vector_store.save_original(tmp_path, document_id, ".txt", b"data")
    assert not (tmp_path / f"{document_id}.txt").exists()
    assert existing.read_bytes() == b"keep"


def test_unavailable_database_preserves_original_after_commit_error(monkeypatch, tmp_path, caplog):
    class Transaction:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            raise RuntimeError("commit failed")

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def begin(self):
            return Transaction()

        async def execute(self, statement):
            pass

        async def scalar(self, statement):
            return "model"

        def add(self, document):
            pass

    async def unavailable(*args):
        raise OSError("database unavailable")

    monkeypatch.setattr(vector_store, "get_settings", lambda: SimpleNamespace(
        embeddings_model="model", collection_name="collection", documents_dir=tmp_path
    ))
    monkeypatch.setattr(vector_store, "get_session_factory", lambda: Session)
    monkeypatch.setattr(vector_store, "reconcile_original", unavailable)
    with pytest.raises(RuntimeError, match="commit failed"):
        asyncio.run(vector_store.store_documents(
            [Document(page_content="data")], [[1.0] * 384], filename="file.txt",
            content=b"data", page_count=None, extractor="TextLoader",
        ))
    assert len(list(tmp_path.iterdir())) == 1
    assert "vector_store.reconcile_failed" in caplog.text
