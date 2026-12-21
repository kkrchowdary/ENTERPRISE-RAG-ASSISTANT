import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app import visualise
from app.chat import lock
from app.core.logging import error_details


@pytest.fixture
def fake_chat_connections(monkeypatch):
    locks = {}

    class Connection:
        def __class_getitem__(cls, _item):
            return cls

        def __init__(self):
            self.acquired = None
            self.closed = False

        @classmethod
        async def connect(cls, *_args, **_kwargs):
            return cls()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            await self.disconnect()

        async def disconnect(self):
            self.closed = True
            if self.acquired:
                self.acquired.release()
                self.acquired = None

        async def execute(self, statement, parameters=()):
            if self.closed:
                raise ConnectionError("connection lost")
            if "pg_try_advisory_lock" in statement:
                entry = locks.setdefault(parameters[0], asyncio.Lock())
                acquired = not entry.locked()
                if acquired:
                    await entry.acquire()
                    self.acquired = entry
                return SimpleNamespace(fetchone=lambda: _row(acquired))
            return None

    async def _row(acquired):
        return {"acquired": acquired}

    monkeypatch.setattr(lock, "AsyncConnection", Connection)
    monkeypatch.setattr(lock, "AsyncPostgresSaver", lambda connection: SimpleNamespace(conn=connection))
    return SimpleNamespace(state=SimpleNamespace(chat_db_url="test", chat_slots=asyncio.Semaphore(15)))


@pytest.mark.asyncio
async def test_chat_lock_serializes_same_thread_without_blocking_others(fake_chat_connections):
    app = fake_chat_connections
    thread_id = uuid4()
    entered = asyncio.Event()
    release = asyncio.Event()
    second_entered = asyncio.Event()

    async def first():
        async with lock.chat_lock(thread_id, app):
            entered.set()
            await release.wait()

    async def second():
        async with lock.chat_lock(thread_id, app):
            second_entered.set()

    first_task = asyncio.create_task(first())
    await entered.wait()
    second_task = asyncio.create_task(second())
    await asyncio.sleep(0.02)
    assert not second_entered.is_set()
    async with lock.chat_lock(uuid4(), app):
        assert not second_entered.is_set()
    release.set()
    await asyncio.wait_for(asyncio.gather(first_task, second_task), 1)
    assert second_entered.is_set()


@pytest.mark.asyncio
async def test_lost_lock_session_cannot_write_checkpoints(fake_chat_connections):
    app = fake_chat_connections
    thread_id = uuid4()
    async with lock.chat_lock(thread_id, app) as first:
        await first.conn.disconnect()
        async with lock.chat_lock(thread_id, app) as second:
            await second.conn.execute("checkpoint write")
            with pytest.raises(ConnectionError, match="connection lost"):
                await first.conn.execute("checkpoint write")


@pytest.mark.asyncio
async def test_threaded_workflow_uses_lock_checkpointer(monkeypatch, fake_chat_connections):
    monkeypatch.setattr(visualise, "visualise_graph", lambda *_: None)
    from app.api.v1.routes import chat
    from app.schemas.chat import ChatRequest

    thread_id = uuid4()
    workflow = object()
    used = []
    monkeypatch.setattr(
        chat.builder, "compile",
        lambda *, checkpointer: used.append(checkpointer) or workflow,
    )
    async with lock.chat_lock(thread_id, fake_chat_connections) as checkpointer:
        result, config = chat.chat_workflow(
            ChatRequest(question="question", thread_id=thread_id), checkpointer
        )
        assert result is workflow
        assert used == [checkpointer]
        assert config == {"configurable": {"thread_id": str(thread_id)}}


@pytest.mark.asyncio
async def test_index_routes_use_concurrent_ddl_and_autocommit(monkeypatch):
    from app.api.v1.routes import indexes

    statements = []
    options = []
    validity = False

    class Connection:
        async def execution_options(self, **kwargs):
            options.append(kwargs)
            return self

        async def execute(self, statement, _parameters=None):
            nonlocal validity
            statements.append(str(statement))
            if str(statement).startswith("DROP INDEX"):
                validity = None
            elif str(statement).startswith("CREATE INDEX"):
                validity = True

        async def scalar(self, statement, _parameters=None):
            if "pg_advisory_unlock" in str(statement):
                return True
            return validity

    class Engine:
        @asynccontextmanager
        async def connect(self):
            yield Connection()

    monkeypatch.setattr(indexes, "get_engine", Engine)
    app = FastAPI()
    app.include_router(indexes.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post("/indexes")).status_code == 204
        assert validity is True
        assert (await client.delete("/indexes")).status_code == 204
    assert options == [{"isolation_level": "AUTOCOMMIT"}] * 2
    assert validity is None
    assert statements == [
        "SELECT pg_advisory_lock(:key)",
        "DROP INDEX CONCURRENTLY IF EXISTS ix_rag_chunk_v2_embedding_hnsw",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_rag_chunk_v2_embedding_hnsw "
        "ON rag_chunk_v2 USING hnsw (embedding vector_cosine_ops)",
        "SELECT pg_advisory_lock(:key)",
        "DROP INDEX CONCURRENTLY IF EXISTS ix_rag_chunk_v2_embedding_hnsw",
    ]


@pytest.mark.asyncio
async def test_startup_repairs_invalid_index():
    from app.database.indexes import create_indexes

    class Connection:
        valid = False
        statements = []

        async def scalar(self, _statement):
            return self.valid

        async def execute(self, statement):
            self.statements.append(str(statement))
            if str(statement).startswith("CREATE INDEX"):
                self.valid = True

    connection = Connection()
    await create_indexes(connection)
    assert connection.statements[0] == "DROP INDEX IF EXISTS ix_rag_chunk_v2_embedding_hnsw"
    assert connection.valid is True


@pytest.mark.asyncio
async def test_index_creation_rejects_an_invalid_result():
    from app.database.indexes import create_indexes

    class Connection:
        async def scalar(self, _statement):
            return False

        async def execute(self, _statement):
            pass

    with pytest.raises(RuntimeError, match="missing or invalid"):
        await create_indexes(Connection(), concurrently=True)


@pytest.mark.asyncio
async def test_index_lock_invalidates_connection_after_failure():
    from app.database.indexes import index_operation_lock

    class Connection:
        invalidated = False

        async def execute(self, *_args):
            pass

        async def invalidate(self):
            self.invalidated = True

    connection = Connection()
    with pytest.raises(RuntimeError, match="build failed"):
        async with index_operation_lock(connection):
            raise RuntimeError("build failed")
    assert connection.invalidated


def test_error_details_include_safe_diagnostics_without_exception_text():
    request = httpx.Request("GET", "https://example.test/secret")
    response = httpx.Response(503, request=request)
    cause = httpx.HTTPStatusError("sensitive content", request=request, response=response)
    error = RuntimeError("private document text")
    error.__cause__ = cause
    assert error_details(error) == {
        "error_type": "RuntimeError",
        "error_cause": "HTTPStatusError",
        "status_code": 503,
    }


@pytest.mark.asyncio
async def test_missing_tool_call_logs_a_specific_safe_reason(monkeypatch, caplog):
    monkeypatch.setattr(visualise, "visualise_graph", lambda *_: None)
    from app.chat import graph

    class Agent:
        async def astream(self, *_args, **_kwargs):
            if False:
                yield None

    monkeypatch.setattr(graph, "create_agent", lambda **_: Agent())
    monkeypatch.setattr(graph, "get_chat_model", lambda: None)
    with pytest.raises(RuntimeError, match="did not call a tool"):
        await graph.graph.ainvoke({"question": "private question"})
    assert "agent.no_tool_called" in caplog.text
    assert "private question" not in caplog.text


@pytest.mark.asyncio
async def test_stream_keeps_lock_until_graph_is_closed(monkeypatch):
    monkeypatch.setattr(visualise, "visualise_graph", lambda *_: None)
    from app.api.v1.routes import chat
    from app.schemas.chat import ChatRequest

    held = False
    graph_closed = False

    @asynccontextmanager
    async def fake_lock(_thread_id, _app):
        nonlocal held
        held = True
        try:
            yield
        finally:
            assert graph_closed
            held = False

    class Graph:
        async def astream(self, *_args, **_kwargs):
            nonlocal graph_closed
            try:
                yield {"type": "token", "text": "answer"}
            finally:
                assert held
                graph_closed = True

    class Request:
        app = object()

        async def is_disconnected(self):
            return False

    monkeypatch.setattr(chat, "chat_lock", fake_lock)
    monkeypatch.setattr(chat, "chat_workflow", lambda *_: (Graph(), None))
    events = chat.stream_events("question", ChatRequest(question="question"), Request())
    assert "token" in await anext(events)
    await events.aclose()
    assert graph_closed and not held
