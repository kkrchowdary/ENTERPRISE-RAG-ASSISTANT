import asyncio
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row


@asynccontextmanager
async def chat_lock(thread_id: UUID | None, app: FastAPI):
    if thread_id is None:
        yield None
        return
    while True:
        async with app.state.chat_slots:
            async with await AsyncConnection[DictRow].connect(
                app.state.chat_db_url,
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
            ) as connection:
                cursor = await connection.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
                    (str(thread_id),),
                )
                result = await cursor.fetchone()
                if result is None:
                    raise RuntimeError("Chat lock query returned no result")
                if result["acquired"]:
                    # Checkpoints must use the session that owns the lock.
                    yield AsyncPostgresSaver(connection)
                    return
        await asyncio.sleep(0.1)
