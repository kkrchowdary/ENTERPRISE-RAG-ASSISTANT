from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

INDEX_LOCK_KEY = 435981203014


@asynccontextmanager
async def index_operation_lock(connection: AsyncConnection):
    try:
        await connection.execute(
            text("SELECT pg_advisory_lock(:key)"), {"key": INDEX_LOCK_KEY}
        )
        yield
        unlocked = await connection.scalar(
            text("SELECT pg_advisory_unlock(:key)"), {"key": INDEX_LOCK_KEY}
        )
        if not unlocked:
            raise RuntimeError("Index operation lock was lost")
    except BaseException:
        await connection.invalidate()
        raise


async def index_is_valid(connection: AsyncConnection) -> bool | None:
    return await connection.scalar(text(
        "SELECT indisvalid FROM pg_catalog.pg_index "
        "WHERE indexrelid = to_regclass('ix_rag_chunk_v2_embedding_hnsw')"
    ))


async def create_indexes(connection: AsyncConnection, *, concurrently: bool = False) -> None:
    """Create the chunk embedding HNSW index if it does not exist.

    Args:
        connection: Database connection used to execute the DDL.
    """
    valid = await index_is_valid(connection)
    if valid is True:
        return
    if valid is False:
        await delete_indexes(connection, concurrently=concurrently)
    modifier = "CONCURRENTLY " if concurrently else ""
    await connection.execute(text(
        f"CREATE INDEX {modifier}IF NOT EXISTS ix_rag_chunk_v2_embedding_hnsw "
        "ON rag_chunk_v2 USING hnsw (embedding vector_cosine_ops)"
    ))
    if await index_is_valid(connection) is not True:
        raise RuntimeError("HNSW index is missing or invalid after creation")


async def delete_indexes(connection: AsyncConnection, *, concurrently: bool = True) -> None:
    modifier = "CONCURRENTLY " if concurrently else ""
    await connection.execute(text(
        f"DROP INDEX {modifier}IF EXISTS ix_rag_chunk_v2_embedding_hnsw"
    ))
