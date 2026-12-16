from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection


async def create_indexes(connection: AsyncConnection) -> None:
    """Create the chunk embedding HNSW index if it does not exist.

    Args:
        connection: Database connection used to execute the DDL.
    """
    await connection.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_rag_chunk_v2_embedding_hnsw "
        "ON rag_chunk_v2 USING hnsw (embedding vector_cosine_ops)"
    ))
