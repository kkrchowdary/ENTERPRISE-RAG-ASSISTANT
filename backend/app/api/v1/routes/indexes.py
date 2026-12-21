from fastapi import APIRouter, Response

from app.database.connection import get_engine
from app.database.indexes import create_indexes, delete_indexes, index_operation_lock

router = APIRouter()


@router.post("/indexes", status_code=204)
async def create_index() -> Response:
    async with get_engine().connect() as connection:
        connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
        async with index_operation_lock(connection):
            await create_indexes(connection, concurrently=True)
    return Response(status_code=204)


@router.delete("/indexes", status_code=204)
async def delete_index() -> Response:
    async with get_engine().connect() as connection:
        connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
        async with index_operation_lock(connection):
            await delete_indexes(connection)
    return Response(status_code=204)
