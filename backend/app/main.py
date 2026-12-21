import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.engine import make_url

from app.api.v1.routes import chat, documents, health, indexes
from app.core.config import get_settings
from app.core.logging import RequestLoggingMiddleware, configure_logging, log_operation
from app.database.connection import dispose_database, initialize_database

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the database and keep the chat checkpointer open while serving.

    Args:
        app: FastAPI application whose lifespan is being managed.

    Yields:
        Control to the application while it serves requests.
    """
    try:
        with log_operation(logger, "application.startup"):
            await initialize_database()
            db_url = make_url(get_settings().database_url).set(drivername="postgresql")
        async with AsyncPostgresSaver.from_conn_string(
            db_url.render_as_string(hide_password=False)
        ) as checkpointer:
            with log_operation(logger, "chat.memory.setup"):
                await checkpointer.setup()
        app.state.chat_db_url = db_url.render_as_string(hide_password=False)
        app.state.chat_slots = asyncio.Semaphore(15)
        yield
    finally:
        with log_operation(logger, "application.shutdown"):
            await dispose_database()


app = FastAPI(title="RAG Assistant", lifespan=lifespan)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(indexes.router)