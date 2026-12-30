import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from redis.asyncio import Redis
from sqlalchemy.engine import make_url

from app.api.v1.routes import chat, documents, health, indexes
from app.core.config import get_settings
from app.core.logging import RequestLoggingMiddleware, configure_logging, log_operation
from app.core.rate_limit import ChatRateLimitMiddleware
from app.core.tracing import create_tracing_client
from app.database.connection import dispose_database, initialize_database

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and chat checkpoint tables before serving requests.

    Args:
        app: FastAPI application whose lifespan is being managed.

    Yields:
        Control to the application while it serves requests.
    """
    rate_limit_redis = None
    tracing_client = None
    try:
        with log_operation(logger, "application.startup"):
            await initialize_database()
            settings = get_settings()
            db_url = make_url(settings.database_url).set(drivername="postgresql")
            app.state.chat_rate_limit_per_minute = settings.chat_rate_limit_per_minute
            if settings.chat_rate_limit_per_minute:
                rate_limit_redis = Redis.from_url(
                    settings.redis_url, socket_connect_timeout=2, socket_timeout=2
                )
                await rate_limit_redis.ping()
            app.state.rate_limit_redis = rate_limit_redis
            tracing_client = create_tracing_client(settings)
            app.state.tracing_public_key = (
                settings.langfuse_public_key if tracing_client is not None else None
            )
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
            try:
                # Sends pending LangSmith runs; no-op when LANGSMITH_TRACING is off.
                wait_for_all_tracers()
                if tracing_client is not None:
                    tracing_client.flush()
            finally:
                try:
                    if rate_limit_redis is not None:
                        await rate_limit_redis.aclose()
                finally:
                    await dispose_database()


app = FastAPI(title="RAG Assistant", lifespan=lifespan)
app.add_middleware(ChatRateLimitMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(indexes.router)