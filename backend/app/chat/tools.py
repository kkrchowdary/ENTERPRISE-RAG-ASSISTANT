import json
import logging
from datetime import datetime

from langchain_core.documents import Document
from langchain_core.tools import tool

from app.chat.weather_client import call_weather
from app.core.logging import log_operation
from app.rag.retriever import search

logger = logging.getLogger(__name__)

@tool(response_format="content_and_artifact")
async def search_documents(query: str) -> tuple[str, list[Document]]:
    """Search uploaded documents for information relevant to a question.

    Args:
        query: Question or search text used to retrieve document chunks.

    Returns:
        A JSON description of the chunks and the original document objects.
    """
    with log_operation(logger, "tool.document_search"):
        documents = await search(query)
        content = json.dumps([
            {"source": doc.metadata.get("source"), "page": doc.metadata.get("page"),
                "text": doc.page_content,
             **{key: doc.metadata[key] for key in ("document_id", "chunk_id", "chunk_index")
                if key in doc.metadata}}
            for doc in documents
        ], ensure_ascii=False)
        return content, documents


@tool
async def current_time() -> str:
    """Get the current server date and time with timezone."""
    with log_operation(logger, "tool.current_time"):
        return datetime.now().astimezone().isoformat()


@tool
async def get_weather(city: str) -> str:
    """Get current temperature and wind for a city using the weather MCP server.

    Args:
        city: City name, containing 1 to 100 characters after trimming.

    Returns:
        JSON containing the matched location, current weather, and units.

    Raises:
        WeatherServiceError: If the request is invalid or the service fails.
    """
    with log_operation(logger, "tool.weather"):
        return await call_weather("get_weather", {"city": city})


get_weather.handle_tool_error = True


@tool
async def get_weather_forecast(city: str, days: int = 3) -> str:
    """Get a daily weather forecast for a city for 1 to 7 days.

    Args:
        city: City name, containing 1 to 100 characters after trimming.
        days: Number of forecast days, including today, from 1 to 7.
    """
    with log_operation(logger, "tool.weather_forecast"):
        return await call_weather("get_weather_forecast", {"city": city, "days": days})


get_weather_forecast.handle_tool_error = True
