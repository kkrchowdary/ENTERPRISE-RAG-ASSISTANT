import json
import logging
from datetime import datetime

import httpx
from langchain_core.documents import Document
from langchain_core.tools import tool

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
    """Get current temperature and wind for a city using Open-Meteo.

    Args:
        city: City name, containing 1 to 100 characters after trimming.

    Returns:
        JSON containing the matched location, current weather, and units.

    Raises:
        ValueError: If the city is invalid or no location is found.
    """
    with log_operation(logger, "tool.weather"):
<<<<<<< Updated upstream
        city = city.strip()
        if not city or len(city) > 100:
            raise ValueError("City must contain 1 to 100 characters")
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1},
            )
            response.raise_for_status()
            locations = response.json().get("results", [])
            if not locations:
                raise ValueError(f"No location found for {city}")
            location = locations[0]
            response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": "temperature_2m,wind_speed_10m",
                    "timezone": "auto",
                },
            )
            response.raise_for_status()
            forecast = response.json()
        return json.dumps({
            "location": location["name"],
            "country": location.get("country"),
            "timezone": forecast["timezone"],
            "current": forecast["current"],
            "units": forecast["current_units"],
        })
=======
        from app.chat.weather_client import call_weather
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
        from app.chat.weather_client import call_weather
        return await call_weather("get_weather_forecast", {"city": city, "days": days})


get_weather_forecast.handle_tool_error = True
>>>>>>> Stashed changes
