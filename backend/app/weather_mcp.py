"""Weather-only MCP server. Run with ``python -m app.weather_mcp``."""

import asyncio
import math
import os
import re
from typing import Any

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

mcp = FastMCP("Weather", version="1.0.0")
READ_ONLY = ToolAnnotations(read_only_hint=True)
TRANSIENT_STATUSES = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


async def _get(client: httpx.AsyncClient, url: str, params: dict[str, Any]) -> dict[str, Any]:
    """Retry only transient GET failures, with bounded exponential backoff."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in TRANSIENT_STATUSES or attempt == MAX_ATTEMPTS - 1:
                raise
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
            if attempt == MAX_ATTEMPTS - 1:
                raise
        await asyncio.sleep(0.25 * 2**attempt)
    raise AssertionError("unreachable")


async def _weather(city: str, days: int | None = None) -> dict[str, Any]:
    city = city.strip()
    if not city or len(city) > 100:
        raise ToolError("City must contain 1 to 100 characters")
    if days is not None and not 1 <= days <= 7:
        raise ToolError("Days must be between 1 and 7")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            locations = (await _get(
                client, "https://geocoding-api.open-meteo.com/v1/search",
                {"name": city, "count": 1},
            )).get("results", [])
            if not locations:
                raise ToolError(f"No location found for {city}")
            location = locations[0]
            params: dict[str, Any] = {
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "timezone": "auto",
            }
            if days is None:
                params["current"] = "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
            else:
                params["daily"] = (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,wind_speed_10m_max"
                )
                params["forecast_days"] = days
            data = await _get(client, "https://api.open-meteo.com/v1/forecast", params)
    except httpx.HTTPError as exc:
        raise ToolError("Weather service request failed") from exc
    result = {
        "location": location["name"],
        "country": location.get("country"),
        "timezone": data["timezone"],
    }
    if days is None:
        result.update(current=data["current"], units=data["current_units"])
    else:
        result.update(daily=data["daily"], units=data["daily_units"])
    return result


@mcp.tool(annotations=READ_ONLY)
async def get_weather(city: str) -> dict[str, Any]:
    """Get current temperature and wind for a city using Open-Meteo."""
    return await _weather(city)


@mcp.tool(annotations=READ_ONLY)
async def get_weather_forecast(city: str, days: int = 3) -> dict[str, Any]:
    """Get a daily weather forecast for a city for 1 to 7 days, including today."""
    return await _weather(city, days)


@mcp.tool(annotations=READ_ONLY)
async def get_forecast(
    latitude: float,
    longitude: float,
    hourly: str = "temperature_2m",
    models: str = "gfs_seamless",
) -> dict[str, Any]:
    """Fetch hourly forecasts for coordinates and selected Open-Meteo models."""
    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ToolError("Latitude must be between -90 and 90")
    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ToolError("Longitude must be between -180 and 180")
    for name, value in (("hourly", hourly), ("models", models)):
        if not value or len(value) > 512 or not re.fullmatch(r"[a-z0-9_,]+", value):
            raise ToolError(f"Invalid {name} list")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            return await _get(client, "https://api.open-meteo.com/v1/forecast", {
                "latitude": latitude, "longitude": longitude,
                "hourly": hourly, "models": models,
            })
    except httpx.HTTPError as exc:
        raise ToolError("Weather service request failed") from exc


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=os.getenv("WEATHER_MCP_HOST", "127.0.0.1"),
        port=8001,
        path="/mcp",
        host_origin_protection=True,
        allowed_hosts=["weather-mcp"],
    )