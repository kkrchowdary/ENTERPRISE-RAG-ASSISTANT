"""Call the configured weather-only MCP server over HTTP."""

import json
from contextlib import AsyncExitStack
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
from httpx2 import RequestError
from langchain_core.tools import ToolException
from mcp import MCPError

from app.core.config import get_settings


class WeatherServiceError(ToolException):
    """A weather request could not be completed."""


async def call_weather(name: str, arguments: dict[str, Any]) -> str:
    """Call the weather server and return its JSON result."""
    async with AsyncExitStack() as stack:
        try:
            client = await stack.enter_async_context(Client(get_settings().weather_mcp_url))
        except (RuntimeError, RequestError, TimeoutError, MCPError) as exc:
            raise WeatherServiceError("The weather service is unavailable.") from exc
        try:
            result = await client.call_tool(name, arguments)
        except ToolError as exc:
            raise WeatherServiceError(f"Unable to get weather: {exc}") from exc
        except (RuntimeError, RequestError, TimeoutError, MCPError) as exc:
            raise WeatherServiceError("The weather service is unavailable.") from exc
        if result.structured_content is None:
            raise WeatherServiceError("The weather service returned an invalid response.")
        return json.dumps(result.structured_content, ensure_ascii=False)
