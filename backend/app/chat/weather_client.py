"""Call the local weather-only MCP server over HTTP."""

import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport, ClientTransport
from fastmcp.exceptions import ToolError
from httpx2 import RequestError
from langchain_core.tools import ToolException
from mcp import MCPError


class WeatherServiceError(ToolException):
    """A weather request could not be completed."""


async def call_weather(name: str, arguments: dict[str, Any]) -> str:
    """Call the weather server and return its JSON result."""
    # transport = StdioTransport(
    #     command=sys.executable,
    #     args=["-m", "app.weather_mcp"],
    #     cwd=str(Path(__file__).resolve().parents[2]),
    # )
    # async with Client(transport) as client:
    async with AsyncExitStack() as stack:
        try:
            client = await stack.enter_async_context(Client("http://127.0.0.1:8001/mcp"))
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
