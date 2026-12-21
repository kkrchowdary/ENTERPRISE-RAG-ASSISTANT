"""Call the local weather-only MCP server over stdio."""

import json
import sys
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.exceptions import ToolError


async def call_weather(name: str, arguments: dict[str, Any]) -> str:
    """Start an isolated server for one weather call and return its JSON result."""
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "app.weather_mcp"],
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    async with Client(transport) as client:
        try:
            result = await client.call_tool(name, arguments)
        except ToolError as exc:
            raise RuntimeError(f"Weather MCP tool failed: {exc}") from exc
        if result.structured_content is None:
            raise RuntimeError("Weather MCP tool returned no structured result")
        return json.dumps(result.structured_content, ensure_ascii=False)
