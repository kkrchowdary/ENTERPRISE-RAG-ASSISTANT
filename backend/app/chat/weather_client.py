import json
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError


async def call_weather(name: str, arguments: dict[str, Any]) -> str:
    """Call a weather MCP tool and return its result as JSON."""
    async with Client("http://127.0.0.1:8001/mcp") as client:
        try:
            result = await client.call_tool(name, arguments)
        except ToolError as exc:
            raise RuntimeError(f"Weather MCP tool failed: {exc}") from exc

        if result.structured_content is None:
            raise RuntimeError("Weather MCP tool returned no structured result")

        return json.dumps(result.structured_content, ensure_ascii=False)