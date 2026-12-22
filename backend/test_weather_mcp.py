import asyncio

from fastmcp import Client
from fastmcp.exceptions import ToolError


async def main():
    async with Client("http://127.0.0.1:8001/mcp") as client:
        tools = await client.list_tools()
        print("Available tools:", [tool.name for tool in tools])

        result = await client.call_tool("get_weather", {"city": "Hyderabad"})
        print("Weather:", result.structured_content)

        try:
            await client.call_tool("get_weather", {"city": " "})
        except ToolError as exc:
            print("Expected validation error:", exc)
        else:
            raise AssertionError("An empty city should fail")


if __name__ == "__main__":
    asyncio.run(main())