import asyncio
import sys

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def main():
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        print("Tools:", [tool.name for tool in tools])

        result = await client.call_tool("greet", {"name": "koteswar"})
        print("Result:", result.content[0].text)


asyncio.run(main())