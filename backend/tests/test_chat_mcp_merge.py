from unittest.mock import patch

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

with patch("app.visualise.visualise_graph"):
    from app.chat import graph as chat_graph

from app.chat import weather_client
from app.chat.weather_client import WeatherServiceError
from app.weather_mcp import mcp


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.asyncio
async def test_weather_server_tools_and_validation():
    async with Client(mcp) as client:
        tools = await client.list_tools()
        assert {tool.name for tool in tools} == {
            "get_weather", "get_weather_forecast", "get_forecast",
        }
        with pytest.raises(ToolError, match="City must contain"):
            await client.call_tool("get_weather", {"city": " "})


@pytest.mark.asyncio
async def test_greeting_without_tool(monkeypatch):
    model = ToolCallingModel(responses=[AIMessage(content="Hello!")])
    monkeypatch.setattr(chat_graph, "get_chat_model", lambda: model)

    state = await chat_graph.graph.ainvoke({"question": "Hi"})

    assert state["response"].answer == "Hello!"
    assert state["response"].sources == []


@pytest.mark.asyncio
async def test_weather_failure_does_not_stop_other_tools(monkeypatch):
    async def unavailable(*args):
        raise WeatherServiceError("The weather service is unavailable.")

    model = ToolCallingModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "get_weather", "args": {"city": "Hyderabad"}, "id": "call-1"},
            {"name": "current_time", "args": {"timezone": "UTC"}, "id": "call-2"},
        ]),
        AIMessage(content="Weather unavailable; time is available."),
        AIMessage(content="The current time is available."),
    ])
    monkeypatch.setattr(weather_client, "call_weather", unavailable)
    monkeypatch.setattr(chat_graph, "get_chat_model", lambda: model)

    state = await chat_graph.graph.ainvoke({"question": "Weather in Hyderabad and time in UTC?"})

    assert "weather service is unavailable" in state["response"].answer
    assert "current time is available" in state["response"].answer
    assert any(item["tool"] == "current_time" for item in state["tool_results"])
