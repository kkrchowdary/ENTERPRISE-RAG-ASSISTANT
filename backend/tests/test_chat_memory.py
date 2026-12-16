from uuid import uuid4

import pytest
from langchain_core.messages import AIMessageChunk, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import visualise


@pytest.mark.asyncio
async def test_follow_up_uses_last_three_complete_turns_for_both_models(monkeypatch):
    monkeypatch.setattr(visualise, "visualise_graph", lambda *_: None)
    from app.agents import graph as chat_graph

    searches: list[list[str]] = []
    answer_prompts: list[list[str]] = []

    class Agent:
        async def astream(self, inputs, *_args, **_kwargs):
            searches.append([message["content"] for message in inputs["messages"]])
            yield "updates", {"tools": {"messages": [
                ToolMessage(content="Test context", name="current_time", tool_call_id="test"),
            ]}}

    class AnswerModel:
        async def astream(self, messages):
            answer_prompts.append([message.text for message in messages[1:-1]])
            yield AIMessageChunk(content=f"Final answer {len(answer_prompts)}")

    monkeypatch.setattr(chat_graph, "create_agent", lambda **_: Agent())
    monkeypatch.setattr(chat_graph, "get_chat_model", AnswerModel)
    graph = chat_graph.builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}}

    await graph.ainvoke({"question": "First question"}, config)
    await graph.ainvoke({"question": "Second question"}, config)
    await graph.ainvoke({"question": "Third question"}, config)
    await graph.ainvoke({"question": "Fourth question"}, config)
    events = [event async for event in graph.astream(
        {"question": "What about next week?"}, config, stream_mode="custom"
    )]
    await graph.ainvoke(
        {"question": "Separate chat"}, {"configurable": {"thread_id": str(uuid4())}}
    )

    assert searches[-3:] == [
        [
            "First question", "Final answer 1", "Second question", "Final answer 2",
            "Third question", "Final answer 3", "Fourth question",
        ],
        [
            "Second question", "Final answer 2", "Third question", "Final answer 3",
            "Fourth question", "Final answer 4", "What about next week?",
        ],
        ["Separate chat"],
    ]
    assert answer_prompts == [search[:-1] for search in searches]
    assert any(event == {"type": "token", "text": "Final answer 5"} for event in events)
