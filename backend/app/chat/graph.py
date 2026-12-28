import json
import logging
import os
from datetime import datetime

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.chat.state import ChatMessage, RAGState
from app.chat.tools import current_time, get_weather, get_weather_forecast, search_documents
from app.core.logging import log_operation
from app.llm.model import get_chat_model
from app.llm.prompts import ANSWER_PROMPT, SYSTEM_PROMPT
from app.schemas.chat import ChatResponse, Source
from app.visualise import visualise_graph

from dotenv import load_dotenv
load_dotenv()

NO_CONTEXT = "I could not find relevant information in the uploaded documents."
logger = logging.getLogger(__name__)
KNOWN_TOOLS = {"search_documents", "get_weather", "get_weather_forecast", "current_time"}

HISTORY_TURN_LIMIT = int(os.getenv("HISTORY_LIMIT", 3))
if HISTORY_TURN_LIMIT < 1:
    raise ValueError("HISTORY_LIMIT must be a positive number of turns")


def recent_history(history: list[ChatMessage]) -> list[ChatMessage]:
    """Return the most recent chat history up to the defined turn limit.

    Args:
        history: Full chat history as a list of ChatMessage dictionaries.

    Returns:
        A list of the most recent ChatMessage dictionaries within the turn limit.
    """
    recent = history[-2 * HISTORY_TURN_LIMIT:]
    # Older checkpoints may start with an answer left by the former message cap.
    return recent[1:] if recent and recent[0]["role"] == "assistant" else recent


class ReasoningFilter:
    def __init__(self) -> None:
        """Initialize an empty buffer for streamed reasoning markers."""
        self.pending = ""
        self.closing: str | None = None

    def feed(self, text: str, final: bool = False) -> str:
        """Remove tagged reasoning from a stream fragment.

        Args:
            text: Next fragment of model output.
            final: Whether this is the last fragment; defaults to False.

        Returns:
            Visible text outside ``think`` and ``analysis`` tags.
        """
        self.pending += text
        output = ""
        while self.pending:
            markers = [self.closing] if self.closing else ["<think>", "<analysis>"]
            positions = [(self.pending.find(marker), marker) for marker in markers]
            positions = [(index, marker) for index, marker in positions if index >= 0]
            if positions:
                index, marker = min(positions)
                if self.closing is None:
                    output += self.pending[:index]
                    self.closing = "</think>" if marker == "<think>" else "</analysis>"
                else:
                    self.closing = None
                self.pending = self.pending[index + len(marker):]
                continue
            keep = 0 if final else max(
                (length for marker in markers for length in range(1, len(marker))
                    if self.pending.endswith(marker[:length])),
                default=0,
            )
            if self.closing is None:
                output += self.pending[:-keep] if keep else self.pending
            self.pending = self.pending[-keep:] if keep else ""
            break
        return output


async def rag_agent(state: RAGState) -> RAGState:
    """Run the tool-using agent and collect its context and sources.

    Args:
        state: Graph state containing the user's question.

    Returns:
        State updates with tool results, sources, and context availability.

    Raises:
        RuntimeError: If a tool fails or the agent produces no visible answer.
    """
    with log_operation(logger, "agent"):
        writer = get_stream_writer()
        agent = create_agent(
            model=get_chat_model(),
            tools=[search_documents, get_weather, get_weather_forecast, current_time],
            system_prompt=SYSTEM_PROMPT.format(
                current_datetime=datetime.now().astimezone().isoformat()
            ),
        )
        tool_messages: list[ToolMessage] = []
        final_message: AIMessage | None = None
        messages: list[AnyMessage] = [
            HumanMessage(content=message["content"])
            if message["role"] == "user" else AIMessage(content=message["content"])
            for message in recent_history(state.get("history", []))
        ]
        messages.append(HumanMessage(content=state["question"]))
        async for mode, update in agent.astream(
            {"messages": messages},
            {"recursion_limit": 20},
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                message, _ = update
                if isinstance(message, AIMessageChunk):
                    reasoning = message.additional_kwargs.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        writer({"type": "reasoning", "stage": "agent", "text": reasoning})
                continue
            if not isinstance(update, dict):
                continue
            for node in update.values():
                for message in node.get("messages", []):
                    if isinstance(message, AIMessage):
                        final_message = message
                        for call in message.tool_calls:
                            name = call["name"] if call["name"] in KNOWN_TOOLS else "unknown"
                            logger.info("agent.tool_started", extra={"tool": name})
                            writer({"type": "tool_start", "tool": call["name"]})
                    elif isinstance(message, ToolMessage):
                        name = message.name if message.name in KNOWN_TOOLS else "unknown"
                        if message.status == "error":
                            logger.error("agent.tool_failed", extra={"tool": name})
                            if message.name not in {"get_weather", "get_weather_forecast"}:
                                raise RuntimeError(f"Tool failed: {message.name}")
                        else:
                            logger.info("agent.tool_completed", extra={"tool": name})
                        writer({"type": "tool_end", "tool": message.name})
                        tool_messages.append(message)
        if not tool_messages:
            answer = (
                ReasoningFilter().feed(final_message.text, final=True)
                if final_message is not None and not final_message.tool_calls else ""
            )
            if not answer.strip():
                logger.error("agent.empty_answer")
                raise RuntimeError("The chat model returned no visible answer")
            writer({"type": "sources", "sources": []})
            return {
                "direct_answer": answer,
                "weather_error": "",
                "tool_results": [],
                "sources": [],
                "has_context": False,
            }
        documents = [
            document
            for message in tool_messages if message.name == "search_documents"
            if isinstance(message.artifact, list)
            for document in message.artifact
            if isinstance(document, Document)
        ]
        sources = list(dict.fromkeys(
            (
                str(doc.metadata.get("source", "unknown")),
                doc.metadata.get("page"),
                doc.metadata.get("document_id"),
            )
            for doc in documents
        ))
        source_models = [
            Source(source=source, page=page, document_id=document_id)
            if document_id is not None else Source(source=source, page=page)
            for source, page, document_id in sources
        ]
        logger.info("agent.context", extra={"source_count": len(source_models)})
        writer({
            "type": "sources",
            "sources": [source.model_dump(exclude_unset=True) for source in source_models],
        })
        weather_errors = [
            str(message.content) for message in tool_messages
            if message.status == "error"
        ]
        successful_tools = [message for message in tool_messages if message.status != "error"]
        return {
            "weather_error": "\n".join(dict.fromkeys(weather_errors)),
            "tool_results": [
                {"tool": message.name, "status": message.status, "content": message.content}
                for message in tool_messages
            ],
            "sources": source_models,
            "has_context": bool(documents) or any(
                message.name in {"get_weather", "get_weather_forecast", "current_time"}
                for message in successful_tools
            ),
            "direct_answer": (
                "\n".join(dict.fromkeys(weather_errors))
                if weather_errors and not successful_tools
                else ReasoningFilter().feed(final_message.text, final=True).strip()
                if (documents or successful_tools)
                and final_message is not None and not final_message.tool_calls
                else ""
            ),
        }


async def generate_answer(state: RAGState) -> RAGState:
    """Stream an answer using the agent's tool results.

    Args:
        state: Graph state containing the question, context, and sources.

    Returns:
        A state update containing the chat response.

    Raises:
        RuntimeError: If the model produces no visible answer.
    """
    with log_operation(logger, "answer.generate"):
        writer = get_stream_writer()
        if direct_answer := state.get("direct_answer"):
            writer({"type": "token", "text": direct_answer})
            return complete_turn(
                state, ChatResponse(answer=direct_answer, sources=state.get("sources", []))
            )
        weather_error = state.get("weather_error", "")
        if not state["has_context"]:
            logger.info("answer.no_context")
            answer = f"{weather_error}\n\n{NO_CONTEXT}" if weather_error else NO_CONTEXT
            writer({"type": "token", "text": answer})
            return complete_turn(state, ChatResponse(answer=answer, sources=[]))
        prompt = ANSWER_PROMPT.format_messages(
            current_datetime=datetime.now().astimezone().isoformat(),
            question=state["question"],
            history=recent_history(state.get("history", [])),
            tool_results=json.dumps(state["tool_results"], ensure_ascii=False),
        )
        reasoning_filter = ReasoningFilter()
        parts = []
        if weather_error:
            writer({"type": "token", "text": f"{weather_error}\n\n"})
        async for chunk in get_chat_model().astream(prompt):
            reasoning = chunk.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                writer({"type": "reasoning", "stage": "answer", "text": reasoning})
            text = reasoning_filter.feed(chunk.text)
            if text:
                parts.append(text)
                writer({"type": "token", "text": text})
        text = reasoning_filter.feed("", final=True)
        if text:
            parts.append(text)
            writer({"type": "token", "text": text})
        answer = "".join(parts)
        if not answer.strip():
            logger.error("answer.empty")
            raise RuntimeError("The chat model returned no answer")
        if weather_error:
            answer = f"{weather_error}\n\n{answer}"
        return complete_turn(state, ChatResponse(answer=answer, sources=state["sources"]))


def complete_turn(state: RAGState, response: ChatResponse) -> RAGState:
    if "question" not in state:
        raise ValueError("Chat state is missing the question")
    history: list[ChatMessage] = [
        *state.get("history", []),
        {"role": "user", "content": state["question"]},
        {"role": "assistant", "content": response.answer},
    ]
    return {"response": response, "history": recent_history(history)}


builder = StateGraph(RAGState)
builder.add_node("rag_agent", rag_agent)
builder.add_node("generate_answer", generate_answer)
builder.add_edge(START, "rag_agent")
builder.add_edge("rag_agent", "generate_answer")
builder.add_edge("generate_answer", END)
graph = builder.compile()
visualise_graph("chat", graph.get_graph())


async def answer_question(
    question: str, workflow: CompiledStateGraph = graph, config: RunnableConfig | None = None
) -> ChatResponse:
    """Run the chat graph for a question and return its response.

    Args:
        question: User question passed to the graph.
        workflow: Stateless or checkpointed chat graph.
        config: Optional thread configuration for checkpointed chat.

    Returns:
        The graph's answer and sources.
    """
    with log_operation(logger, "chat.workflow"):
        result = await workflow.ainvoke({"question": question}, config)
        return result["response"]
