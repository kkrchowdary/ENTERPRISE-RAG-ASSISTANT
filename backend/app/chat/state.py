from typing import Literal, TypedDict

from app.schemas.chat import ChatResponse, Source


class ChatMessage(TypedDict):
    """Representation of a single chat message with a role and content."""
    role: Literal["user", "assistant"]
    content: str


class RAGState(TypedDict, total=False):
    """State container for the RAG agent, holding the question, chat history, tool results, sources, context availability, and response."""
    question: str
    history: list[ChatMessage]
    tool_results: list[dict]
    direct_answer: str
    weather_error: str
    sources: list[Source]
    has_context: bool
    response: ChatResponse