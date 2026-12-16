from typing import Literal, TypedDict

from app.schemas.chat import ChatResponse, Source


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class RAGState(TypedDict, total=False):
    question: str
    history: list[ChatMessage]
    tool_results: list[dict]
    sources: list[Source]
    has_context: bool
    response: ChatResponse