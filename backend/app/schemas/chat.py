from pydantic import UUID4, BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: UUID4 | None = None


class Source(BaseModel):
    source: str
    page: int | None = None
    document_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]