import asyncio
import json
import logging
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.agents.graph import answer_question, graph
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter()
logger = logging.getLogger(__name__)


def validated_question(request: ChatRequest) -> str:
    """Return the stripped question or reject a blank request.

    Args:
        request: Chat request containing the question.

    Returns:
        The question with surrounding whitespace removed.

    Raises:
        HTTPException: If the question is blank.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be blank")
    return question


def chat_workflow(
    body: ChatRequest, request: Request
) -> tuple[CompiledStateGraph, RunnableConfig | None]:
    if body.thread_id is None:
        return graph, None
    config: RunnableConfig = {"configurable": {"thread_id": str(body.thread_id)}}
    return request.app.state.chat_graph, config


@router.post("/chat", response_model=ChatResponse, response_model_exclude_unset=True)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Answer a validated chat request.

    Args:
        body: Chat request containing the question and optional thread ID.
        request: HTTP request used to access the checkpointed workflow.

    Returns:
        The answer and its sources.
    """
    question = validated_question(body)
    workflow, config = chat_workflow(body, request)
    return await answer_question(question, workflow, config)


async def stream_events(question: str, body: ChatRequest, request: Request):
    """Yield server-sent graph events until completion or disconnection.

    Args:
        question: Validated question to pass to the graph.
        body: Chat request containing the optional thread ID.
        request: HTTP request used to detect client disconnection.

    Yields:
        Server-sent event strings, including completion or error events.
    """
    start = time.perf_counter()
    logger.info("stream.started")
    events = None
    try:
        workflow, config = chat_workflow(body, request)
        events = workflow.astream({"question": question}, config, stream_mode="custom")
        async for event in events:
            if await request.is_disconnected():
                logger.info("stream.disconnected", extra={
                    "duration_ms": round((time.perf_counter() - start) * 1000, 2)
                })
                return
            yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        if not await request.is_disconnected():
            logger.info("stream.completed", extra={
                "duration_ms": round((time.perf_counter() - start) * 1000, 2)
            })
            yield 'event: done\ndata: {"type":"done"}\n\n'
        else:
            logger.info("stream.disconnected", extra={
                "duration_ms": round((time.perf_counter() - start) * 1000, 2)
            })
    except asyncio.CancelledError:
        logger.info("stream.cancelled", extra={
            "duration_ms": round((time.perf_counter() - start) * 1000, 2)
        })
        raise
    except GeneratorExit:
        logger.info("stream.closed", extra={
            "duration_ms": round((time.perf_counter() - start) * 1000, 2)
        })
        raise
    except Exception as exc:
        logger.error("stream.failed", extra={
            "duration_ms": round((time.perf_counter() - start) * 1000, 2),
            "error_type": type(exc).__name__,
        })
        if not await request.is_disconnected():
            yield 'event: error\ndata: {"type":"error","message":"Chat failed; check server logs."}\n\n'
    finally:
        if events is not None:
            try:
                await events.aclose()
            except Exception as exc:
                logger.error("stream.cleanup_failed", extra={"error_type": type(exc).__name__})
                raise


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Create a server-sent event stream for a chat question.

    Args:
        body: Chat request containing the question.
        request: HTTP request used to detect client disconnection.

    Returns:
        A streaming response with caching and proxy buffering disabled.
    """
    question = validated_question(body)
    return StreamingResponse(
        stream_events(question, body, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )