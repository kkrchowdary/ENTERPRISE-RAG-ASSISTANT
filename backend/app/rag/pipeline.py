import asyncio
import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Required, TypedDict
from uuid import UUID

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.core.logging import log_operation
from app.rag.chunking import get_splitter
from app.rag.loaders import LoaderOrchestrator
from app.rag.vector_store import embed_documents, lookup_upload, store_documents
from app.visualise import visualise_graph

logger = logging.getLogger(__name__)


class InvalidDocumentError(ValueError):
    pass


def load_source(filename: str, content: bytes) -> tuple[list[Document], int | None, str]:
    """Extract documents from an uploaded file.

    Args:
        filename: Original filename, used to select the loader and label sources.
        content: Uploaded file bytes.

    Returns:
        Extracted documents, PDF page count if applicable, and loader class name.

    Raises:
        InvalidDocumentError: If the file extension is unsupported.
    """
    suffix = Path(filename).suffix.lower()
    loader = LoaderOrchestrator()
    if suffix.lstrip(".") not in loader.loaders:
        raise InvalidDocumentError(f"Unsupported file type: {suffix or '(none)'}")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"upload{suffix}"
        path.write_bytes(content)
        try:
            documents = loader.load_file(str(path))
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError("Text files must use UTF-8 encoding") from exc
    for document in documents:
        document.metadata["source"] = filename
    page_count = len(documents) if suffix == ".pdf" else None
    return documents, page_count, loader.loaders[suffix.lstrip(".")].__name__


def split_source(documents: list[Document]) -> list[Document]:
    """Split documents and discard chunks without text.

    Args:
        documents: Extracted documents to split.

    Returns:
        Nonblank document chunks.

    Raises:
        InvalidDocumentError: If no nonblank chunks are extracted.
    """
    chunks = get_splitter().split_documents(documents)
    if not chunks or not any(chunk.page_content.strip() for chunk in chunks):
        raise InvalidDocumentError("File contains no extractable text")
    return [chunk for chunk in chunks if chunk.page_content.strip()]


def load_chunks(filename: str, content: bytes) -> tuple[list[Document], int | None, str]:
    """Load an uploaded file and split its text into chunks.

    Args:
        filename: Original filename used to select the loader.
        content: Uploaded file bytes.

    Returns:
        Nonblank chunks, PDF page count if applicable, and loader class name.

    Raises:
        InvalidDocumentError: If the file type is unsupported or no text is found.
    """
    documents, page_count, extractor = load_source(filename, content)
    return split_source(documents), page_count, extractor


class IngestionState(TypedDict, total=False):
    filename: Required[str]
    content: Required[bytes]
    documents: list[Document]
    page_count: int | None
    extractor: str
    chunks: list[Document]
    vectors: list[list[float]]
    document_id: UUID
    chunk_count: int
    idempotency_key: str | None
    content_hash: str | None


async def load_node(state: IngestionState) -> dict:
    """Load the uploaded content from ingestion state.

    Args:
        state: State containing the uploaded filename and bytes.

    Returns:
        State updates for extracted documents, page count, and extractor.
    """
    with log_operation(logger, "ingestion.load"):
        documents, page_count, extractor = await asyncio.to_thread(
            load_source, state["filename"], state["content"]
        )
    return {"documents": documents, "page_count": page_count, "extractor": extractor}


async def chunk_node(state: IngestionState) -> dict:
    """Split extracted documents in ingestion state.

    Args:
        state: State containing extracted documents.

    Returns:
        A state update containing nonblank chunks.

    Raises:
        RuntimeError: If documents are missing from the state.
        InvalidDocumentError: If the documents produce no nonblank chunks.
    """
    documents = state.get("documents")
    if documents is None:
        raise RuntimeError("Documents are missing from ingestion state")
    with log_operation(logger, "ingestion.split"):
        chunks = await asyncio.to_thread(split_source, documents)
    logger.info("ingestion.chunks", extra={"chunk_count": len(chunks)})
    return {"chunks": chunks}


async def embed_node(state: IngestionState) -> dict:
    """Embed the chunks in ingestion state.

    Args:
        state: State containing chunks to embed.

    Returns:
        A state update containing one vector per chunk.

    Raises:
        RuntimeError: If chunks are missing from the state.
    """
    chunks = state.get("chunks")
    if chunks is None:
        raise RuntimeError("Chunks are missing from ingestion state")
    return {"vectors": await embed_documents(chunks)}


async def index_node(state: IngestionState) -> dict:
    """Store the uploaded original and its embedded chunks.

    Args:
        state: State containing upload data, chunks, vectors, and extractor.

    Returns:
        State updates with the stored document ID and chunk count.

    Raises:
        RuntimeError: If required indexing data is missing from the state.
    """
    chunks = state.get("chunks")
    vectors = state.get("vectors")
    extractor = state.get("extractor")
    if chunks is None or vectors is None or extractor is None:
        raise RuntimeError("Required indexing data is missing from ingestion state")
    document_id, chunk_count = await store_documents(
        chunks, vectors, filename=state["filename"],
        content=state["content"], page_count=state.get("page_count"), extractor=extractor,
        idempotency_key=state.get("idempotency_key"), content_hash=state.get("content_hash"),
    )
    return {"document_id": document_id, "chunk_count": chunk_count}


ingestion_builder = StateGraph(IngestionState)

ingestion_builder.add_node("load", load_node)
ingestion_builder.add_node("split", chunk_node)
ingestion_builder.add_node("embed", embed_node)
ingestion_builder.add_node("store", index_node)

ingestion_builder.add_edge(START, "load")
ingestion_builder.add_edge("load", "split")
ingestion_builder.add_edge("split", "embed")
ingestion_builder.add_edge("embed", "store")
ingestion_builder.add_edge("store", END)
ingestion_graph = ingestion_builder.compile()
visualise_graph("ingestion", ingestion_graph.get_graph())

workflow_builder = StateGraph(IngestionState)
workflow_builder.add_node("ingestion", ingestion_graph)
workflow_builder.add_edge(START, "ingestion")
workflow_builder.add_edge("ingestion", END)
workflow = workflow_builder.compile()


async def ingest(
    filename: str, content: bytes, idempotency_key: str | None = None,
) -> tuple[UUID, int]:
    """Ingest an upload, reusing an existing result for a matching key.

    Args:
        filename: Original uploaded filename.
        content: Uploaded file bytes.
        idempotency_key: Optional client key used to deduplicate the upload.

    Returns:
        The stored document ID and number of chunks.
    """
    with log_operation(logger, "ingestion"):
        key = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest() if idempotency_key else None
        content_hash = await asyncio.to_thread(lambda: hashlib.sha256(content).hexdigest()) if key else None
        if key and content_hash:
            existing = await lookup_upload(key, filename, content_hash)
            if existing is not None:
                return existing
        result = await workflow.ainvoke({
            "filename": filename, "content": content,
            "idempotency_key": key, "content_hash": content_hash,
        })
        return result["document_id"], result["chunk_count"]