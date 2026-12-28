import asyncio
import hashlib
import logging
import math
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from langchain_core.documents import Document
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import log_operation
from app.database.connection import get_session_factory
from app.database.models import Chunk, Collection, StoredDocument
from app.llm.embeddings import get_embeddings, validate_embedding_inputs

logger = logging.getLogger(__name__)


class IdempotencyConflictError(ValueError):
    pass


async def find_existing_upload(
    session: AsyncSession, key: str, filename: str, content_hash: str,
) -> tuple[UUID, int] | None:
    """Find a previously stored upload matching an idempotency key.

    Args:
        session: Database session used for the lookup.
        key: Hashed idempotency key.
        filename: Expected original filename.
        content_hash: Expected SHA-256 digest of the upload.

    Returns:
        The document ID and chunk count, or None if the key is not stored.

    Raises:
        IdempotencyConflictError: If the key belongs to a different upload.
        RuntimeError: If the stored chunk count is invalid.
    """
    existing = await session.scalar(
        select(StoredDocument).where(
            StoredDocument.collection_name == get_settings().collection_name,
            StoredDocument.idempotency_key == key,
        )
    )
    if existing is None:
        return None
    metadata = existing.metadata_json or {}
    if existing.name != filename or metadata.get("content_hash") != content_hash:
        raise IdempotencyConflictError("Idempotency key was already used for a different upload")
    count = metadata.get("chunk_count")
    if not isinstance(count, int) or count < 1:
        raise RuntimeError("Stored upload has invalid chunk count")
    return existing.id, count


async def lookup_upload(key: str, filename: str, content_hash: str) -> tuple[UUID, int] | None:
    """Look up an idempotent upload using a new database session.

    Args:
        key: Hashed idempotency key.
        filename: Expected original filename.
        content_hash: Expected SHA-256 digest of the upload.

    Returns:
        The document ID and chunk count, or None if no upload exists.

    Raises:
        IdempotencyConflictError: If the key belongs to a different upload.
        RuntimeError: If the stored chunk count is invalid.
    """
    async with get_session_factory()() as session:
        return await find_existing_upload(session, key, filename, content_hash)


def save_original(directory: Path, document_id: UUID, extension: str, content: bytes) -> str:
    """Write an original upload without overwriting an existing file.

    Args:
        directory: Directory in which to save the upload.
        document_id: ID used as the filename stem.
        extension: Filename suffix to append to the ID.
        content: Original file bytes.

    Returns:
        The absolute path to the saved file.

    Raises:
        OSError: If the file cannot be created or written.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document_id}{extension}"
    created = False
    try:
        with path.open("xb") as file:
            created = True
            file.write(content)
    except OSError:
        if created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("vector_store.partial_original_cleanup_failed")
        raise
    return str(path)


async def reconcile_original(document_id: UUID, path: str, lock_id: int) -> None:
    """Delete an original file if its database record was not committed.

    Args:
        document_id: ID of the document whose record is checked.
        path: Path to the original file.
        lock_id: Advisory lock used to wait for the writer.
    """
    async with get_session_factory()() as session:
        async with session.begin():
            # Wait for the writer, then start a fresh snapshot even at repeatable-read isolation.
            await session.execute(text("SELECT pg_advisory_xact_lock(:key)").bindparams(key=lock_id))
        async with session.begin():
            existing = await session.scalar(
                select(StoredDocument.id).where(StoredDocument.id == document_id)
            )
            if existing is None:
                await asyncio.to_thread(Path(path).unlink, missing_ok=True)


def valid_vectors(documents: list[Document], vectors: list[list[float]]) -> bool:
    """Check that every document has a finite 384-dimensional vector.

    Args:
        documents: Nonempty collection of document chunks.
        vectors: Candidate embeddings aligned with the chunks.

    Returns:
        True if the chunks and vectors are nonempty, aligned, and valid.
    """
    return bool(documents) and len(vectors) == len(documents) and all(
        len(vector) == 384 and all(math.isfinite(value) for value in vector)
        for vector in vectors
    )


def prepare_chunks(
    document_id: UUID, documents: list[Document], vectors: list[list[float]],
) -> tuple[list[Chunk], list[float]]:
    """Prepare database chunks and calculate their mean embedding.

    Args:
        document_id: Parent document ID used to derive chunk IDs.
        documents: Document chunks to store.
        vectors: Embeddings aligned with the chunks.

    Returns:
        Prepared chunk records and the mean document embedding.

    Raises:
        ValueError: If chunks and vectors are empty, invalid, or misaligned.
    """
    if not valid_vectors(documents, vectors):
        raise ValueError("Document chunks and embeddings must be nonempty and aligned")
    document_embedding = [
        math.fsum(values) / len(vectors) for values in zip(*vectors, strict=True)
    ]
    chunks = []
    for index, (doc, vector) in enumerate(zip(documents, vectors, strict=True)):
        chunk_id = uuid5(document_id, str(index))
        chunk_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
        metadata = {
            **doc.metadata, "document_id": str(document_id), "chunk_id": str(chunk_id),
            "chunk_index": index, "chunk_type": "text", "content_hash": chunk_hash,
        }
        chunks.append(Chunk(
            id=chunk_id, content=doc.page_content, metadata_json=metadata,
            embedding=vector, chunk_index=index, chunk_type="text",
            content_hash=chunk_hash,
        ))
    return chunks, document_embedding


async def embed_documents(documents: list[Document]) -> list[list[float]]:
    """Embed document chunks after checking the model's input limit.

    Args:
        documents: Nonempty document chunks to embed.

    Returns:
        One 384-dimensional vector per chunk.

    Raises:
        ValueError: If there are no chunks or the resulting vectors are invalid.
        EmbeddingInputTooLong: If a chunk exceeds the model's token limit.
    """
    if not documents:
        raise ValueError("Document must contain at least one extractable chunk")
    with log_operation(logger, "embedding.documents"):
        embeddings = await asyncio.to_thread(get_embeddings)
        await asyncio.to_thread(validate_embedding_inputs, embeddings, documents)
        vectors = await embeddings.aembed_documents([doc.page_content for doc in documents])
        if not await asyncio.to_thread(valid_vectors, documents, vectors):
            raise ValueError("The embedding model must return one 384-dimensional vector per chunk")
        return vectors


async def store_documents(
    documents: list[Document], vectors: list[list[float]], *, filename: str, content: bytes,
    page_count: int | None, extractor: str, idempotency_key: str | None = None,
    content_hash: str | None = None,
) -> tuple[UUID, int]:
    """Store an original upload and its embedded chunks transactionally.

    Args:
        documents: Nonempty chunks to store.
        vectors: Embeddings aligned with the chunks.
        filename: Original upload filename.
        content: Original upload bytes.
        page_count: PDF page count, or None when not applicable.
        extractor: Name of the loader used to extract the upload.
        idempotency_key: Optional hashed key for deduplicating retries.
        content_hash: Optional precomputed SHA-256 digest of the upload.

    Returns:
        The stored or previously existing document ID and chunk count.

    Raises:
        ValueError: If vectors are invalid or the collection model differs.
        IdempotencyConflictError: If the key belongs to a different upload.
    """
    document_id = uuid4()
    chunks, document_embedding = await asyncio.to_thread(
        prepare_chunks, document_id, documents, vectors
    )
    settings = get_settings()
    content_hash = content_hash or await asyncio.to_thread(
        lambda: hashlib.sha256(content).hexdigest()
    )
    document_lock = int.from_bytes(
        hashlib.sha256(b"document:" + document_id.bytes).digest()[:8], "big", signed=True
    )
    storage_path: str | None = None
    with log_operation(logger, "vector_store.write"):
        try:
            async with get_session_factory()() as session, session.begin():
                if idempotency_key is not None:
                    await session.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
                await session.execute(
                    insert(Collection)
                    .values(name=settings.collection_name, embedding_model=settings.embeddings_model)
                    .on_conflict_do_nothing(index_elements=[Collection.name])
                )
                model = await session.scalar(
                    select(Collection.embedding_model).where(Collection.name == settings.collection_name)
                )
                if model != settings.embeddings_model:
                    raise ValueError("Collection uses a different embedding model; choose a new collection")
                if idempotency_key is not None:
                    lock_bytes = hashlib.sha256(
                        (settings.collection_name + ":" + idempotency_key).encode("utf-8")
                    ).digest()[:8]
                    lock_id = int.from_bytes(lock_bytes, "big", signed=True)
                    await session.execute(text("SELECT pg_advisory_xact_lock(:key)").bindparams(key=lock_id))
                    existing = await find_existing_upload(session, idempotency_key, filename, content_hash)
                    if existing is not None:
                        return existing
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(:key)").bindparams(key=document_lock)
                )
                extension = Path(filename).suffix.lower()
                save_task = asyncio.create_task(asyncio.to_thread(
                    save_original, settings.documents_dir, document_id, extension, content
                ))
                # The worker must finish before cancellation can safely reconcile its file.
                try:
                    storage_path = await asyncio.shield(save_task)
                except asyncio.CancelledError:
                    while True:
                        try:
                            storage_path = await asyncio.shield(save_task)
                            break
                        except asyncio.CancelledError:
                            if save_task.cancelled():
                                raise RuntimeError("Original upload write was interrupted")
                            continue
                    raise
                document = StoredDocument(
                    id=document_id, collection_name=settings.collection_name, name=filename,
                    extension=extension, storage_path=storage_path, page_count=page_count,
                    idempotency_key=idempotency_key,
                    size_bytes=len(content), embedding=document_embedding,
                    extractor=extractor, metadata_json={
                        "content_hash": content_hash,
                        "embedding_model": settings.embeddings_model, "chunk_count": len(chunks),
                        "name": filename, "extension": extension, "size_bytes": len(content),
                        "page_count": page_count, "extractor": extractor,
                    },
                    chunks=chunks,
                )
                session.add(document)
        except (Exception, asyncio.CancelledError):
            if storage_path is not None:
                try:
                    await asyncio.wait_for(
                        reconcile_original(document_id, storage_path, document_lock), timeout=10
                    )
                except Exception:
                    logger.exception("vector_store.reconcile_failed; original was retained")
            raise
        logger.info("vector_store.inserted", extra={"chunk_count": len(documents)})
        return document_id, len(documents)


async def add_documents(
    documents: list[Document], *, filename: str, content: bytes,
    page_count: int | None, extractor: str,
) -> UUID:
    """Embed and store chunks together with their original upload.

    Args:
        documents: Document chunks to embed and store.
        filename: Original upload filename.
        content: Original upload bytes.
        page_count: PDF page count, or None when not applicable.
        extractor: Name of the loader used to extract the upload.

    Returns:
        The stored document ID.
    """
    vectors = await embed_documents(documents)
    document_id, _ = await store_documents(
        documents, vectors, filename=filename, content=content,
        page_count=page_count, extractor=extractor,
    )
    return document_id


if __name__ == "__main__":
    # Preview: create tables/index, then load -> chunk -> embed -> store every file in DOCUMENTS_DIR
    from sqlalchemy import func

    from app.database.connection import dispose_database, initialize_database
    from app.rag.loaders import LoaderOrchestrator
    from app.rag.pipeline import load_chunks

    async def main() -> None:
        """Ingest supported files in the configured directory and print totals."""
        await initialize_database()
        folder = get_settings().documents_dir.resolve()
        supported = LoaderOrchestrator().loaders
        paths = await asyncio.to_thread(lambda: sorted(folder.rglob("*")))
        for path in paths:
            if not path.is_file() or path.suffix.lstrip(".").lower() not in supported:
                continue
            content = await asyncio.to_thread(path.read_bytes)
            digest = await asyncio.to_thread(lambda: hashlib.sha256(content).hexdigest())
            async with get_session_factory()() as session:
                seen = await session.scalar(
                    select(StoredDocument.id)
                    .where(
                        StoredDocument.collection_name == get_settings().collection_name,
                        StoredDocument.metadata_json["content_hash"].astext == digest,
                    )
                    .limit(1)
                )
            if seen:
                print(f"skip (already stored): {path.name}")
                continue
            chunks, pages, extractor = await asyncio.to_thread(load_chunks, path.name, content)
            document_id = await add_documents(
                chunks, filename=path.name, content=content, page_count=pages, extractor=extractor
            )
            print(f"stored {path.name}: {len(chunks)} chunks, id={document_id}")
        async with get_session_factory()() as session:
            documents = await session.scalar(select(func.count()).select_from(StoredDocument))
            chunk_total = await session.scalar(select(func.count()).select_from(Chunk))
        print(f"DB totals: {documents} documents, {chunk_total} chunks")
        await dispose_database()

    asyncio.run(main())