import argparse
import asyncio

from sqlalchemy import select

from app.core.config import get_settings
from app.database.connection import dispose_database, get_session_factory
from app.database.models import Chunk, Collection, StoredDocument
from app.llm.embeddings import get_embeddings
from app.rag.reranker import rerank
from app.rag.retriever import as_candidate, bm25_rank, fuse


def show(title: str, documents: list) -> None:
    """Print a heading and short previews of ranked documents.

    Args:
        title: Heading for the results.
        documents: Documents to display in rank order.
    """
    print(f"\n=== {title} ({len(documents)}) ===")
    for rank, document in enumerate(documents, 1):
        source = document.metadata.get("source", "?")
        print(f"{rank:>2}. [{source}] {document.page_content[:120]!r}")


async def main(question: str) -> None:
    """Print each stage of hybrid retrieval for a question.

    Args:
        question: Search text used for semantic and lexical retrieval.

    Raises:
        ValueError: If the collection uses a different embedding model.
    """
    settings = get_settings()
    embeddings = await asyncio.to_thread(get_embeddings)
    vector = await embeddings.aembed_query(question)
    try:
        async with get_session_factory()() as session:
            model = await session.scalar(
                select(Collection.embedding_model).where(Collection.name == settings.collection_name)
            )
            if model is None:
                print("Collection is empty. Run: python -m app.rag.vector_store")
                return
            if model != settings.embeddings_model:
                raise ValueError("Collection uses a different embedding model")
            chunks = (
                select(Chunk.id, Chunk.content, Chunk.metadata_json, Chunk.document_id)
                .join(Chunk.document)
                .where(StoredDocument.collection_name == settings.collection_name)
            )
            all_chunks = (await session.execute(chunks)).all()
            semantic_chunks = (await session.execute(
                chunks.order_by(Chunk.embedding.cosine_distance(vector)).limit(20)
            )).all()
    finally:
        await dispose_database()

    semantic = [as_candidate(*chunk) for chunk in semantic_chunks]
    lexical = await asyncio.to_thread(
        bm25_rank, question, [as_candidate(*chunk) for chunk in all_chunks]
    )
    merged = fuse(semantic, lexical)
    final = await asyncio.to_thread(rerank, question, merged)

    print(f"Question: {question}")
    show("1. Semantic (pgvector cosine)", [document for _, document in semantic])
    show("2. BM25 (keywords)", [document for _, document in lexical])
    show("3. Merged (reciprocal rank fusion)", merged)
    show("4. Reranked (cross-encoder, final)", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show semantic, BM25, merged and reranked results.")
    parser.add_argument("question")
    asyncio.run(main(parser.parse_args().question))
