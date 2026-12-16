import argparse
import asyncio
import json
import os
import re

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

CHUNKS_SQL = """
    SELECT c.id AS chunk_id, d.name AS document_name, c.content,
           CAST(c.metadata_json AS text) AS chunk_metadata
    FROM rag_chunk_v2 AS c
    JOIN rag_document AS d ON d.id = c.document_id
    WHERE d.collection_name = :collection
"""


def tokenize(value: str) -> list[str]:
    """Return case-folded word tokens extracted from a string.

    Args:
        value: Text to tokenize.

    Returns:
        Word tokens in their original order.
    """
    return re.findall(r"\w+", value.casefold())


def bm25_top(question: str, rows: list[dict], limit: int = 5) -> list[tuple[float, dict]]:
    """Rank chunk rows sharing question terms by their BM25 score.

    Args:
        question: Search text to tokenize.
        rows: Chunk rows containing a ``content`` field.
        limit: Maximum number of matches; defaults to five.

    Returns:
        Score and row pairs sorted by descending score.
    """
    query = tokenize(question)
    rows = [row for row in rows if tokenize(row["content"])]
    if not query or not rows:
        return []
    scores = BM25Okapi([tokenize(row["content"]) for row in rows]).get_scores(query)
    # Keep only chunks sharing at least one word with the question.
    matches = [(float(score), row) for score, row in zip(scores, rows) if set(query) & set(tokenize(row["content"]))]
    return sorted(matches, key=lambda match: -match[0])[:limit]


async def main(question: str) -> None:
    """Print BM25 results for a question against the configured collection.

    Args:
        question: Search text passed to the BM25 ranking.
    """
    load_dotenv()
    engine = create_async_engine(os.environ["DATABASE_URL"])
    try:
        async with engine.connect() as connection:
            result = await connection.execute(text(CHUNKS_SQL), {"collection": os.environ["COLLECTION_NAME"]})
            rows = [dict(row) for row in result.mappings().all()]
    finally:
        await engine.dispose()

    # shortcut: BM25 is rebuilt from every chunk on each run, fine for a demo, slow for big collections.
    print(f"Question: {question}")
    print(f"Query tokens: {tokenize(question)}")
    print(f"Chunks searched: {len(rows)}")
    top = await asyncio.to_thread(bm25_top, question, rows)
    print(f"BM25 matches ({len(top)}):")
    for rank, (score, row) in enumerate(top, 1):
        print(json.dumps({
            "rank": rank, "bm25_score": round(score, 4), "chunk_id": str(row["chunk_id"]),
            "document_name": row["document_name"], "content": row["content"],
            "chunk_metadata": json.loads(row["chunk_metadata"]),
        }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BM25 keyword search over indexed chunks.")
    parser.add_argument("question", help="Words to search for")
    asyncio.run(main(parser.parse_args().question))
