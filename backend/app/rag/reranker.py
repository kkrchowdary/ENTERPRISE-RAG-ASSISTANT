from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.core.config import get_settings


@lru_cache
def get_reranker() -> CrossEncoder:
    """Return the cached cross-encoder configured for reranking."""
    return CrossEncoder(get_settings().reranker_model)


def rerank(query: str, documents: list[Document], limit: int = 4) -> list[Document]:
    """Rank documents by their cross-encoder score for a query.

    Args:
        query: Query paired with each document.
        documents: Candidate documents to rank.
        limit: Maximum number to return; defaults to four.

    Returns:
        Documents in descending score order, or an empty list for no candidates.
    """
    if not documents:
        return []
    scores = get_reranker().predict([(query, document.page_content) for document in documents])
    ranked = sorted(zip(documents, scores, strict=True), key=lambda item: -float(item[1]))
    return [document for document, _ in ranked[:limit]]
