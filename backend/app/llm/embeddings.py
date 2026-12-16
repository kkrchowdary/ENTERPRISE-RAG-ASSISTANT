from functools import lru_cache

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the cached embeddings model configured for the application."""
    return HuggingFaceEmbeddings(model_name=get_settings().embeddings_model)


class EmbeddingInputTooLong(ValueError):
    pass


def validate_embedding_inputs(
    embeddings: HuggingFaceEmbeddings, documents: list[Document]
) -> None:
    """Check that document chunks fit the embedding model's token limit.

    Args:
        embeddings: Model providing the tokenizer, prompt, and token limit.
        documents: Chunks to validate before embedding.

    Raises:
        RuntimeError: If the model does not expose a usable tokenizer and limit.
        EmbeddingInputTooLong: If a prompted chunk exceeds the token limit.
    """
    # LangChain keeps the underlying SentenceTransformer in its private client.
    model = embeddings._client
    max_tokens = model.max_seq_length
    tokenizer = model.tokenizer
    if not isinstance(max_tokens, int) or max_tokens <= 0 or tokenizer is None:
        raise RuntimeError("Embedding model must expose a tokenizer and input token limit")
    options = getattr(embeddings, "encode_kwargs", {})
    prompt = options.get("prompt")
    if prompt is None:
        prompt_name = options.get("prompt_name") or getattr(model, "default_prompt_name", None)
        prompt = getattr(model, "prompts", {}).get(prompt_name, "")
    for document in documents:
        text = prompt + document.page_content.replace("\n", " ")
        tokens = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        if len(tokens) > max_tokens:
            raise EmbeddingInputTooLong(
                f"A chunk has {len(tokens)} tokens, but the embedding model accepts "
                f"at most {max_tokens} including special tokens. Reduce chunk_size in "
                "app/rag/chunking.py and re-upload the document."
            )


if __name__ == "__main__":
    # Preview: load -> chunk -> embed, then save everything to loaded_documents.json
    import json
    from pathlib import Path

    from app.rag.chunking import get_splitter
    from app.rag.loaders import LoaderOrchestrator

    backend_dir = Path(__file__).resolve().parents[2]
    folder = get_settings().documents_dir
    folder = (folder if folder.is_absolute() else backend_dir / folder).resolve()
    print(f"Reading documents from: {folder}")

    result = []
    for doc in LoaderOrchestrator().load_directory(str(folder)):
        chunks = get_splitter().split_documents([doc])
        validate_embedding_inputs(get_embeddings(), chunks)
        vectors = get_embeddings().embed_documents([c.page_content for c in chunks])
        result.append({
            "metadata": doc.metadata,
            "page_content": doc.page_content,
            "chunks": [
                {"chunk_index": i, "text": c.page_content, "embedding_dimensions": len(v), "embedding": v}
                for i, (c, v) in enumerate(zip(chunks, vectors))
            ],
        })

    output = Path("loaded_documents.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(result)} documents, {sum(len(r['chunks']) for r in result)} chunks -> {output.resolve()}")