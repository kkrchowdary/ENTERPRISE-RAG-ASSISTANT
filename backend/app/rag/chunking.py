import argparse
import io
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from app.core.config import get_settings


@lru_cache
def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        AutoTokenizer.from_pretrained(get_settings().embeddings_model),
        chunk_size=1000,
        chunk_overlap=200,
    )


def main() -> None:
    from app.rag.loaders import LoaderOrchestrator

    parser = argparse.ArgumentParser(
        description="Preview loaded documents and their chunks."
    )
    parser.add_argument(
        "path", nargs="?", help="File or directory to load (default: DOCUMENTS_DIR)"
    )
    args = parser.parse_args()

    if args.path:
        path = Path(args.path).resolve()
    else:
        path = get_settings().documents_dir
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        path = path.resolve()

    loader = LoaderOrchestrator()
    print(f"Reading documents from: {path}")
    if path.is_file():
        documents = loader.load_file(str(path))
    else:
        documents = loader.load_directory(str(path))

    print(f"Loaded documents: {len(documents)}")
    if not documents:
        print("No documents found; no chunks to display.")
        return

    chunks = get_splitter().split_documents(documents)
    chunk_counts = Counter(chunk.metadata["source"] for chunk in chunks)

    def preview_metadata(metadata: dict) -> dict:
        source = metadata["source"]
        return {
            **metadata,
            "file_path": source,
            "file_name": Path(source).name,
            "file_chunk_count": chunk_counts[source],
        }

    for index, document in enumerate(documents, start=1):
        print(f"\nDocument {index}")
        print(f"Metadata: {preview_metadata(document.metadata)}")
        print(f"Characters: {len(document.page_content)}")

    print(f"\nTotal chunks: {len(chunks)}")
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {index} ---")
        print(f"Metadata: {preview_metadata(chunk.metadata)}")
        print(f"Characters: {len(chunk.page_content)}")
        print(chunk.page_content)


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
