import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.document_loaders import BaseLoader

from app.rag.loaders import LoaderOrchestrator, RecursiveDirectoryLoader


def test_loader_import_does_not_use_sunset_package():
    backend = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-W", "default", "-c",
            "import sys; import app.rag.loaders; "
            "assert not any(name == 'langchain_community' or name.startswith('langchain_community.') "
            "for name in sys.modules)",
        ],
        cwd=backend, capture_output=True, text=True, check=True,
    )
    assert "langchain-community is being sunset" not in result.stderr


def test_text_and_csv_loader_content_and_row_metadata(tmp_path):
    loader = LoaderOrchestrator()
    text = tmp_path / "notes.txt"
    text.write_text("first line\nsecond line")
    docs = loader.load_file(str(text))
    assert [(doc.page_content, doc.metadata) for doc in docs] == [
        ("first line\nsecond line", {"source": str(text)})
    ]

    csv_file = tmp_path / "rows.csv"
    csv_file.write_text('name,description\n Alice ," hello, world "\nBob,second\n')
    docs = loader.load_file(str(csv_file))
    assert [doc.page_content for doc in docs] == [
        "name: Alice\ndescription: hello, world",
        "name: Bob\ndescription: second",
    ]
    assert [doc.metadata for doc in docs] == [
        {"source": str(csv_file), "row": 0}, {"source": str(csv_file), "row": 1}
    ]


def test_recursive_langchain_loader_handles_nested_empty_and_missing(tmp_path):
    loader = RecursiveDirectoryLoader(tmp_path)
    assert isinstance(loader, BaseLoader)
    assert loader.load() == []
    with pytest.raises(FileNotFoundError, match="Document directory does not exist"):
        RecursiveDirectoryLoader(tmp_path / "missing").load()
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "root.txt").write_text("root content")
    (nested / "child.txt").write_text("nested content")
    (nested / "ignore.xyz").write_text("unsupported")
    (nested / "directory.txt").mkdir()
    documents = asyncio.run(loader.aload())
    assert {doc.page_content for doc in documents} == {"root content", "nested content"}
    assert {doc.metadata["source"] for doc in documents} == {
        str(tmp_path / "root.txt"), str(nested / "child.txt"),
    }


@pytest.mark.parametrize("use_directory", [False, True])
def test_chunk_preview_loads_and_splits_with_metadata(tmp_path, monkeypatch, capsys, use_directory):
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path))
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from app.rag import chunking

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    monkeypatch.setattr(chunking.AutoTokenizer, "from_pretrained", lambda name: tokenizer)
    monkeypatch.setattr(chunking, "get_settings", lambda: SimpleNamespace(embeddings_model="test"))
    document = tmp_path / "notes.txt"
    document.write_text(" ".join(["word"] * 1500))
    monkeypatch.setattr(sys, "argv", ["chunking", str(tmp_path if use_directory else document)])
    chunking.get_splitter.cache_clear()
    try:
        chunking.main()
    finally:
        chunking.get_splitter.cache_clear()
    output = capsys.readouterr().out
    assert "Loaded documents: 1" in output
    assert "Total chunks: 2" in output
    assert "--- Chunk 2 ---" in output
    assert output.count(f"'source': {str(document)!r}") == 3
    assert output.count("'file_name': 'notes.txt'") == 3
    assert output.count("'file_chunk_count': 2") == 3
    assert "word word word" in output


def test_chunk_preview_counts_chunks_across_rows_of_same_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path))
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from app.rag import chunking

    document = tmp_path / "rows.csv"
    document.write_text("name\nAlice\nBob\n")
    monkeypatch.setattr(chunking, "get_splitter", lambda: RecursiveCharacterTextSplitter())
    monkeypatch.setattr(sys, "argv", ["chunking", str(document)])
    chunking.main()
    output = capsys.readouterr().out
    assert "Loaded documents: 2" in output
    assert "Total chunks: 2" in output
    assert output.count("'file_chunk_count': 2") == 4
    assert "'row': 0" in output and "'row': 1" in output


def test_chunk_preview_empty_directory_skips_splitter(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path))
    from app.rag import chunking

    def fail_if_called():
        raise AssertionError("The splitter should not be loaded for an empty directory")

    monkeypatch.setattr(chunking, "get_splitter", fail_if_called)
    monkeypatch.setattr(sys, "argv", ["chunking", str(tmp_path)])
    chunking.main()
    assert "No documents found; no chunks to display." in capsys.readouterr().out


def test_standalone_loader_finds_backend_documents_without_overwriting(tmp_path):
    source_backend = Path(__file__).resolve().parents[1]
    backend = tmp_path / "backend"
    rag = backend / "app" / "rag"
    core = backend / "app" / "core"
    rag.mkdir(parents=True)
    core.mkdir()
    (backend / "app" / "__init__.py").touch()
    (core / "__init__.py").touch()
    (backend / ".env").write_text("")
    shutil.copyfile(source_backend / "app" / "rag" / "loaders.py", rag / "loaders.py")
    shutil.copyfile(source_backend / "app" / "core" / "config.py", core / "config.py")
    document_dir = backend / "data" / "documents"
    document_dir.mkdir(parents=True)
    (document_dir / "notes.txt").write_text("example content")
    existing = rag / "loaded_documents.json"
    existing.write_text("existing output")
    env = os.environ.copy()
    env.pop("DOCUMENTS_DIR", None)
    result = subprocess.run(
        [sys.executable, "loaders.py"], cwd=rag, env=env,
        capture_output=True, text=True, check=True,
    )
    assert str(document_dir) in result.stdout
    assert "Successfully loaded 1 documents" in result.stdout
    assert existing.read_text() == "existing output"
    generated = list(rag.glob("loaded_documents-*.json"))
    assert len(generated) == 1
    assert json.loads(generated[0].read_text(encoding="utf-8"))[0]["page_content"] == "example content"
    configured = backend / "data" / "other"
    configured.mkdir()
    (configured / "other.txt").write_text("configured content")
    (backend / ".env").write_text("DOCUMENTS_DIR=data/other\n")
    result = subprocess.run(
        [sys.executable, "loaders.py"], cwd=rag, env=env,
        capture_output=True, text=True, check=True,
    )
    assert str(configured) in result.stdout
    assert existing.read_text() == "existing output"
    generated = list(rag.glob("loaded_documents-*.json"))
    assert len(generated) == 2
    assert {
        json.loads(path.read_text(encoding="utf-8"))[0]["page_content"] for path in generated
    } == {"example content", "configured content"}
    override = backend / "data" / "override"
    override.mkdir()
    (override / "override.txt").write_text("environment content")
    env["DOCUMENTS_DIR"] = str(override)
    result = subprocess.run(
        [sys.executable, "loaders.py"], cwd=rag, env=env,
        capture_output=True, text=True, check=True,
    )
    assert str(override) in result.stdout
    assert existing.read_text() == "existing output"
    generated = list(rag.glob("loaded_documents-*.json"))
    assert len(generated) == 3
    assert {
        json.loads(path.read_text(encoding="utf-8"))[0]["page_content"] for path in generated
    } == {"example content", "configured content", "environment content"}


def test_standalone_loader_reports_empty_and_missing_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "app" / "rag" / "loaders.py"
    env = os.environ.copy()
    directory = tmp_path / "documents"
    env["DOCUMENTS_DIR"] = str(directory)
    missing = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert missing.returncode != 0
    assert str(directory) in missing.stderr
    assert not list(tmp_path.glob("loaded_documents*.json"))
    directory.mkdir()
    empty = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert empty.returncode == 0
    assert str(directory) in empty.stdout
    assert "No extractable documents found" in empty.stdout
    assert not list(tmp_path.glob("loaded_documents*.json"))
