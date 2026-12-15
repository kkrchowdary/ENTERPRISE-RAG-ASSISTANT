import subprocess

from langchain_core.runnables.graph import Graph

from app import visualise


def test_visualisation_overwrites_outputs_and_uses_graph_topology(tmp_path, monkeypatch):
    monkeypatch.setattr(visualise, "OUTPUT_DIR", tmp_path)
    calls = []

    def run(command, *, input, stdout, stderr, check):
        calls.append(input.decode("utf-8"))
        return subprocess.CompletedProcess(command, 0, stdout=b"png")

    monkeypatch.setattr(visualise.subprocess, "run", run)
    graph = Graph()
    start = graph.add_node(None, id="start")
    end = graph.add_node(None, id="finish")
    graph.add_edge(start, end)

    visualise.visualise_graph("chat", graph)
    (tmp_path / "chat.mmd").write_text("stale", encoding="utf-8")
    (tmp_path / "chat.png").write_bytes(b"stale")
    visualise.visualise_graph("chat", graph)

    assert "start --> finish" in (tmp_path / "chat.mmd").read_text(encoding="utf-8")
    assert (tmp_path / "chat.png").read_bytes() == b"png"
    assert '"start" -> "finish"' in calls[0]
    overview = (tmp_path / "overview.mmd").read_text(encoding="utf-8")
    assert "postgres_chunks --> vector_search" in overview
    assert "agent_model -- &nbsp;tool call&nbsp; --> search_documents" in overview
    assert (tmp_path / "overview.png").read_bytes() == b"png"


def test_missing_graphviz_still_writes_mermaid(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(visualise, "OUTPUT_DIR", tmp_path)

    def run(*args, **kwargs):
        raise FileNotFoundError("dot")

    monkeypatch.setattr(visualise.subprocess, "run", run)
    graph = Graph()
    graph.add_node(None, id="start")
    visualise.visualise_graph("chat", graph)

    assert (tmp_path / "chat.mmd").exists()
    assert (tmp_path / "overview.mmd").exists()
    assert "visualisation.png_failed" in caplog.text
