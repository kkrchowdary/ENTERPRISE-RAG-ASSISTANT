import json
import logging
import subprocess
from pathlib import Path

from langchain_core.runnables.graph import Graph

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "visualisations"


def overview_graph() -> Graph:
    """Build the overview graph of ingestion and question answering."""
    graph = Graph()
    names = (
        "upload", "load", "split", "embed_chunks", "store",
        "postgres_chunks", "original_file", "upload_response",
        "question", "agent_model", "search_documents", "weather", "current_time",
        "query_embedding", "vector_search", "bm25_search", "fusion", "rerank",
        "tool_results", "no_context_response", "answer_model", "answer_and_sources",
        "error",
    )
    nodes = {name: graph.add_node(None, id=name) for name in names}
    edges = (
        ("upload", "load", None), ("load", "split", None),
        ("split", "embed_chunks", None), ("embed_chunks", "store", None),
        ("store", "postgres_chunks", None), ("store", "original_file", None),
        ("store", "upload_response", None),
        ("question", "agent_model", None),
        ("agent_model", "search_documents", "tool call"),
        ("agent_model", "weather", "tool call"),
        ("agent_model", "current_time", "tool call"),
        ("search_documents", "query_embedding", None),
        ("query_embedding", "vector_search", None),
        ("postgres_chunks", "vector_search", None),
        ("postgres_chunks", "bm25_search", None),
        ("search_documents", "bm25_search", None),
        ("vector_search", "fusion", None), ("bm25_search", "fusion", None),
        ("fusion", "rerank", None), ("rerank", "agent_model", "tool result"),
        ("weather", "agent_model", "tool result"),
        ("current_time", "agent_model", "tool result"),
        ("agent_model", "tool_results", "agent finished"),
        ("tool_results", "answer_model", "context found"),
        ("tool_results", "no_context_response", "no context"),
        ("answer_model", "answer_and_sources", None),
        ("no_context_response", "answer_and_sources", None),
        ("agent_model", "error", "no tool or tool error"),
    )
    for source, target, label in edges:
        graph.add_edge(nodes[source], nodes[target], data=label)
    return graph


def render_graph(name: str, graph: Graph) -> None:
    """Write a Mermaid graph and attempt to render its PNG with Graphviz.

    Args:
        name: Output filename stem.
        graph: Graph to render.

    PNG rendering failures are logged; writing failures propagate to the caller.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{name}.mmd").write_text(graph.draw_mermaid(), encoding="utf-8")
    lines = [
        "digraph G {",
        'graph [rankdir=TB, bgcolor="white", nodesep=0.4, ranksep=0.7];',
        'node [shape=box, style="rounded,filled", fillcolor="#f2f0ff", fontname="Arial"];',
        'edge [fontname="Arial", fontsize=10];',
    ]
    for node in graph.nodes.values():
        lines.append(f"{json.dumps(node.id)} [label={json.dumps(node.name)}];")
    for edge in graph.edges:
        attributes = []
        if edge.data is not None:
            attributes.append(f"label={json.dumps(str(edge.data))}")
        if edge.conditional:
            attributes.append("style=dashed")
        if name == "overview" and edge.target == "agent_model" and edge.source != "question":
            attributes.append("constraint=false")
        lines.append(
            f"{json.dumps(edge.source)} -> {json.dumps(edge.target)}"
            f" [{', '.join(attributes)}];"
        )
    lines.append("}")
    try:
        result = subprocess.run(
            ["dot", "-Tpng"], input="\n".join(lines).encode("utf-8"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        (OUTPUT_DIR / f"{name}.png").write_bytes(result.stdout)
    except (OSError, subprocess.SubprocessError):
        logger.exception("visualisation.png_failed: install Graphviz and ensure dot is on PATH")


def visualise_graph(name: str, graph: Graph) -> None:
    """Render a named graph and the application overview, logging write errors.

    Args:
        name: Output filename stem for the supplied graph.
        graph: Graph to render alongside the overview.
    """
    try:
        render_graph(name, graph)
        render_graph("overview", overview_graph())
    except OSError:
        logger.exception("visualisation.write_failed")
