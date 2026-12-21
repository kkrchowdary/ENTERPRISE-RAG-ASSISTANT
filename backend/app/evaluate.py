"""Evaluate supplied RAG answers and contexts with a local Ollama judge."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


def load_samples(path: Path) -> list[dict]:
    samples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not isinstance(sample, dict):
                raise ValueError(f"Line {line_number} must be a JSON object")
            for name in ("user_input", "response", "reference"):
                if not isinstance(sample.get(name), str) or not sample[name].strip():
                    raise ValueError(f"Line {line_number}: {name} must be a non-empty string")
            contexts = sample.get("retrieved_contexts")
            if not isinstance(contexts, list) or not contexts or any(
                not isinstance(text, str) or not text.strip() for text in contexts
            ):
                raise ValueError(f"Line {line_number}: retrieved_contexts must contain text")
            samples.append({key: sample[key] for key in (
                "user_input", "response", "reference", "retrieved_contexts"
            )})
    if not samples:
        raise ValueError("Evaluation dataset is empty")
    return samples


async def evaluate_samples(samples: list[dict]) -> dict[str, float]:
    from app.core.config import get_settings

    settings = get_settings()
    endpoint = urlsplit(settings.ollama_base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Evaluation requires a local Ollama endpoint")

    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from langchain_ollama import ChatOllama
    from ragas import EvaluationDataset, aevaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall
    from ragas.run_config import RunConfig

    judge = LangchainLLMWrapper(ChatOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        reasoning=False,
    ))
    result = await aevaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(llm=judge), LLMContextRecall(llm=judge)],
        run_config=RunConfig(max_workers=1, max_retries=1),
        raise_exceptions=True,
        show_progress=False,
    )
    summary = {}
    for metric in ("faithfulness", "context_recall"):
        scores = [row[metric] for row in result.scores]
        if len(scores) != len(samples) or any(
            not isinstance(score, (float, int)) or not math.isfinite(score) for score in scores
        ):
            raise ValueError(f"Evaluation returned invalid {metric} scores")
        summary[metric] = sum(scores) / len(scores)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSONL file with RAG answers and references")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate_samples(load_samples(args.dataset))), indent=2))


if __name__ == "__main__":
    main()
