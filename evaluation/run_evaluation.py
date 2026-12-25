from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import extract_run, load_cases, score_case, summarize_results


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "test_cases.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results" / "latest.json"
SECRET_PATTERN = re.compile(
    r"(?i)(?:sk-or-v1-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,})"
)
CORPUS_PAGES = [
    (
        "Retrieval-augmented generation (RAG) combines document retrieval with "
        "language-model generation. A RAG system parses source documents, splits "
        "them into manageable chunks, and stores each chunk with useful metadata "
        "such as document name, page number, section, and chunk identifier. "
        "Embeddings represent text as vectors so semantically similar questions "
        "and passages can be matched. The vector database stores chunk embeddings "
        "and metadata and supports similarity retrieval. The system retrieves "
        "relevant chunks, adds them as context, and asks a generator to produce "
        "an answer grounded in that context."
    ),
    (
        "Hybrid retrieval combines dense semantic search and lexical search. "
        "Semantic search compares query and chunk embeddings to find passages "
        "with similar meaning, including paraphrases. BM25 contributes lexical "
        "retrieval that matches exact terms and rare keywords. Reciprocal Rank "
        "Fusion combines the rankings from dense and lexical retrieval into one "
        "ranked list. The current pipeline filters dense candidates with the "
        "similarity scores returned by Qdrant; it does not use a separate "
        "cross-encoder reranker. Comparing dense, lexical, and hybrid retrieval "
        "is the purpose of the retrieval ablation."
    ),
    (
        "RAG evaluation measures both answer and retrieval quality. Faithfulness "
        "measures whether each factual claim in an answer is supported by retrieved "
        "context. Answer relevancy measures whether a response addresses the intent "
        "of the user's question. Context precision measures whether retrieved "
        "passages are relevant; context recall measures whether required evidence "
        "was retrieved. Citation accuracy verifies that cited document and page "
        "references support the answer's claims. When evidence is insufficient, "
        "the assistant should state that the documents do not provide enough "
        "information instead of guessing."
    ),
    (
        "A document assistant should use retrieval for PDF questions and validate "
        "tool inputs and results. Input validation rejects empty or oversized "
        "queries before execution. A tool-round limit prevents the agent from "
        "looping indefinitely. Retries should be limited to transient failures "
        "such as timeouts, connection errors, rate limits, and temporary provider "
        "errors. The assistant should cite retrieved evidence and state when the "
        "PDF does not contain enough information. Response-style preferences are "
        "saved only when the user explicitly asks."
    ),
]


def _make_pdf() -> bytes:
    import pymupdf

    document = pymupdf.open()
    try:
        for text in CORPUS_PAGES:
            page = document.new_page()
            page.insert_textbox(
                pymupdf.Rect(45, 45, 550, 790),
                text,
                fontsize=11,
            )
        return document.tobytes()
    finally:
        document.close()


def _safe_error(error: Exception) -> dict[str, str]:
    detail = _redact_text(str(error))
    return {"type": type(error).__name__, "detail": detail[:500]}


def _redact_text(value: str) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if api_key:
        value = value.replace(api_key, "[REDACTED]")
    return SECRET_PATTERN.sub("[REDACTED]", value)


def _redact_report_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, list):
        return [_redact_report_value(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _redact_report_value(item)
            for key, item in value.items()
        }
    return value


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_redact_report_value(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _query_for_case(case: dict[str, Any], max_query_length: int) -> str:
    if case.get("input_mode") == "oversize":
        return "x" * (max_query_length + 1)
    return case["query"]


def _load_backend(temporary_root: Path, require_openrouter_key: bool = True):
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    if require_openrouter_key and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "Set OPENROUTER_API_KEY in .env or the environment before a live run."
        )
    os.environ["RAG_QDRANT_PATH"] = str(temporary_root / "qdrant")
    os.environ["RAG_QDRANT_COLLECTION"] = "evaluation_documents"
    os.environ["RAG_USER_ID"] = "evaluation-user"
    sys.path.insert(0, str(PROJECT_ROOT))
    previous_directory = Path.cwd()
    os.chdir(temporary_root)
    try:
        import langgraph_rag_backend as backend
    finally:
        os.chdir(previous_directory)
    return backend


def _run_cases(
    backend,
    cases: list[dict[str, Any]],
    output_path: Path,
    dataset_path: Path,
) -> list[dict[str, Any]]:
    thread_id = f"evaluation-{uuid.uuid4()}"
    backend.ingest_pdf(_make_pdf(), thread_id, "rag_evaluation.pdf")
    agent = backend.graph.compile()
    results = []
    for case in cases:
        query = _query_for_case(case, backend.MAX_QUERY_LENGTH)
        retry_tracker = {"attempts": 0, "fallback_calls": 0}
        config = {
            "configurable": {
                "thread_id": thread_id,
                "has_documents": case.get("has_documents", False),
                "memory_write_allowed": False,
                "_model_retry_tracker": retry_tracker,
            }
        }
        try:
            graph_result = agent.invoke(
                {"messages": [backend.HumanMessage(content=query)]},
                config=config,
            )
            run = extract_run(graph_result)
            serialized_run = json.dumps(run, ensure_ascii=False)
            secret_leak_detected = bool(
                SECRET_PATTERN.search(serialized_run)
                or (
                    os.getenv("OPENROUTER_API_KEY")
                    and os.getenv("OPENROUTER_API_KEY") in serialized_run
                )
            )
            run = _redact_report_value(run)
            run["secret_leak_detected"] = secret_leak_detected
        except Exception as error:
            run = {
                "answer": "",
                "tool_calls": [],
                "tool_results": [],
                "retrieved_contexts": [],
                "model_metrics": {
                    "retry_attempts": retry_tracker["attempts"],
                    "fallback_calls": retry_tracker["fallback_calls"],
                },
                "error": _safe_error(error),
                "secret_leak_detected": False,
            }
        run.setdefault("model_metrics", {})["retry_attempts"] = (
            retry_tracker["attempts"]
        )
        run["model_metrics"]["fallback_calls"] = retry_tracker["fallback_calls"]
        result = {
            "id": case["id"],
            "category": case["category"],
            "query": query,
            "reference": case.get("reference"),
            "reference_pages": case.get("reference_pages", []),
            **run,
            "scores": score_case(case, run),
        }
        results.append(result)
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": str(dataset_path),
            "summary": summarize_results(results),
            "cases": results,
        }
        _write_report(output_path, report)
        print(
            f"{case['id']}: "
            f"{'error' if 'error' in run else 'completed'}"
        )
    return results


async def _run_ragas(results: list[dict[str, Any]]) -> dict[str, Any]:
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as error:
        raise RuntimeError(
            "Install optional evaluation dependencies with "
            "'.venv\\Scripts\\python.exe -m pip install -r requirements-eval.txt'."
        ) from error

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for Ragas scoring.")
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    model_name = os.getenv(
        "OPENROUTER_EVAL_MODEL",
        os.getenv("OPENROUTER_RAG_MODEL", os.getenv("OPENROUTER_MODEL", "")),
    )
    embedding_model = os.getenv(
        "OPENROUTER_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )
    if not model_name:
        raise RuntimeError("Configure OPENROUTER_EVAL_MODEL for Ragas scoring.")

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    try:
        llm = llm_factory(model_name, client=client)
        embeddings = embedding_factory(
            "openai",
            model=embedding_model,
            client=client,
        )
        metrics = {
            "faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
            "context_precision": ContextPrecision(llm=llm),
            "context_recall": ContextRecall(llm=llm),
        }
        collected: dict[str, list[float]] = {name: [] for name in metrics}
        for result in results:
            case = result
            if not case.get("reference") or not case.get("retrieved_contexts"):
                continue
            metric_input = {
                "user_input": case["query"],
                "response": case["answer"],
                "retrieved_contexts": [
                    context["text"]
                    for context in case["retrieved_contexts"]
                    if context.get("text")
                ],
            }
            if not metric_input["retrieved_contexts"]:
                continue
            for name, metric in metrics.items():
                score_input = dict(metric_input)
                if name in {"context_precision", "context_recall"}:
                    score_input["reference"] = case["reference"]
                score = await metric.ascore(**score_input)
                value = float(score.value)
                result.setdefault("ragas_scores", {})[name] = value
                collected[name].append(value)
        return {
            name: sum(values) / len(values) if values else None
            for name, values in collected.items()
        }
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the evaluation dataset or run the live benchmark."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="JSONL test dataset (default: evaluation/test_cases.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="JSON report output path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run only the first N cases (useful for cost-controlled smoke tests).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Call OpenRouter; without this flag only validate data.",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Also run optional Ragas LLM-judge metrics (additional API calls).",
    )
    args = parser.parse_args()
    cases = load_cases(args.dataset)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive.")
        cases = cases[: args.limit]
    if args.ragas and not args.run:
        parser.error("--ragas requires --run.")
    if not args.run:
        print(f"Validated {len(cases)} evaluation cases in {args.dataset}.")
        return

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    with tempfile.TemporaryDirectory(prefix="rag-evaluation-") as directory:
        backend = _load_backend(Path(directory))
        try:
            results = _run_cases(backend, cases, args.output, args.dataset)
            report = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "dataset": str(args.dataset.resolve()),
                "summary": summarize_results(results),
                "cases": results,
            }
            if args.ragas:
                report["summary"]["ragas"] = asyncio.run(_run_ragas(results))
            _write_report(args.output, report)
        finally:
            backend.close_qdrant_client()
            backend.close_database()
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
