from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import load_cases
from evaluation.run_evaluation import (
    CORPUS_PAGES,
    DEFAULT_DATASET,
    PROJECT_ROOT,
    _make_pdf,
    _load_backend,
)


CHUNK_STRATEGIES = ("recursive", "semantic", "section", "parent_child")
RETRIEVAL_MODES = ("vector_only", "bm25_only", "hybrid")


def _citation_pages(contexts: list[dict[str, Any]]) -> set[int]:
    import re

    pages = set()
    for context in contexts:
        citation = context.get("citation", "")
        for page_list in re.findall(
            r"\bpages?\s+(\d+(?:\s*,\s*\d+)*)",
            citation,
            re.IGNORECASE,
        ):
            pages.update(int(page) for page in re.findall(r"\d+", page_list))
    return pages


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def run_ablations(
    dataset_path: Path,
    output_path: Path,
    strategies: tuple[str, ...] = CHUNK_STRATEGIES,
    modes: tuple[str, ...] = RETRIEVAL_MODES,
) -> dict[str, Any]:
    cases = [
        case
        for case in load_cases(dataset_path)
        if case.get("reference_pages")
    ]
    if not cases:
        raise ValueError("The evaluation dataset has no page-grounded RAG cases.")
    if any(strategy not in CHUNK_STRATEGIES for strategy in strategies):
        raise ValueError("An unsupported chunking strategy was selected.")
    if any(mode not in RETRIEVAL_MODES for mode in modes):
        raise ValueError("An unsupported retrieval mode was selected.")

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    needs_key = os.getenv("RAG_EMBEDDING_PROVIDER", "local") == "openrouter"
    if needs_key and not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "Set OPENROUTER_API_KEY in .env or the environment, or use the free "
            "local embeddings (RAG_EMBEDDING_PROVIDER=local)."
        )

    results = []
    with tempfile.TemporaryDirectory(prefix="rag-ablations-") as directory:
        root = Path(directory)
        backend = _load_backend(root, require_openrouter_key=needs_key)
        thread_id = "retrieval-ablation"
        try:
            for strategy in strategies:
                backend.close_qdrant_client()
                backend.settings.rag_qdrant_path = root / strategy
                backend.settings.rag_chunk_strategy = strategy
                backend.QDRANT_COLLECTION = f"ablation_{strategy}"
                ingested = backend.ingest_pdf(
                    _make_pdf(),
                    thread_id,
                    "rag_evaluation.pdf",
                    user_id="ablation-user",
                )
                for mode in modes:
                    backend.settings.rag_retrieval_mode = mode
                    precisions = []
                    recalls = []
                    hits = []
                    latencies = []
                    for case in cases:
                        started_at = time.perf_counter()
                        result = backend._search_documents(
                            case["query"],
                            "ablation-user",
                            thread_id,
                        )
                        latencies.append(time.perf_counter() - started_at)
                        contexts = result.get("context", [])
                        expected_pages = set(case["reference_pages"])
                        retrieved_pages = _citation_pages(contexts)
                        overlap = len(expected_pages & retrieved_pages)
                        precisions.append(
                            overlap / len(retrieved_pages) if retrieved_pages else 0.0
                        )
                        recalls.append(overlap / len(expected_pages))
                        hits.append(float(overlap > 0))
                    results.append(
                        {
                            "chunk_strategy": strategy,
                            "retrieval_mode": mode,
                            "case_count": len(cases),
                            "indexed_chunks": ingested["chunks"],
                            "page_hit_rate": _mean(hits),
                            "context_precision_by_page": _mean(precisions),
                            "context_recall_by_page": _mean(recalls),
                            "mean_retrieval_seconds": _mean(latencies),
                        }
                    )
                    print(
                        f"{strategy} / {mode}: "
                        f"page recall={results[-1]['context_recall_by_page']:.3f}"
                    )
        finally:
            backend.close_qdrant_client()
            backend.close_database()

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "corpus_pages": len(CORPUS_PAGES),
        "case_count": len(cases),
        "evaluation": "retrieval-only; no answer model or Ragas judge calls",
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare chunking and retrieval strategies on the RAG dataset."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "ablation_results.json",
    )
    args = parser.parse_args()
    report = run_ablations(args.dataset, args.output)
    print(json.dumps(report["results"], indent=2))
    print(f"Report written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
