"""Retrieval benchmark on a real 15-page paper ("Attention Is All You Need").

Each case in ``pdf_cases.jsonl`` has a question and an ``evidence`` snippet. The
reference pages are found automatically by locating that snippet in the PDF text, so
no page numbers are hand-labelled. Retrieval only: no chat-model calls. With the
default local embeddings it is free and needs no API key.

    python -m evaluation.run_pdf_benchmark
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from evaluation.run_ablations import CHUNK_STRATEGIES, RETRIEVAL_MODES, _citation_pages
from evaluation.run_evaluation import PROJECT_ROOT, _load_backend

CASES_PATH = PROJECT_ROOT / "evaluation" / "pdf_cases.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "pdf_benchmark_results.json"
PDF_URL = "https://arxiv.org/pdf/1706.03762"  # Vaswani et al., 2017


def _normalize(text: str) -> str:
    """Keep only lowercase letters and digits, so line breaks and hyphenation never matter."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _reference_pages(pdf_bytes: bytes, cases: list[dict]) -> list[dict]:
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        pages = [_normalize(page.get_text()) for page in document]
    labelled = []
    for case in cases:
        needle = _normalize(case["evidence"])
        found = [index + 1 for index, text in enumerate(pages) if needle in text]
        if not found:
            raise ValueError(f"{case['id']}: evidence not found in the PDF: {case['evidence']!r}")
        labelled.append({**case, "reference_pages": found})
    return labelled


def run(pdf_path: Path | None, cases_path: Path, output_path: Path) -> dict:
    pdf_bytes = pdf_path.read_bytes() if pdf_path else urllib.request.urlopen(PDF_URL, timeout=60).read()
    cases = _reference_pages(pdf_bytes, [json.loads(l) for l in cases_path.read_text(encoding="utf-8").splitlines() if l.strip()])

    results = []
    with tempfile.TemporaryDirectory(prefix="rag-pdf-benchmark-") as directory:
        root = Path(directory)
        backend = _load_backend(root, require_openrouter_key=False)
        try:
            for strategy in CHUNK_STRATEGIES:
                backend.close_qdrant_client()
                backend.settings.rag_qdrant_path = root / strategy
                backend.settings.rag_chunk_strategy = strategy
                backend.QDRANT_COLLECTION = f"pdf_benchmark_{strategy}"
                info = backend.ingest_pdf(pdf_bytes, "benchmark", "paper.pdf", user_id="benchmark-user")
                for mode in RETRIEVAL_MODES:
                    backend.settings.rag_retrieval_mode = mode
                    hit1, hit5, reciprocal = [], [], []
                    for case in cases:
                        contexts = backend._search_documents(case["query"], "benchmark-user", "benchmark").get("context", [])
                        expected = set(case["reference_pages"])
                        rank = next((i for i, c in enumerate(contexts, 1) if expected & _citation_pages([c])), None)
                        hit1.append(float(rank == 1))
                        hit5.append(float(rank is not None))
                        reciprocal.append(1 / rank if rank else 0.0)
                    row = {
                        "chunk_strategy": strategy, "retrieval_mode": mode, "chunks": info["chunks"],
                        "hit_at_1": statistics.fmean(hit1), "hit_at_5": statistics.fmean(hit5), "mrr": statistics.fmean(reciprocal),
                    }
                    results.append(row)
                    print(f"{strategy:12s} {mode:11s} chunks={row['chunks']:3d} hit@1={row['hit_at_1']:.2f} hit@5={row['hit_at_5']:.2f} MRR={row['mrr']:.2f}")
        finally:
            backend.close_qdrant_client()
            backend.close_database()

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document": "Attention Is All You Need (arXiv:1706.03762), 15 pages",
        "embedding_model": backend.embedding_model_name(),
        "cases": len(cases),
        "note": "Retrieval only. Reference pages are located automatically from evidence snippets.",
        "results": results,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", type=Path, help="Local copy of the paper (downloaded from arXiv if omitted).")
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    run(args.pdf, args.cases, args.output)
    print(f"Report written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
