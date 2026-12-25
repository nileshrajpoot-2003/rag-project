from __future__ import annotations

import copy

from langchain_core.documents import Document


def reciprocal_rank_fusion(
    *ranked_lists: list[Document],
    limit: int,
) -> list[Document]:
    fused_scores = {}
    documents_by_id = {}
    for ranked_list in ranked_lists:
        for rank, document in enumerate(ranked_list, start=1):
            chunk_id = document.metadata["chunk_id"]
            current = documents_by_id.get(chunk_id)
            if current is None or (
                "_semantic_score" in document.metadata
                and "_semantic_score" not in current.metadata
            ):
                current = copy.copy(document)
                current.metadata = dict(document.metadata)
                documents_by_id[chunk_id] = current
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0) + 1 / (60 + rank)
    ordered_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    results = []
    for chunk_id in ordered_ids[:limit]:
        document = documents_by_id[chunk_id]
        document.metadata["_rrf_score"] = fused_scores[chunk_id]
        results.append(document)
    return results


def rerank_and_filter(
    documents: list[Document],
    parent_documents: dict[str, Document],
    threshold: float,
    final_results: int,
) -> list[tuple[float, Document]]:
    unique_documents = {}
    for document in documents:
        parent_id = document.metadata.get("parent_id")
        if parent_id:
            semantic_score = document.metadata.get("_semantic_score")
            rrf_score = document.metadata.get("_rrf_score")
            parent = parent_documents[parent_id]
            document = copy.copy(parent)
            document.metadata = dict(parent.metadata)
            if semantic_score is not None:
                document.metadata["_semantic_score"] = semantic_score
            if rrf_score is not None:
                document.metadata["_rrf_score"] = rrf_score
        unique_id = document.metadata.get("chunk_id") or document.metadata.get(
            "parent_id"
        )
        existing = unique_documents.get(unique_id)
        if existing is None or (
            "_semantic_score" in document.metadata
            and "_semantic_score" not in existing.metadata
        ):
            unique_documents[unique_id] = document

    scored = []
    for document in unique_documents.values():
        semantic_score = document.metadata.get("_semantic_score")
        score = (
            float(semantic_score)
            if semantic_score is not None
            else float(document.metadata.get("_rrf_score", 0))
        )
        if semantic_score is None or score >= threshold:
            scored.append((score, document))
    # Rank by the fused (RRF) score when there is one, so BM25 evidence is not buried
    # beneath vector scores. The returned score stays the semantic similarity when
    # available, which is what the relevance threshold and the UI use.
    scored.sort(
        key=lambda result: result[1].metadata.get("_rrf_score", result[0]),
        reverse=True,
    )
    return scored[:final_results]
