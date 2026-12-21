from __future__ import annotations

import math
import re
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import Settings


def _split_recursive(
    documents: list[Document],
    chunk_size: int,
    overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _split_by_section(
    documents: list[Document],
    chunk_size: int,
    overlap: int,
) -> list[Document]:
    sections = []
    current_docs = []
    current_section = None
    for document in documents:
        section = document.metadata["section"]
        if current_docs and section != current_section:
            sections.append(current_docs)
            current_docs = []
        current_section = section
        current_docs.append(document)

    if current_docs:
        sections.append(current_docs)

    grouped = []
    for section_docs in sections:
        pages = [doc.metadata["page"] for doc in section_docs]
        grouped.append(
            Document(
                page_content="\n\n".join(doc.page_content for doc in section_docs),
                metadata={
                    **section_docs[0].metadata,
                    "pages": pages,
                    "page": pages[0],
                },
            )
        )
    return _split_recursive(grouped, chunk_size, overlap)


def _split_semantically(
    documents: list[Document],
    settings: Settings,
    embeddings,
) -> list[Document]:
    chunks = []
    for document in documents:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", document.page_content)
            if sentence.strip()
        ]
        if len(sentences) < 2:
            chunks.append(document)
            continue

        vectors = embeddings.embed_documents(sentences)
        current_sentences = [sentences[0]]
        current_vectors = [vectors[0]]
        for sentence, vector in zip(sentences[1:], vectors[1:]):
            dot = sum(a * b for a, b in zip(current_vectors[-1], vector))
            norm_a = math.sqrt(sum(value * value for value in current_vectors[-1]))
            norm_b = math.sqrt(sum(value * value for value in vector))
            similarity = dot / (norm_a * norm_b) if norm_a and norm_b else 0
            exceeds_size = (
                sum(len(part) for part in current_sentences) + len(sentence)
                > settings.rag_chunk_size
            )
            if similarity < settings.rag_semantic_similarity_threshold or exceeds_size:
                chunks.append(
                    Document(
                        page_content="\n".join(current_sentences),
                        metadata=dict(document.metadata),
                    )
                )
                current_sentences = []
                current_vectors = []
            current_sentences.append(sentence)
            current_vectors.append(vector)
        if current_sentences:
            chunks.append(
                Document(
                    page_content="\n".join(current_sentences),
                    metadata=dict(document.metadata),
                )
            )
    return chunks


def build_chunks(
    documents: list[Document],
    doc_id: str,
    settings: Settings,
    embeddings,
) -> tuple[list[Document], dict[str, Document]]:
    strategy = settings.rag_chunk_strategy
    chunk_size = settings.rag_chunk_size
    overlap = settings.rag_chunk_overlap
    parent_documents: dict[str, Document] = {}
    if strategy == "recursive":
        chunks = _split_recursive(documents, chunk_size, overlap)
    elif strategy == "section":
        chunks = _split_by_section(documents, chunk_size, overlap)
    elif strategy == "semantic":
        chunks = _split_semantically(documents, settings, embeddings)
    elif strategy == "parent_child":
        parent_size = settings.rag_parent_chunk_size
        child_size = settings.rag_child_chunk_size
        parents = _split_recursive(
            documents,
            parent_size,
            min(overlap, parent_size - 1),
        )
        chunks = []
        for parent in parents:
            parent_id = str(uuid.uuid4())
            parent.metadata["parent_id"] = parent_id
            parent_documents[parent_id] = parent
            for child in _split_recursive(
                [parent],
                child_size,
                min(overlap, child_size - 1),
            ):
                child.metadata["parent_id"] = parent_id
                chunks.append(child)
    else:
        raise ValueError(
            "RAG_CHUNK_STRATEGY must be recursive, semantic, section, or parent_child."
        )

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{doc_id}-{index}"
    return chunks, parent_documents
