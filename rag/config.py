from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_rag_model: str = ""
    openrouter_vision_model: str = ""
    openrouter_fallback_model: str = ""
    openrouter_vision_fallback_model: str = ""
    openrouter_embedding_model: str = "nvidia/nemotron-3.5-embed-8b:free"
    # "local" runs a free ONNX embedding model on this machine (no API key needed).
    rag_embedding_provider: Literal["local", "openrouter"] = "local"
    rag_embedding_model: str = "BAAI/bge-small-en-v1.5"
    openrouter_timeout_seconds: float = Field(default=45, gt=0)
    openrouter_retry_attempts: int = Field(default=2, ge=1)

    rag_user_id: str = "local-user"
    rag_database_path: Path = Path("chatbot.db")
    rag_qdrant_path: Path = Path("qdrant_storage")
    rag_qdrant_url: str = ""
    rag_qdrant_api_key: str = ""
    rag_qdrant_collection: str = "rag_documents_bge_small_en_v1.5"
    rag_chunk_strategy: Literal[
        "recursive", "semantic", "section", "parent_child"
    ] = "section"
    rag_chunk_size: int = Field(default=1000, ge=100)
    rag_chunk_overlap: int = Field(default=150, ge=0)
    rag_retrieval_mode: Literal["vector_only", "bm25_only", "hybrid"] = "hybrid"
    rag_retrieval_candidates: int = Field(default=20, ge=1)
    rag_final_results: int = Field(default=5, ge=1)
    rag_relevance_threshold: float = Field(default=0.25, ge=-1, le=1)
    rag_semantic_similarity_threshold: float = Field(default=0.65, ge=-1, le=1)
    rag_parent_chunk_size: int = Field(default=2400, ge=100)
    rag_child_chunk_size: int = Field(default=500, ge=100)
    rag_ocr_language: str = "eng"
    rag_ocr_dpi: int = Field(default=200, ge=1)
    max_query_length: int = Field(default=4000, ge=1)
    max_tool_rounds: int = Field(default=5, ge=1)
    max_document_content_chars: int = Field(default=18000, ge=1)
    langsmith_tracing: str = "false"
    langsmith_api_key: str = ""
    langsmith_agent_id: str = ""
    langsmith_project: str = "agentic-rag-pdf-chatbot"
    langsmith_endpoint: str = ""
    langsmith_workspace_id: str = ""
    langsmith_agent_environment: str = "local"

    @model_validator(mode="after")
    def validate_related_settings(self):
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        if self.rag_child_chunk_size > self.rag_parent_chunk_size:
            raise ValueError(
                "RAG_CHILD_CHUNK_SIZE must not exceed RAG_PARENT_CHUNK_SIZE."
            )
        return self
