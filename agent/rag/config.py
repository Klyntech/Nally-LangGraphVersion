"""RAG configuration (env: RAG_*). Ported from OpenNally."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    # Chunking (token counts via tiktoken)
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 6
    rerank_top_n: int = 10
    hybrid_alpha: float = 0.7          # 1.0 = pure vector
    rerank: bool = False               # enable when you have a reranker

    # Embeddings – OpenAI-compatible (works with Wekoya, OpenAI, NIM, etc.)
    embeddings_provider: Literal["openai", "api"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embed_batch_size: int = 64

    # Collection name inside pgvector
    collection_name: str = "nally_documents"


@lru_cache
def get_rag_settings() -> RAGSettings:
    return RAGSettings()
