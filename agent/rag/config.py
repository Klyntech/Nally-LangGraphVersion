"""RAG configuration (env: RAG_*).

Ported from OpenNally's nally/rag/config.py (field-for-field, minus the
chat-history scheduler fields this suite does not use yet). The measured
reasons behind the defaults (batch sizes, timeouts, cache) are documented
in the OpenNally source and summarised inline where they still apply.
"""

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
        env_ignore_empty=True,
    )

    # --- chunking (token counts via tiktoken) ---
    chunk_size: int = 800
    chunk_overlap: int = 150

    # --- retrieval ---
    top_k: int = 6
    # Candidates fetched before rerank/fusion (NIM rerank latency does not
    # scale with pool size; 10 vs 30 measured equal -> smaller pool is pure
    # token savings).
    rerank_top_n: int = 10
    hybrid_alpha: float = 0.5      # 1.0 = vector-only, 0.0 = BM25-only
    rerank: bool = True

    # --- embeddings / rerank backends ---
    # "api" (default): NVIDIA NIM. "local": fastembed ONNX (lazy import;
    # only loaded when selected, RAM-heavy but no network/key needed).
    embeddings_provider: Literal["local", "api"] = "api"
    embeddings_model: str = "BAAI/bge-small-en-v1.5"      # local only
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"   # local only
    embed_batch_size: int = 16        # local: ONNX activation RAM bound
    embed_api_batch_size: int = 64    # api: round-trip cost dominates

    # --- NIM API ---
    # input_type is mandatory for these models (HTTP 400 without it) and
    # rankings come back relevance-sorted, so they must be remapped by index.
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b"
    embedding_dim: int = 2048
    embedding_url: str = "https://integrate.api.nvidia.com/v1/embeddings"
    rerank_api_model: str = "nvidia/nemotron-3.5-rerank-8b"
    rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/"
        "nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    # RAG_API_KEY -> NIM_API_KEY -> active LLM provider key.
    api_key: str = ""
    embed_timeout: float = 120.0
    rerank_timeout: float = 60.0
    api_retries: int = 3
    # LRU for embed_query() results — repeated queries skip the round trip.
    query_cache_size: int = 128

    @property
    def effective_embed_batch(self) -> int:
        if self.embeddings_provider == "api":
            return max(1, int(self.embed_api_batch_size))
        return max(1, int(self.embed_batch_size))


@lru_cache
def get_rag_settings() -> RAGSettings:
    return RAGSettings()
