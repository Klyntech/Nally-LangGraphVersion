"""RAG subsystem for Nally LangGraphVersion.

Ported & adapted from OpenNally's nally/rag.
Uses Neon Postgres + pgvector instead of Chroma.

Public surface:
    get_rag()  -> RAGService
"""

from __future__ import annotations

from functools import lru_cache

from agent.rag.config import RAGSettings, get_rag_settings
from agent.rag.service import RAGService


@lru_cache
def get_rag() -> RAGService:
    return RAGService(get_rag_settings())


__all__ = ["RAGService", "RAGSettings", "get_rag", "get_rag_settings"]
