"""RAGService — high-level API used by the agent tool.

Adapted from OpenNally's nally/rag/service.py for LangGraph + pgvector.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Optional

from agent.rag import store as rag_store
from agent.rag.chunking import chunk_text
from agent.rag.config import RAGSettings

logger = logging.getLogger("nally.rag.service")


@dataclass
class RAGResult:
    id: str
    text: str
    source: str
    doc_type: str
    score: float
    chunk: int

    def to_dict(self) -> dict:
        return asdict(self)


class RAGService:
    def __init__(self, settings: RAGSettings):
        self.settings = settings

    # ---- ingest ----
    def ingest_text(
        self,
        text: str,
        doc_id: str,
        source: str = "",
        doc_type: str = "text",
    ) -> int:
        chunks = chunk_text(
            text,
            size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return 0

        metadatas = [
            {
                "doc_id": doc_id,
                "source": source or doc_id,
                "type": doc_type,
                "chunk": i,
            }
            for i in range(len(chunks))
        ]
        ids = [f"{doc_id}::chunk_{i}" for i in range(len(chunks))]
        try:
            rag_store.delete_by_doc_id(doc_id)
        except Exception:
            pass
        rag_store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)
        return len(chunks)

    # ---- query ----
    def search(self, query: str, top_k: int | None = None) -> list[RAGResult]:
        k = top_k or self.settings.top_k
        docs = rag_store.similarity_search(query, k=k)
        out: list[RAGResult] = []
        for i, doc in enumerate(docs):
            meta = doc.metadata or {}
            out.append(
                RAGResult(
                    id=str(meta.get("doc_id", f"hit-{i}")),
                    text=doc.page_content,
                    source=str(meta.get("source", "")),
                    doc_type=str(meta.get("type", "")),
                    score=1.0 - (i * 0.05),  # simple rank-based score
                    chunk=int(meta.get("chunk", -1)),
                )
            )
        return out

    def format_results(self, query: str, top_k: int | None = None) -> str:
        results = self.search(query, top_k=top_k)
        if not results:
            return f"No results for: {query}"
        lines = [f"RAG results for: {query}\n"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] source={r.source}  type={r.doc_type}  score={r.score:.3f}"
            )
            lines.append(r.text)
            lines.append("")
        return "\n".join(lines)

    # ---- manage ----
    def delete(self, doc_id: str) -> str:
        rag_store.delete_by_doc_id(doc_id)
        return f"Deleted {doc_id}"

    def list_docs(self) -> dict[str, Any]:
        # Lightweight: we don't keep a separate meta table yet.
        # Future: add a documents table in Neon.
        return {"note": "list_docs is best-effort in this version; use query to search."}
