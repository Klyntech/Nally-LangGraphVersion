"""RAGService — high-level API used by the agent tool.

Adapted to the OpenNally-style store (add_chunks / query / delete_doc)
plus embeddings module. Old pgvector add_texts/similarity_search calls
were left behind after the Chroma/BM25 port and caused AttributeError.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

from agent.rag import embeddings as emb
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
        vectors = emb.embed(chunks)
        if not vectors or len(vectors) != len(chunks):
            raise RuntimeError(
                f"embedding failed: got {0 if not vectors else len(vectors)} vectors for {len(chunks)} chunks"
            )
        rag_store.add_chunks(
            doc_id=doc_id,
            texts=chunks,
            embeddings=vectors,
            source=source or doc_id,
            doc_type=doc_type,
        )
        return len(chunks)

    def search(self, query: str, top_k: int | None = None) -> list[RAGResult]:
        k = top_k or self.settings.top_k
        qvec = emb.embed_query(query)
        if not qvec:
            return []
        hits = rag_store.query(qvec, top_k=k)
        out: list[RAGResult] = []
        for i, (cid, text, meta, dist) in enumerate(hits):
            # distance -> score: lower distance is better; map to ~[0,1]
            score = 1.0 / (1.0 + float(dist)) if dist is not None else (1.0 - i * 0.05)
            out.append(
                RAGResult(
                    id=str((meta or {}).get("doc_id", cid)),
                    text=text or "",
                    source=str((meta or {}).get("source", "")),
                    doc_type=str((meta or {}).get("type", "")),
                    score=float(score),
                    chunk=int((meta or {}).get("chunk", -1)),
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

    def delete(self, doc_id: str) -> str:
        rag_store.delete_doc(doc_id)
        return f"Deleted {doc_id}"

    def list_docs(self) -> dict[str, Any]:
        return rag_store.list_docs()
