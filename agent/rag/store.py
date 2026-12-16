"""RAG store: try NIM/OpenAI embeddings; fallback to Postgres keyword store.

Reason: NIM embed endpoints returned 410; Wekoya embed returned 400.
Fallback keeps rag tool usable for add/query without vectors.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Optional

from langchain_core.documents import Document

from agent.rag.config import get_rag_settings
from config import get_settings

logger = logging.getLogger("nally.rag.store")

_embeddings = None
_vectorstore = None
_mode = None  # "vector" | "keyword"


def _try_embeddings():
    global _embeddings
    if _embeddings is not None:
        return _embeddings
    s = get_settings()
    rs = get_rag_settings()
    from langchain_openai import OpenAIEmbeddings

    candidates = []
    if s.openai_api_key:
        candidates.append(
            dict(model=rs.embedding_model, api_key=s.openai_api_key, base_url=s.openai_base_url or None)
        )
    if s.nim_api_key:
        for m in (
            os.getenv("RAG_EMBEDDING_MODEL", ""),
            "nvidia/nv-embedqa-e5-v5",
        ):
            if m:
                candidates.append(dict(model=m, api_key=s.nim_api_key, base_url=s.nim_base_url))

    for kwargs in candidates:
        kwargs = {k: v for k, v in kwargs.items() if v}
        try:
            emb = OpenAIEmbeddings(**kwargs)
            emb.embed_query("ping")
            _embeddings = emb
            logger.info("embeddings OK via %s", kwargs.get("model"))
            return _embeddings
        except Exception as e:
            logger.warning("embeddings fail %s: %s", kwargs.get("model"), e)
    return None


def _keyword_ensure_table(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS nally_rag_chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_idx INT NOT NULL,
                content TEXT NOT NULL,
                source TEXT,
                doc_type TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS nally_rag_chunks_doc ON nally_rag_chunks(doc_id);
            CREATE INDEX IF NOT EXISTS nally_rag_chunks_fts ON nally_rag_chunks
              USING gin (to_tsvector('english', content));
            """
        )


def get_vectorstore():
    """Return PGVector if embeddings work, else None (keyword mode)."""
    global _vectorstore, _mode
    if _mode == "keyword":
        return None
    if _vectorstore is not None:
        return _vectorstore
    emb = _try_embeddings()
    if emb is None:
        _mode = "keyword"
        return None
    s = get_settings()
    rs = get_rag_settings()
    from langchain_postgres import PGVector

    _vectorstore = PGVector(
        embeddings=emb,
        collection_name=rs.collection_name,
        connection=s.postgres_url,
        use_jsonb=True,
    )
    _mode = "vector"
    return _vectorstore


def add_texts(
    texts: list[str],
    metadatas: Optional[list[dict[str, Any]]] = None,
    ids: Optional[list[str]] = None,
) -> list[str]:
    store = get_vectorstore()
    if store is not None:
        return store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    # keyword fallback
    import psycopg
    from config import get_settings

    s = get_settings()
    metadatas = metadatas or [{} for _ in texts]
    ids = ids or [
        hashlib.sha1(f"{i}:{t[:40]}".encode()).hexdigest()[:16] for i, t in enumerate(texts)
    ]
    with psycopg.connect(s.postgres_url) as conn:
        conn.autocommit = True
        _keyword_ensure_table(conn)
        with conn.cursor() as cur:
            for tid, text, meta in zip(ids, texts, metadatas):
                cur.execute(
                    """
                    INSERT INTO nally_rag_chunks (id, doc_id, chunk_idx, content, source, doc_type)
                    VALUES (%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (id) DO UPDATE SET content=EXCLUDED.content
                    """,
                    (
                        tid,
                        str(meta.get("doc_id", "unknown")),
                        int(meta.get("chunk", 0)),
                        text,
                        str(meta.get("source", "")),
                        str(meta.get("type", "text")),
                    ),
                )
    return list(ids)


def similarity_search(query: str, k: int = 6) -> list[Document]:
    store = get_vectorstore()
    if store is not None:
        return store.similarity_search(query, k=k)

    import psycopg
    from config import get_settings

    s = get_settings()
    docs: list[Document] = []
    with psycopg.connect(s.postgres_url) as conn:
        conn.autocommit = True
        _keyword_ensure_table(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, source, doc_type, doc_id, chunk_idx,
                       ts_rank(to_tsvector('english', content), plainto_tsquery('english', %s)) AS rank
                FROM nally_rag_chunks
                WHERE to_tsvector('english', content) @@ plainto_tsquery('english', %s)
                   OR content ILIKE %s
                ORDER BY rank DESC NULLS LAST
                LIMIT %s
                """,
                (query, query, f"%{query.split()[0] if query.split() else query}%", k),
            )
            for content, source, doc_type, doc_id, chunk_idx, rank in cur.fetchall():
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": source or "",
                            "type": doc_type or "",
                            "doc_id": doc_id,
                            "chunk": chunk_idx,
                            "score": float(rank or 0),
                        },
                    )
                )
    return docs


def delete_by_doc_id(doc_id: str) -> None:
    store = get_vectorstore()
    if store is not None:
        try:
            store.delete(filter={"doc_id": doc_id})
        except Exception as e:
            logger.warning("vector delete failed: %s", e)
        return
    import psycopg
    from config import get_settings

    s = get_settings()
    with psycopg.connect(s.postgres_url) as conn:
        conn.autocommit = True
        _keyword_ensure_table(conn)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM nally_rag_chunks WHERE doc_id=%s", (doc_id,))
