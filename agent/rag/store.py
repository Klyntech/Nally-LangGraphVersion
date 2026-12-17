"""Chroma vector store + document metadata.

Ported from OpenNally's nally/rag/store.py. Adaptations:
- Metadata backend is the local JSON sidecar (agent.rag.metastore)
  instead of OpenNally's storage abstraction + S3 bucket sync.
- A plain threading.Lock replaces the bucket snapshot lock.
- The embedding-model marker is a small JSON file in the persist dir.

Collection names are scoped to embedding model + dimension, e.g.
``nally_knowledge__nvidia-nemotron-3-5-embed-1b_2048``. Vectors from
different models are not comparable; scoping means switching provider
swaps collections instead of destroying either one.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

from agent.rag.config import get_rag_settings
from agent.rag.metastore import FileRagMeta
from config import get_settings

logger = logging.getLogger("nally.rag.store")

# Historical collection name — what `provider=local` has always used.
COLLECTION = "nally_knowledge"
# RLock (not Lock): add_chunks/delete_doc hold it while calling
# get_collection(), which acquires it again — OpenNally's bucket lock is
# an RLock for the same reason. A plain Lock deadlocks on first ingest.
_LOCK = threading.RLock()

_meta: FileRagMeta | None = None
_meta_cache: dict[str, Any] | None = None
_collection = None
_collection_name: str | None = None


def persist_dir() -> Path:
    p = Path(get_settings().rag_persist_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _meta_store() -> FileRagMeta:
    global _meta
    if _meta is None:
        _meta = FileRagMeta(persist_dir())
    return _meta


def _load_meta() -> dict[str, Any]:
    global _meta_cache
    if _meta_cache is None:
        _meta_cache = _meta_store().load(collection_name())
    return _meta_cache


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-") or "model"


def collection_name() -> str:
    """The Chroma collection for the currently configured embedding model."""
    s = get_rag_settings()
    if s.embeddings_provider != "api":
        return COLLECTION
    return f"{COLLECTION}__{_slug(s.embedding_model)}_{int(s.embedding_dim)}"


def _marker_path() -> Path:
    return persist_dir() / "nally_embedding.json"


def _warn_on_model_change(collection: str, model: str, dim: int) -> None:
    """Record what produced this store and complain if the model changed.

    Only relevant for `provider=local`, where the collection name is fixed.
    """
    current = {"model": model, "dim": dim}
    try:
        old = json.loads(_marker_path().read_text(encoding="utf-8"))
    except Exception:
        old = None
    if isinstance(old, dict) and old:
        if old.get("model") != model or old.get("dim") != dim:
            logger.warning(
                "RAG store was built with %s (%s dims) but is now configured "
                "for %s (%s dims). Vectors are NOT comparable — re-ingest "
                "or reset the collection.",
                old.get("model"), old.get("dim"), model, dim,
            )
    try:
        _marker_path().write_text(json.dumps(current), encoding="utf-8")
    except Exception:  # pragma: no cover - read-only mount
        logger.debug("could not write embedding marker", exc_info=True)


def get_collection():
    global _collection, _collection_name, _meta_cache
    name = collection_name()
    if _collection is not None and _collection_name == name:
        return _collection

    with _LOCK:
        if _collection is not None and _collection_name == name:
            return _collection
        if _collection is not None:
            reset()  # settings changed: drop stale handle + meta cache
        _meta_cache = None

        import chromadb
        from chromadb.config import Settings as ChromaSettings

        s = get_rag_settings()
        model = s.embedding_model if s.embeddings_provider == "api" else s.embeddings_model
        dim = int(s.embedding_dim) if s.embeddings_provider == "api" else 0
        _warn_on_model_change(name, model, dim)

        client = chromadb.PersistentClient(
            path=str(persist_dir()),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        _collection_name = name
        logger.info("RAG collection %r (%d chunks)", name, _collection.count())
        return _collection


def reset() -> None:
    """Close the cached collection handle (forces a reopen on next use)."""
    global _collection, _collection_name, _meta_cache
    _collection = None
    _collection_name = None
    _meta_cache = None


def drop_collection(name: str | None = None) -> str:
    """Delete a collection and its sidecar (`rag reset`)."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    with _LOCK:
        name = name or collection_name()
        client = chromadb.PersistentClient(
            path=str(persist_dir()),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        try:
            client.delete_collection(name)
            logger.info("dropped collection %r", name)
        except Exception as e:
            logger.info("collection %r not dropped: %s", name, e)
        _meta_store().drop(name)
        reset()
    return name


def add_chunks(
    doc_id: str,
    texts: list[str],
    embeddings: list[list[float]],
    source: str,
    doc_type: str,
    mtime: float | None = None,
) -> None:
    """Add (or replace) all chunks for a document."""
    with _LOCK:
        col = get_collection()
        _delete_doc_locked(doc_id)

        ids = [f"{doc_id}::chunk_{i}" for i in range(len(texts))]
        metas = [
            {"doc_id": doc_id, "chunk": i, "source": source, "type": doc_type}
            for i in range(len(texts))
        ]
        col.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)

        entry = {
            "source": source,
            "type": doc_type,
            "mtime": mtime,
            "chunks": len(texts),
            "ingested_at": time.time(),
        }
        _meta_store().put(collection_name(), doc_id, entry)
        if _meta_cache is not None:
            _meta_cache[doc_id] = entry


def _delete_doc_locked(doc_id: str) -> None:
    col = get_collection()
    try:
        existing = col.get(where={"doc_id": doc_id})
        if existing and existing.get("ids"):
            col.delete(ids=existing["ids"])
    except Exception as e:
        logger.warning("delete_doc(%s) failed: %s", doc_id, e)
    _meta_store().delete(collection_name(), doc_id)
    if _meta_cache is not None:
        _meta_cache.pop(doc_id, None)


def delete_doc(doc_id: str) -> None:
    with _LOCK:
        _delete_doc_locked(doc_id)


def query(
    embedding: list[float], top_k: int = 10
) -> list[tuple[str, str, dict, float]]:
    """Vector search -> [(id, text, metadata, distance)] sorted by distance."""
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=[embedding],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    out = []
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for i, d, m, dist in zip(ids, docs, metas, dists):
        out.append((i, d or "", m or {}, float(dist)))
    return out


def get_documents(ids: list[str]) -> dict[str, tuple[str, dict]]:
    """Fetch documents + metadata for specific chunk ids."""
    if not ids:
        return {}
    col = get_collection()
    try:
        res = col.get(ids=ids, include=["documents", "metadatas"])
    except Exception as e:
        logger.warning("get_documents failed: %s", e)
        return {}
    out = {}
    for cid, doc, meta in zip(
        res.get("ids") or [], res.get("documents") or [], res.get("metadatas") or []
    ):
        out[cid] = (doc or "", meta or {})
    return out


def all_documents() -> tuple[list[str], list[str]]:
    """Return (ids, texts) for every chunk — used to build the BM25 index."""
    col = get_collection()
    if col.count() == 0:
        return [], []
    res = col.get(include=["documents"])
    return res.get("ids") or [], res.get("documents") or []


def list_docs() -> dict[str, Any]:
    return dict(_load_meta())


def count() -> int:
    return get_collection().count()


def stats() -> dict[str, Any]:
    meta = _load_meta()
    return {
        "documents": len(meta),
        "chunks": count(),
        "collection": collection_name(),
        "persist_dir": str(persist_dir()),
        "by_type": _count_by_type(meta),
    }


def _count_by_type(meta: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in meta.values():
        t = v.get("type", "unknown")
        out[t] = out.get(t, 0) + 1
    return out
