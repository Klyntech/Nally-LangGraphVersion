"""Embedding + rerank backends. Ported from OpenNally's nally/rag/embeddings.py.

Two providers, selected by ``RAG_EMBEDDINGS_PROVIDER``:
  "api"   (default)  NVIDIA NIM via agent.rag.nim — no local model loaded.
  "local"            fastembed ONNX (lazy import; only loaded when selected).

Adaptation vs OpenNally: the 512MB-host memory/eviction discipline
(rag/memory.py singleton residency + gc trim) is dropped — this suite runs
on a normal host. Lazy loading and one-model-at-a-time globals are kept,
since loading a model you didn't ask for is still wasteful anywhere.

Both providers expose embed / embed_query / rerank_scores so callers never
branch on provider.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any

from agent.rag.config import get_rag_settings

logger = logging.getLogger("nally.rag.embeddings")

_embedder: Any = None
_cross: Any = None
_model_lock = threading.Lock()

# embed_query() LRU: repeated/rephrased queries skip the ~1s NIM round trip.
_qcache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
_qcache_lock = threading.Lock()


def clear_query_cache() -> None:
    with _qcache_lock:
        _qcache.clear()


def _local_embedder():
    global _embedder, _cross
    if _embedder is None:
        with _model_lock:
            if _embedder is None:
                _cross = None  # one model resident at a time
                from fastembed import TextEmbedding

                s = get_rag_settings()
                logger.info("Loading embedding model %s", s.embeddings_model)
                _embedder = TextEmbedding(model_name=s.embeddings_model)
    return _embedder


def _cross_encoder():
    global _embedder, _cross
    if _cross is None:
        with _model_lock:
            if _cross is None:
                _embedder = None
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                s = get_rag_settings()
                logger.info("Loading rerank model %s", s.rerank_model)
                _cross = TextCrossEncoder(model_name=s.rerank_model)
    return _cross


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch. Chunks are "passage"; queries use embed_query()."""
    if not texts:
        return []
    s = get_rag_settings()
    if s.embeddings_provider == "api":
        from agent.rag import nim

        return nim.embed(texts, input_type="passage")
    model = _local_embedder()
    vecs = model.embed(texts, batch_size=s.embed_batch_size)
    return [[float(x) for x in v] for v in vecs]


def embed_query(text: str) -> list[float]:
    """Embed a search query (API mode: LRU-cached, returns a copy)."""
    s = get_rag_settings()
    if s.embeddings_provider != "api":
        return embed([text])[0]

    key = (s.embedding_model, text)
    with _qcache_lock:
        hit = _qcache.get(key)
        if hit is not None:
            _qcache.move_to_end(key)
            return list(hit)

    vec = embed([text])[0]

    with _qcache_lock:
        _qcache[key] = vec
        _qcache.move_to_end(key)
        while len(_qcache) > max(0, int(s.query_cache_size)):
            _qcache.popitem(last=False)
    return list(vec)


def rerank_scores(query: str, documents: list[str]) -> list[float]:
    """Relevance scores (higher = better), aligned to `documents`.

    Raises on transport failure so the caller can degrade to fusion order.
    """
    if not documents:
        return []
    s = get_rag_settings()
    if s.embeddings_provider == "api":
        from agent.rag import nim

        return nim.rerank(query, documents)
    scores = _cross_encoder().rerank(query, documents)
    return [float(x) for x in scores]
