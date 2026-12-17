"""BM25 keyword index (rank_bm25), rebuilt from the store on demand.

Ported verbatim from OpenNally's nally/rag/index.py (imports adapted).
Kept in-process and cached; invalidated whenever the store's chunk count
changes. Combined with vector search via reciprocal-rank fusion.
"""

from __future__ import annotations

import logging
import re

from agent.rag import store

logger = logging.getLogger("nally.rag.index")

_token_re = re.compile(r"[a-z0-9]+")

_bm25 = None
_ids: list[str] = []
_version: int = -1


def _tokenize(text: str) -> list[str]:
    return _token_re.findall(text.lower())


def _rebuild() -> None:
    global _bm25, _ids, _version
    from rank_bm25 import BM25Okapi

    ids, docs = store.all_documents()
    _ids = ids
    if not docs:
        _bm25 = None
        _version = store.count()
        return
    tokenized = [_tokenize(d) for d in docs]
    _bm25 = BM25Okapi(tokenized)
    _version = store.count()
    logger.debug("BM25 index built over %d chunks", len(docs))


def _ensure() -> None:
    if _bm25 is None or _version != store.count():
        _rebuild()


def invalidate() -> None:
    """Force a rebuild on next use (call after ingest/delete)."""
    global _version
    _version = -1


def search(query: str, top_k: int = 10) -> list[tuple[str, float]]:
    """Return [(chunk_id, bm25_score)] for the query, best first."""
    _ensure()
    if _bm25 is None or not _ids:
        return []
    tokens = _tokenize(query)
    if not tokens:
        return []
    scores = _bm25.get_scores(tokens)
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    out = []
    for idx, score in ranked[:top_k]:
        if score <= 0:
            continue
        out.append((_ids[idx], float(score)))
    return out
