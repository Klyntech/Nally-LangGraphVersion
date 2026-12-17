"""NVIDIA NIM HTTP plumbing for embeddings + rerank.

Ported from OpenNally's nally/rag/nim.py (transport identical; only the
settings import changed). Two measured quirks of the free nvapi- tier:
  * Fixed per-request overhead — connection reuse is the dominant lever:
    a fresh TLS handshake per call measured ~2.0-2.9s per embed; a pooled
    client brings it to ~1.0s. Hence the module-level client cache.
  * `rankings` is returned relevance-sorted, NOT in input order. Scores
    MUST be remapped by `index` or they land on the wrong documents.
"""

from __future__ import annotations

import logging
import threading
import time

from agent.rag.config import get_rag_settings

logger = logging.getLogger("nally.rag.nim")

# Retry on these; everything else is a caller bug and fails immediately.
_RETRYABLE = {429, 500, 502, 503, 504}

_clients: dict[tuple[str, str, float], object] = {}
_clients_lock = threading.Lock()


def api_key() -> str:
    """RAG_API_KEY -> NIM_API_KEY -> main-settings NIM/provider key."""
    s = get_rag_settings()
    if s.api_key:
        return s.api_key
    try:
        from config import get_settings

        main = get_settings()
        return main.nim_api_key or main.active_api_key() or ""
    except Exception:  # pragma: no cover - settings unavailable
        return ""


def _client(url: str, key: str, timeout: float):
    """One pooled client per (url, key, timeout) so TLS is reused."""
    ck = (url, key, timeout)
    with _clients_lock:
        c = _clients.get(ck)
        if c is None:
            import httpx

            c = httpx.Client(timeout=timeout)
            _clients[ck] = c
        return c


def close_clients() -> None:
    """Drop pooled clients (tests / settings changes)."""
    with _clients_lock:
        for c in _clients.values():
            try:
                c.close()
            except Exception:  # pragma: no cover - defensive
                pass
        _clients.clear()


def post_json(url: str, payload: dict, what: str) -> dict:
    """POST JSON with retry/backoff. Returns the decoded body or raises."""
    s = get_rag_settings()
    key = api_key()
    if not key:
        raise RuntimeError(
            f"{what}: no API key — set RAG_API_KEY or NIM_API_KEY, "
            "or use RAG_EMBEDDINGS_PROVIDER=local"
        )

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    timeout = s.rerank_timeout if what == "rerank" else s.embed_timeout
    client = _client(url, key, timeout)
    attempts = max(1, int(s.api_retries))
    delay = 1.0
    last = "unknown error"

    for attempt in range(attempts):
        try:
            r = client.post(url, json=payload, headers=headers)
        except Exception as e:  # connect / read / timeout
            last = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except Exception as e:
                    raise RuntimeError(f"{what}: invalid JSON response: {e}") from e
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in _RETRYABLE:
                raise RuntimeError(f"{what} failed: {last}")

        if attempt < attempts - 1:
            logger.warning("%s attempt %d/%d failed (%s); retrying in %.1fs",
                           what, attempt + 1, attempts, last, delay)
            time.sleep(delay)
            delay *= 2

    raise RuntimeError(f"{what} failed after {attempts} attempts: {last}")


def embed(texts: list[str], *, input_type: str = "passage") -> list[list[float]]:
    """Embed a batch. `input_type` is REQUIRED by these models (400 without
    it): "passage" when indexing, "query" when searching."""
    s = get_rag_settings()
    if not texts:
        return []

    batch = max(1, int(s.embed_api_batch_size))
    out: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(texts), batch):
        part = texts[start:start + batch]
        body = post_json(
            s.embedding_url,
            {
                "model": s.embedding_model,
                "input": part,
                "input_type": input_type,
            },
            "embeddings",
        )
        for item in body.get("data") or []:
            i = item.get("index")
            if isinstance(i, int) and 0 <= i < len(part):
                out[start + i] = item.get("embedding")

        missing = [i for i in range(start, start + len(part)) if out[i] is None]
        if missing:
            raise RuntimeError(
                f"embeddings: response omitted {len(missing)} vector(s)"
            )

    vecs = [v for v in out if v is not None]
    dim = int(s.embedding_dim)
    if dim and len(vecs[0]) != dim:
        raise RuntimeError(
            f"embeddings: model {s.embedding_model} returned "
            f"{len(vecs[0])} dims, expected {dim} (RAG_EMBEDDING_DIM). "
            "Update RAG_EMBEDDING_DIM or the collection will not match."
        )
    return [[float(x) for x in v] for v in vecs]


def rerank(query: str, documents: list[str]) -> list[float]:
    """Relevance scores (higher = better), aligned to `documents`.

    The response `rankings` array is relevance-sorted, so it is remapped
    by `index` — never zipped in returned order.
    """
    s = get_rag_settings()
    if not documents:
        return []

    body = post_json(
        s.rerank_url,
        {
            "model": s.rerank_api_model,
            "query": {"text": query},
            "passages": [{"text": d} for d in documents],
            "truncate": "END",
        },
        "rerank",
    )
    rankings = body.get("rankings") or []
    if not rankings:
        # Degrade to input order rather than inventing scores.
        logger.warning("rerank returned no rankings; keeping fusion order")
        return [0.0] * len(documents)

    scores = [-1e9] * len(documents)
    for r in rankings:
        i = r.get("index")
        if isinstance(i, int) and 0 <= i < len(documents):
            scores[i] = float(r.get("logit", 0.0))
    return scores
