"""JSON-sidecar document metadata for Chroma collections.

Ported from OpenNally's storage/files.py ``FileRagMeta`` (same on-disk
layout: ``<collection>.meta.json`` in the persist dir, legacy collection
keeps ``nally_rag_meta.json``). Adaptation: this suite has no storage-
backend abstraction or S3 bucket sync, so the file sidecar is the only
backend — sufficient because Chroma itself is local-disk state anyway.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

logger = logging.getLogger("nally.rag.metastore")

LEGACY_COLLECTION = "nally_knowledge"
_lock = threading.Lock()


def _sidecar(persist_dir: Path, collection: str) -> Path:
    if collection == LEGACY_COLLECTION:
        return persist_dir / "nally_rag_meta.json"
    return persist_dir / f"{collection}.meta.json"


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class FileRagMeta:
    """Per-document metadata sidecar: source, type, mtime, chunk count."""

    def __init__(self, persist_dir: Path):
        self._dir = persist_dir

    def load(self, collection: str) -> dict[str, dict]:
        with _lock:
            return dict(_read_json(_sidecar(self._dir, collection), {}))

    def put(self, collection: str, doc_id: str, meta: dict) -> None:
        with _lock:
            path = _sidecar(self._dir, collection)
            data = dict(_read_json(path, {}))
            data[doc_id] = meta
            _write_json(path, data)

    def delete(self, collection: str, doc_id: str) -> None:
        with _lock:
            path = _sidecar(self._dir, collection)
            data = dict(_read_json(path, {}))
            if doc_id in data:
                del data[doc_id]
                _write_json(path, data)

    def drop(self, collection: str) -> None:
        try:
            _sidecar(self._dir, collection).unlink(missing_ok=True)
        except Exception:  # pragma: no cover - defensive
            logger.debug("sidecar unlink failed: %s", collection, exc_info=True)
