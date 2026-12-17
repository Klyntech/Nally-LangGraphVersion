"""rag tool — knowledge base (ported action schema from OpenNally).

Actions: query | add | list | delete
"""

from __future__ import annotations

from typing import Literal, Optional

from langchain_core.tools import tool

from agent.rag import get_rag

_MAX_OUTPUT = 6000


def _clip(text: str, limit: int = _MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


@tool
def rag(
    action: Literal["query", "search", "add", "list", "delete"] = "query",
    query_or_text: str = "",
    doc_id: str = "",
    top_k: int = 5,
) -> str:
    """
    Search, add, list or delete entries in the user's PRIVATE knowledge base.

    Use when the information was previously saved/indexed for this user
    (their notes, documents, past findings) — or when the user explicitly
    asks to remember/save something. This is NOT the public web and NOT
    general knowledge: for current/external facts use `web` instead.

    Actions:
    - query / search : retrieve relevant passages (pass the question in query_or_text)
    - add            : index new text (requires doc_id + query_or_text as the content)
    - list           : show indexed documents (best-effort)
    - delete         : remove a document by doc_id

    Args:
        action: query | search | add | list | delete
        query_or_text: Question (for query) or full text to save (for add)
        doc_id: Document identifier (required for add and delete)
        top_k: Number of passages to return (default 5)
    """
    try:
        svc = get_rag()
        action = (action or "query").strip().lower()

        if action in {"query", "search"}:
            q = (query_or_text or "").strip()
            if not q:
                return "query_or_text is required for query/search"
            result = svc.format_results(q, top_k=top_k)
            return _clip(result)

        if action == "add":
            if not doc_id.strip():
                return "doc_id is required for add (e.g. notes.meeting-2026-12-16)"
            text = query_or_text or ""
            if not text.strip():
                return "Empty text — nothing added."
            n = svc.ingest_text(
                text,
                doc_id=doc_id.strip(),
                source=f"agent:{doc_id.strip()}",
                doc_type="note",
            )
            return f"Indexed {n} chunk(s) under doc_id='{doc_id.strip()}'."

        if action == "list":
            docs = svc.list_docs()
            return str(docs)

        if action == "delete":
            if not doc_id.strip():
                return "doc_id is required for delete"
            return svc.delete(doc_id.strip())

        return "Unknown action. Use: query | add | list | delete"

    except Exception as e:
        return f"rag error: {type(e).__name__}: {e}"
