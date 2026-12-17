"""web tool — powered by Nally Creepy Crawley (ported from OpenNally).

Service (hardcoded):
  https://nallycreepycrawley.onrender.com

Auth: Authorization: Bearer <WEB_PROVIDER_API_KEY>

  POST /v1/search  — hybrid search (SearXNG + Tavily + Exa)
  POST /v1/scrape  — extract main text from one URL
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

import httpx
from langchain_core.tools import tool

from config import get_settings

CREEPY_CRAWLEY_BASE_URL = "https://nallycreepycrawley.onrender.com"

_SEARCH_OUTPUT_LIMIT = 10000
_SCRAPE_OUTPUT_LIMIT = 12000


def _base() -> str:
    return CREEPY_CRAWLEY_BASE_URL.rstrip("/")


def _headers() -> dict[str, str]:
    s = get_settings()
    h = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Nally-LangGraph/0.1",
    }
    # WEB_PROVIDER_API_KEY or fallback from settings if we add the field
    key = getattr(s, "web_provider_api_key", "") or ""
    if not key:
        import os
        key = os.getenv("WEB_PROVIDER_API_KEY", "")
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def _post(path: str, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any] | str:
    url = f"{_base()}{path}"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            r = client.post(url, headers=_headers(), json=body)
            if r.status_code == 401:
                return "Unauthorized — set WEB_PROVIDER_API_KEY correctly."
            if r.status_code >= 400:
                return f"HTTP {r.status_code} from {path}: {r.text[:1500]}"
            ctype = r.headers.get("content-type", "")
            if "application/json" in ctype:
                return r.json()
            return {"raw": r.text[:12000]}
    except Exception as e:
        return f"Request failed ({path}): {e}"


def _fmt(data: Any, limit: int = 16000) -> str:
    if isinstance(data, str):
        return data[:limit]
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False)
    except Exception:
        text = str(data)
    return text[:limit]


@tool
def web(
    mode: Literal["search", "scrape"] = "search",
    query: str = "",
    url: str = "",
    max_results: int = 5,
    topic: Literal["general", "news"] = "general",
    time_range: Literal["", "day", "week", "month", "year"] = "",
    extract_content: bool = True,
    render: bool = False,
    research_mode: bool = False,
) -> str:
    """
    Find information on the public internet, or read one specific page.

    Use mode=search when you don't know the exact page yet: current events,
    prices, docs, opinions — anything not already known. Search results
    include extracted page text, so answer from them directly.
    Use mode=scrape only when you already have ONE specific URL and need its
    full text (search snippets are not enough).
    Do NOT use for multi-page reading of one site or pages needing clicks —
    that is `browse`. Do NOT use for the user's saved private notes — `rag`.

    Args:
        mode: "search" or "scrape"
        query: Search query (mode=search)
        url: Full URL (mode=scrape)
        max_results: Ranked results to return (default 5)
        topic: "general" or "news"
        time_range: Optional "day" | "week" | "month" | "year"
        extract_content: Include extracted text from top hits (default true)
        render: scrape only; request JS rendering for dynamic pages
        research_mode: Expand query variants (slower)
    """
    mode = (mode or "search").strip().lower()

    if mode == "scrape":
        if not url:
            return "url is required for mode=scrape"
        data = _post("/v1/scrape", {"url": url, "render": bool(render)}, timeout=120.0)
        if isinstance(data, str):
            return data
        title = data.get("title") or ""
        content = data.get("content") or data.get("text") or ""
        method = data.get("extraction_method") or ""
        truncated = data.get("content_truncated")
        header = (
            f"URL: {data.get('url') or url}\n"
            f"title: {title}\n"
            f"method: {method}\n"
            f"truncated: {truncated}\n\n"
        )
        return (header + str(content))[:_SCRAPE_OUTPUT_LIMIT]

    if mode != "search":
        return "Unknown mode. Use: search | scrape"
    if not query:
        return "query is required for mode=search"

    body: dict[str, Any] = {
        "query": query,
        "max_results": max(1, min(int(max_results), 100)),
        "topic": topic if topic in ("general", "news") else "general",
        "extract_content": extract_content,
        "prefer_text": True,
        "exclude_video": True,
        "research_mode": research_mode,
    }
    if time_range in ("day", "week", "month", "year"):
        body["time_range"] = time_range

    data = _post("/v1/search", body, timeout=180.0)
    if isinstance(data, str):
        return data

    lines: list[str] = [f"Web search: {query}"]
    providers = data.get("providers_used")
    if providers:
        lines.append(f"providers: {providers}")

    context = data.get("context") or []
    if context:
        lines.append("\n--- context ---")
        for i, item in enumerate(context[:8], 1):
            if isinstance(item, dict):
                title = item.get("title") or item.get("source") or ""
                link = item.get("url") or ""
                text = (
                    item.get("text")
                    or item.get("content")
                    or item.get("passage")
                    or ""
                )
                lines.append(f"[{i}] {title}\n{link}\n{text[:1500]}\n")
            else:
                lines.append(f"[{i}] {item}\n")

    results = data.get("results") or data.get("sources") or []
    if results:
        lines.append("--- results ---")
        for i, item in enumerate(results[:10], 1):
            if not isinstance(item, dict):
                lines.append(f"{i}. {item}")
                continue
            title = item.get("title") or "Untitled"
            link = item.get("url") or item.get("link") or ""
            snippet = item.get("snippet") or item.get("description") or ""
            extracted = item.get("extracted_content") or ""
            status = item.get("extraction_status") or ""
            block = f"{i}. {title}\n   {link}\n   {snippet}"
            if extracted and status == "success":
                block += f"\n   [extracted]\n{str(extracted)[:1500]}"
            lines.append(block)

    if len(lines) == 1:
        return _fmt(data, _SEARCH_OUTPUT_LIMIT)
    return "\n".join(lines)[:_SEARCH_OUTPUT_LIMIT]
