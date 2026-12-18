"""web tool — powered by Nally Creepy Crawley (ported from OpenNally).

Service (hardcoded):
  https://nallycreepycrawley.onrender.com

Auth: Authorization: Bearer <WEB_PROVIDER_API_KEY>

  POST /v1/search  — hybrid search (SearXNG + Tavily + Exa)
  POST /v1/scrape  — extract main text from one URL

Fallback: when Creepy Crawley transport-fails (connection reset / 5xx —
measured live: TLS handshake reset by a dead Render origin), search and
scrape degrade to Tavily (TAVILY_API_KEY) instead of returning an error
string the model would retry-loop on.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

import httpx
from langchain_core.tools import tool

from agent.tools.httpclient import creep_post
from config import get_settings

_SEARCH_OUTPUT_LIMIT = 10000
_SCRAPE_OUTPUT_LIMIT = 12000
_TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"


def _is_transport_failure(data: object) -> bool:
    """True when Creepy Crawley never produced an HTTP answer (down/reset/
    5xx) — the case a fallback provider can actually cover. Auth (401) and
    4xx caller errors are returned as-is: Tavily would fail differently."""
    if not isinstance(data, str):
        return False
    if data.startswith("Request failed"):
        return True
    return data.startswith("HTTP 5")


def _tavily_key() -> str:
    try:
        return get_settings().tavily_api_key or ""
    except Exception:
        import os

        return os.getenv("TAVILY_API_KEY", "")


def _tavily_search(query: str, max_results: int, topic: str, time_range: str, extract_content: bool) -> str | None:
    key = _tavily_key()
    if not key:
        return None
    body: dict[str, Any] = {
        "api_key": key,
        "query": query,
        "max_results": max(1, min(int(max_results), 20)),
        "topic": topic if topic in ("general", "news") else "general",
        "search_depth": "advanced",
        "include_answer": True,
        "include_raw_content": bool(extract_content),
    }
    if time_range in ("day", "week", "month", "year"):
        body["time_range"] = time_range
    try:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(_TAVILY_SEARCH_URL, json=body)
        if r.status_code >= 400:
            return None
        data = r.json()
    except Exception:
        return None
    lines = [f"Web search (Tavily fallback): {query}"]
    if data.get("answer"):
        lines.append(f"\nanswer: {data['answer']}")
    results = _rank_search_results(query, data.get("results") or [])
    if results:
        lines.append("\n--- results ---")
        for i, item in enumerate(results[:10], 1):
            title = item.get("title") or "Untitled"
            link = item.get("url") or ""
            text = item.get("content") or item.get("raw_content") or ""
            lines.append(f"{i}. {title}\n   {link}\n   {str(text)[:1500]}")
    return "\n".join(lines)[:_SEARCH_OUTPUT_LIMIT] if len(lines) > 1 else None


def _tavily_scrape(url: str) -> str | None:
    key = _tavily_key()
    if not key:
        return None
    try:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(
                _TAVILY_EXTRACT_URL,
                json={"api_key": key, "urls": [url], "extract_depth": "advanced"},
            )
        if r.status_code >= 400:
            return None
        data = r.json()
    except Exception:
        return None
    for item in data.get("results") or []:
        raw = item.get("raw_content") or ""
        if raw:
            return (f"URL: {item.get('url') or url}\nmethod: tavily-extract\n\n{raw}")[:_SCRAPE_OUTPUT_LIMIT]
    return None


# Domains / host patterns that are mirrors, parking, or SEO clones — demote.
_DEMOTE_HOST_SUBSTR = (
    "siterate.org",
    "siterate.com",
    "mirror.",
    "web.archive.org",
    "translate.google.",
    "cdn.ampproject.org",
)

# Prefer these when the query asks for an "official" site.
_OFFICIAL_HINTS = ("official", "homepage", "home page", "docs.python.org", "python.org")


def _host(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _rank_search_results(query: str, results: list) -> list:
    """Re-order provider hits: prefer canonical hosts, demote mirrors.

    Measured flaw: first hit for "official Python website" was
    python.org.siterate.org; the model recovered but wasted a second search.
    """
    q = (query or "").lower()
    scored = []
    for i, item in enumerate(results or []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "")
        host = _host(url)
        title = str(item.get("title") or "").lower()
        score = 100 - i  # keep provider order as base
        # demote mirrors / clones
        if any(d in host for d in _DEMOTE_HOST_SUBSTR):
            score -= 80
        # boost exact-ish official domains mentioned in query tokens
        tokens = [tok for tok in q.replace("/", " ").split() if "." in tok]
        for tok in tokens:
            tok = tok.strip(".,")
            if tok and tok in host:
                score += 40
        if "official" in q or "homepage" in q or "home page" in q:
            # bare registrable domain of the subject often ends the query
            if host.count(".") == 1 and not any(d in host for d in _DEMOTE_HOST_SUBSTR):
                score += 15
            if host.startswith("www.") and host.count(".") == 2:
                score += 12
            if host in ("python.org", "www.python.org", "docs.python.org"):
                score += 50
        if "python.org" in host and "siterate" not in host:
            score += 20
        scored.append((score, i, item))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [item for _, _, item in scored]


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
        data = creep_post("/v1/scrape", {"url": url, "render": bool(render)}, timeout=120.0)
        if isinstance(data, str):
            if _is_transport_failure(data):
                fb = _tavily_scrape(url)
                if fb:
                    return fb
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

    data = creep_post("/v1/search", body, timeout=180.0)
    if isinstance(data, str):
        if _is_transport_failure(data):
            fb = _tavily_search(query, body["max_results"], body["topic"], time_range, extract_content)
            if fb:
                return fb
        return data

    lines: list[str] = [f"Web search: {query}"]
    providers = data.get("providers_used")
    if providers:
        lines.append(f"providers: {providers}")

    context = data.get("context") or []
    if context and isinstance(context, list) and context and isinstance(context[0], dict):
        context = _rank_search_results(query, context)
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
    if results and isinstance(results, list) and results and isinstance(results[0], dict):
        results = _rank_search_results(query, results)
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
