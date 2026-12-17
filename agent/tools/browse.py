"""browse tool — powered by Nally Creepy Crawley (ported from OpenNally).

Service (hardcoded):
  https://nallycreepycrawley.onrender.com

  POST /v1/crawl   — bounded same-host crawl
  POST /v1/browse  — Playwright session (goto/click/type/extract/...)
"""

from __future__ import annotations

import json
from typing import Any, Literal

import httpx
from langchain_core.tools import tool

from config import get_settings

CREEPY_CRAWLEY_BASE_URL = "https://nallycreepycrawley.onrender.com"
_BROWSE_OUTPUT_LIMIT = 10000


def _base() -> str:
    return CREEPY_CRAWLEY_BASE_URL.rstrip("/")


def _headers() -> dict[str, str]:
    s = get_settings()
    h = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Nally-LangGraph/0.1",
    }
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
def browse(
    url: str = "",
    mode: Literal["crawl", "browser"] = "crawl",
    actions_json: str = "",
    session_id: str = "",
    max_pages: int = 5,
    max_depth: int = 1,
) -> str:
    """
    Read many pages of one site, or interact with a live web page.

    Use mode=crawl when the answer is spread across several pages of a site
    you already know (docs sections, a whole blog, product listings): set `url`.
    Use mode=browser only when a page must be *acted on*: clicking, typing
    into forms, waiting for JS, screenshots, multiple tabs — set
    `actions_json` and reuse `session_id` to continue the same session.
    Do NOT use for finding unknown pages (that is `web` search) or for
    reading a single known page's text (that is `web` mode=scrape).

    Args:
        url: Start URL (crawl); optional for browser if actions include goto
        mode: "crawl" | "browser"
        actions_json: JSON list of action objects for mode=browser.
            Each has a "type" of goto | click | type | press | wait | wait_ms |
            extract | screenshot | new_tab | switch_tab | close_tab plus fields.
            Example: [{"type":"goto","url":"https://example.com"},{"type":"extract"}]
        session_id: Browser session id to continue (tabs persist ~6h)
        max_pages: Crawl page cap (1-20)
        max_depth: Crawl depth cap (0-2)
    """
    mode = (mode or "crawl").strip().lower()

    if mode == "crawl":
        if not url:
            return "url is required for mode=crawl"
        body = {
            "url": url,
            "max_pages": max(1, min(int(max_pages), 20)),
            "max_depth": max(0, min(int(max_depth), 2)),
            "use_sitemap": True,
        }
        data = _post("/v1/crawl", body, timeout=240.0)
        return _fmt(data, _BROWSE_OUTPUT_LIMIT)

    if mode in ("browser", "playwright", "session"):
        actions: list[Any] = []
        if actions_json.strip():
            try:
                parsed = json.loads(actions_json)
                if isinstance(parsed, list):
                    actions = parsed
                else:
                    return "actions_json must be a JSON list of action objects"
            except json.JSONDecodeError as e:
                return f"Invalid actions_json: {e}"
        elif url:
            actions = [{"type": "goto", "url": url}, {"type": "extract"}]
        else:
            return "Provide actions_json or url for mode=browser"

        body: dict[str, Any] = {"actions": actions[:12]}
        if session_id:
            body["session_id"] = session_id
        data = _post("/v1/browse", body, timeout=240.0)
        return _fmt(data, _BROWSE_OUTPUT_LIMIT)

    return "Unknown mode. Use: crawl | browser"
